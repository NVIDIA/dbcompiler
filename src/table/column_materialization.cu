/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/compression/decode.hpp>
#include <dbcompiler/compression/materialization_plan.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/primitive/gather.cuh>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/string_conversion.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <variant>

namespace dbcompiler {

ColumnEncoding Column::encoding() const
{
  if (pos_list_ == nullptr) { return ColumnEncoding{data_.spec_ptr()}; }
  return ColumnEncoding{data_.spec_ptr(), /*has_pos_list=*/true, pos_list_->sequence().spec_ptr()};
}

AccessClass Column::access_class() const { return encoding().access_class(); }

void Column::materialize(rmm::cuda_stream_view stream,
                         rmm::device_async_resource_ref mr,
                         AccessClass target)
{
  // Execute the same plan lowering used to predict the resulting encoding.
  MaterializationPlan const plan =
    plan_materialization(type_, encoding(), target, "Column::materialize");
  for (MaterializationAction const action : plan.actions) {
    switch (action) {
      case MaterializationAction::decode_run_ends: decode_rle_run_ends(stream, mr); break;
      case MaterializationAction::decode_run_values: decode_rle_run_values(stream, mr); break;
      case MaterializationAction::decode_position_list:
        pos_list_->decode_indices(stream, mr);
        break;
      case MaterializationAction::map_rows_to_runs: decode_rle_to_pos_list(stream, mr); break;
      case MaterializationAction::decode_value_stream: decode_value_stream(stream, mr); break;
      case MaterializationAction::materialize_rle_for_random_access:
        materialize_rle_for_random_access(stream, mr);
        break;
      case MaterializationAction::materialize_to_plain:
        decode_and_gather_to_plain(stream, mr);
        break;
    }
  }
}

void Column::materialize_rle_for_random_access(rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::rle,
                     "Column::materialize_rle_for_random_access: column is not RLE-encoded");
  DBCOMPILER_EXPECTS(pos_list_ != nullptr,
                     "Column::materialize_rle_for_random_access: the choice it makes is between "
                     "the rows a position list names and all of them");
  DBCOMPILER_EXPECTS(
    type_.type_id() == DataType::INT64,
    "Column::materialize_rle_for_random_access: decoding runs supports only INT64 columns",
    NotImplementedError);

  // `num_rows_` counts named rows; RLE metadata records all physical rows. Use 64-bit arithmetic
  // because the percentage products can exceed 32 bits.
  std::uint64_t const named_rows = num_rows_;
  std::uint64_t const all_rows   = data_.slot(rle_node_offset).metadata.rle.num_physical_rows;

  // Both paths require plain run values, which costs one value per run.
  decode_rle_run_values(stream, mr, AccessClass::plain);

  if (named_rows * 100 < all_rows * rle_full_decode_row_share_percent) {
    // Map only the named rows to their runs.
    decode_rle_to_pos_list(stream, mr);
    return;
  }

  // Decode all physical rows and preserve the existing physical-row position list.
  RleSpec const& node = std::get<RleSpec>(data_.spec().node());
  DBCOMPILER_EXPECTS(node.run_values->is_plain() && node.run_ends->is_plain(),
                     "Column::materialize_rle_for_random_access: both run streams must be plain");

  RleMetadata const runs = data_.slot(rle_node_offset).metadata.rle;
  Buffer values          = decode_rle<int64_t>(
    static_cast<SizeType const*>(data_.slot(rle_run_ends_offset).buffer.data()),
    static_cast<int64_t const*>(data_.slot(rle_run_values_offset).buffer.data()),
    runs.num_runs,
    runs.num_physical_rows,
    stream,
    mr);

  // Release the run streams after the asynchronous decode.
  data_.set_stream(stream);
  data_ = EncodedSequence{std::move(values)};
}

void Column::decode_value_stream(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::delta_bitpack,
                     "Column::materialize: no whole-stream decode restores a " +
                       data_.spec().serialize() + " value stream",
                     NotImplementedError);
  SizeType const count = data_.slot(0).metadata.delta_bitpack.num_values;
  DBCOMPILER_EXPECTS(count > 0,
                     "Column::materialize: the delta-bitpacked encoding records no element count");

  Buffer values =
    decode_full_stream(CodecKind::delta_bitpack, data_.slot(0), type_, count, stream, mr);
  // The decode still reads the payload on `stream`; order its release after that.
  data_.set_stream(stream);
  data_.replace_subtree(0, std::move(values));
}

void Column::decode_and_gather_to_plain(rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr)
{
  // With no position list to gather through, decode the whole stream to produce a plain buffer.
  if (pos_list_ == nullptr) {
    if (num_rows_ == 0 || data_.spec().is_plain()) { return; }
    CodecKind const dense_kind = data_.spec().kind();
    // RLE must first be mapped to a run-index position list before it can be gathered.
    DBCOMPILER_EXPECTS(dense_kind != CodecKind::rle,
                       "Column::materialize: cannot gather runs without first rewriting them into "
                       "a position list",
                       NotImplementedError);
    Buffer values = decode_full_stream(dense_kind, data_.slot(0), type_, num_rows_, stream, mr);
    data_.set_stream(stream);
    data_.replace_subtree(0, std::move(values));
    return;
  }

  bool const compressed = pos_list_->is_compressed();

  // Resolve a FOR-bitpacked blob -- whole-column or grouped -- by decode-gathering just the rows
  // the position list names.
  CodecKind const data_kind = data_.spec().kind();
  if (data_kind == CodecKind::for_bitpack || data_kind == CodecKind::linear) {
    DBCOMPILER_EXPECTS(!compressed,
                       "Column::materialize: gathering from a FOR-bitpacked data buffer requires "
                       "a dense (uncompressed) position list",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(validity_.empty(),
                       "Column::materialize: a FOR-bitpacked column must not carry a validity mask",
                       NotImplementedError);
    std::size_t const width = fixed_element_size(type_.type_id());
    DBCOMPILER_EXPECTS(width == 4 || width == 8,
                       "Column::materialize: FOR-bitpack decode supports only 4-byte and 8-byte "
                       "elements",
                       NotImplementedError);
    CompressionMetadata const data_meta = data_.slot(0).metadata;
    auto data_storage =
      std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_) * width, stream, mr);
    auto decode_gather = [&](auto* output) {
      if (data_kind == CodecKind::linear) {
        detail::launch_gather_decode_linear_data(
          data(), data_meta.linear, pos_list_->indices(), output, num_rows_, stream);
      } else {
        detail::launch_gather_decode_bitpacked_data(data(),
                                                    data_meta.packed.min_val,
                                                    data_meta.packed.bit_width,
                                                    pos_list_->indices(),
                                                    output,
                                                    num_rows_,
                                                    stream);
      }
    };
    if (width == 4) {
      decode_gather(static_cast<int32_t*>(data_storage->data()));
    } else {
      decode_gather(static_cast<int64_t*>(data_storage->data()));
    }
    // Retarget the old buffers' deallocation onto `stream` to order it after the pending gather.
    data_.set_stream(stream);
    pos_list_->set_stream(stream);
    data_     = EncodedSequence{Buffer{std::move(data_storage)}};
    pos_list_ = nullptr;
    return;
  }

  CompressionMetadata index_meta{};
  void const* bitpacked_indices = nullptr;
  if (compressed) {
    DBCOMPILER_EXPECTS(pos_list_->spec().kind() == CodecKind::for_bitpack,
                       "Column::materialize: only FOR_BITPACK compressed position lists are "
                       "supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(data_.spec().is_plain(),
                       "Column::materialize: gathering through a compressed position list requires "
                       "an uncompressed data buffer",
                       NotImplementedError);
    index_meta        = pos_list_->metadata();
    bitpacked_indices = pos_list_->raw_data();
  }

  SizeType const* indices = compressed ? nullptr : pos_list_->indices();
  std::size_t const width = fixed_element_size(type_.type_id());

  // Gathers `num_rows_` logical rows of element type deduced from the buffer pointers.
  auto gather_rows = [&](auto const* input, auto* output) {
    if (compressed) {
      detail::launch_gather_bitpacked_indices(input,
                                              bitpacked_indices,
                                              index_meta.packed.min_val,
                                              index_meta.packed.bit_width,
                                              output,
                                              num_rows_,
                                              stream);
    } else {
      detail::launch_gather(input, indices, output, num_rows_, stream);
    }
  };

  // Gather the fixed-width data through the position list into a fresh owning buffer. For a string
  // column this gathers the 8-byte StringView words; their offsets into `varlen_` stay valid, so
  // the varlen buffer is left untouched (no copy or rebase).
  auto data_storage =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_) * width, stream, mr);
  switch (width) {
    case 1:
      gather_rows(static_cast<uint8_t const*>(data()), static_cast<uint8_t*>(data_storage->data()));
      break;
    case 4:
      gather_rows(static_cast<uint32_t const*>(data()),
                  static_cast<uint32_t*>(data_storage->data()));
      break;
    case 8:
      gather_rows(static_cast<uint64_t const*>(data()),
                  static_cast<uint64_t*>(data_storage->data()));
      break;
    default:
      throw NotImplementedError{
        "Column::materialize: unsupported fixed-width element size for position-list gather"};
  }

  // Validity is one byte per row. Under a position list it covers the physical entries, so gather
  // it through the same indices to bring it down to one byte per logical row.
  Buffer materialized_validity{};
  if (!validity_.empty()) {
    auto validity_storage =
      std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_), stream, mr);
    gather_rows(static_cast<uint8_t const*>(validity_.data()),
                static_cast<uint8_t*>(validity_storage->data()));
    materialized_validity = std::move(validity_storage);
  }

  // Retarget the old buffers' deallocation onto `stream` to order it after the pending gathers.
  data_.set_stream(stream);
  validity_.set_stream(stream);
  pos_list_->set_stream(stream);
  data_     = EncodedSequence{Buffer{std::move(data_storage)}};
  validity_ = std::move(materialized_validity);
  pos_list_ = nullptr;
}

void Column::gather_varlen(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(type_.type_id() == DataType::STRING,
                     "Column::gather_varlen requires a STRING column");

  // We fuse the gather and compact for plain StringView words behind a plain position list.
  bool fused_shape = pos_list_ != nullptr && data_.spec().is_plain();
  if (fused_shape) {
    pos_list_->decode_indices(stream, mr);
    fused_shape = !pos_list_->is_compressed();
  }
  // Anything else -- no position list, a compressed one, or encoded words -- resolves via
  // materialize() and then compacts densely.
  if (!fused_shape) {
    materialize(stream, mr, AccessClass::plain);
    gather_varlen_dense(stream, mr);
    return;
  }

  SizeType const* indices = pos_list_->indices();

  // Validity covers the physical entries under a position list. The compaction plan and scatter
  // read it by logical row, so gather it through the indices first.
  Buffer materialized_validity{};
  if (!validity_.empty()) {
    auto validity_storage =
      std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_), stream, mr);
    detail::launch_gather(static_cast<uint8_t const*>(validity_.data()),
                          indices,
                          static_cast<uint8_t*>(validity_storage->data()),
                          num_rows_,
                          stream);
    materialized_validity = Buffer{std::move(validity_storage)};
  }

  // Plan and then scatter against the source words through the position list.
  rmm::device_scalar<unsigned long long> total_size(0, stream, mr);
  rmm::device_uvector<unsigned long long> block_offsets = plan_compact_varlen(
    data(), indices, num_rows_, materialized_validity.data(), total_size.data(), stream, mr);
  std::size_t const compacted_size = static_cast<std::size_t>(total_size.value(stream));

  auto words_storage = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(num_rows_) * fixed_element_size(type_.type_id()), stream, mr);
  std::unique_ptr<rmm::device_buffer> varlen_storage;
  if (compacted_size > 0) {
    varlen_storage = std::make_unique<rmm::device_buffer>(compacted_size, stream, mr);
  }
  scatter_compact_varlen(data(),
                         indices,
                         words_storage->data(),
                         num_rows_,
                         materialized_validity.data(),
                         varlen(),
                         varlen_storage ? varlen_storage->data() : nullptr,
                         /*varlen_base=*/0,
                         block_offsets,
                         stream);

  // Retarget the old buffers' deallocation onto `stream` to order it after the pending reads.
  data_.set_stream(stream);
  varlen_.set_stream(stream);
  validity_.set_stream(stream);
  pos_list_->set_stream(stream);
  data_     = EncodedSequence{Buffer{std::move(words_storage)}};
  varlen_   = varlen_storage ? Buffer{std::move(varlen_storage)} : Buffer{};
  validity_ = std::move(materialized_validity);
  pos_list_ = nullptr;
}

}  // namespace dbcompiler
