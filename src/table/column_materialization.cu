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
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <variant>

namespace dbcompiler {

namespace {

template <typename T, typename PositionReader>
void dispatch_gather_by_value_codec(CodecKind value_kind,
                                    void const* values,
                                    CompressionMetadata metadata,
                                    PositionReader positions,
                                    T* output,
                                    SizeType num_rows,
                                    cuda::stream_ref stream)
{
  switch (value_kind) {
    case CodecKind::plain:
      detail::launch_gather<T>(detail::PlainValueReader<T>{static_cast<T const*>(values)},
                               positions,
                               output,
                               num_rows,
                               stream);
      return;
    case CodecKind::for_bitpack:
      detail::launch_gather<T>(detail::ForBitpackValueReader<T>{values, metadata.packed},
                               positions,
                               output,
                               num_rows,
                               stream);
      return;
    case CodecKind::linear:
      detail::launch_gather<T>(
        detail::LinearValueReader<T>{values, metadata.linear}, positions, output, num_rows, stream);
      return;
    case CodecKind::delta_bitpack:
    case CodecKind::rle: throw LogicError{"gather: value codec was not prepared for random access"};
  }
  throw LogicError{"gather: unhandled value codec"};
}

template <typename PositionReader>
void dispatch_gather_by_width(CodecKind value_kind,
                              void const* values,
                              CompressionMetadata metadata,
                              std::size_t width,
                              PositionReader positions,
                              void* output,
                              SizeType num_rows,
                              cuda::stream_ref stream)
{
  if (width == 1) {
    DBCOMPILER_EXPECTS(value_kind == CodecKind::plain,
                       "gather: encoded one-byte values are unsupported",
                       NotImplementedError);
    dispatch_gather_by_value_codec(value_kind,
                                   values,
                                   metadata,
                                   positions,
                                   static_cast<std::uint8_t*>(output),
                                   num_rows,
                                   stream);
    return;
  }
  if (width == 4) {
    dispatch_gather_by_value_codec(value_kind,
                                   values,
                                   metadata,
                                   positions,
                                   static_cast<std::uint32_t*>(output),
                                   num_rows,
                                   stream);
    return;
  }
  if (width == 8) {
    dispatch_gather_by_value_codec(value_kind,
                                   values,
                                   metadata,
                                   positions,
                                   static_cast<std::uint64_t*>(output),
                                   num_rows,
                                   stream);
    return;
  }
  throw NotImplementedError{"gather: unsupported fixed-width element size"};
}

enum class RleStrategy {
  binary_search,
  direct_decode,
};

[[nodiscard]] RleStrategy select_rle_strategy(bool positioned,
                                              RowLayout target_layout,
                                              std::uint64_t named_rows,
                                              std::uint64_t physical_rows)
{
  DBCOMPILER_EXPECTS(positioned || target_layout == RowLayout::dense,
                     "RLE materialization cannot create a position list");
  if (!positioned) { return RleStrategy::direct_decode; }

  bool const prefer_binary_search =
    named_rows * 100 < physical_rows * rle_direct_decode_row_share_percent;
  return prefer_binary_search ? RleStrategy::binary_search : RleStrategy::direct_decode;
}

}  // namespace

ColumnEncoding Column::encoding() const
{
  if (pos_list_ == nullptr) { return ColumnEncoding{data_.spec_ptr()}; }
  return ColumnEncoding{data_.spec_ptr(), /*has_pos_list=*/true, pos_list_->sequence().spec_ptr()};
}

AccessClass Column::codec_access_class() const { return encoding().codec_access_class(); }

void Column::materialize(cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr,
                         MaterializationTarget target)
{
  // Execute the same plan lowering used to predict the resulting encoding.
  MaterializationPlan const plan =
    plan_materialization(type_, encoding(), target, "Column::materialize");
  if (!plan.codec_recipe.empty()) { execute_codec_recipe(stream, mr, target, plan.codec_recipe); }
  if (plan.gather_to_dense) { gather_to_dense(stream, mr); }
  if (plan.codec_recipe.empty() && !plan.gather_to_dense) { return; }

  if (encoding() != plan.result) {
    throw LogicError{"Column::materialize produced " + encoding().describe() + ", expected " +
                     plan.result.describe()};
  }
}

void Column::execute_codec_recipe(cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr,
                                  MaterializationTarget target,
                                  std::span<CodecAccessAction const> recipe)
{
  DBCOMPILER_EXPECTS(!recipe.empty(), "Column::execute_codec_recipe requires a nonempty recipe");

  for (CodecAccessAction const action : recipe) {
    switch (action) {
      case CodecAccessAction::decode_run_ends: decode_rle_run_ends(stream, mr); break;
      case CodecAccessAction::decode_run_values: decode_rle_run_values(stream, mr); break;
      case CodecAccessAction::decode_position_list: pos_list_->decode_indices(stream, mr); break;
      case CodecAccessAction::decode_value_stream: decode_value_stream(stream, mr); break;
      case CodecAccessAction::dispatch_rle_strategy:
        dispatch_rle_strategy(stream, mr, target);
        break;
    }
  }
}

void Column::dispatch_rle_strategy(cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr,
                                   MaterializationTarget target)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::rle,
                     "Column::dispatch_rle_strategy: column is not RLE-encoded");
  DBCOMPILER_EXPECTS(type_.type_id() == DataType::INT64,
                     "Column::dispatch_rle_strategy: decoding runs supports only INT64 columns",
                     NotImplementedError);

  bool const positioned  = pos_list_ != nullptr;
  RleMetadata const runs = data_.slot(rle_node_offset).metadata.rle;
  RleStrategy const strategy =
    select_rle_strategy(positioned, target.row_layout, num_rows_, runs.num_physical_rows);

  if (strategy == RleStrategy::binary_search) {
    if (target.row_layout == RowLayout::positioned) {
      decode_rle_run_values(stream, mr, AccessClass::plain);
    }
    binary_search_rle(stream, mr);
    return;
  }

  direct_decode_rle(stream, mr);
}

void Column::binary_search_rle(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::rle,
                     "Column::binary_search_rle: column is not RLE-encoded");
  DBCOMPILER_EXPECTS(type_.type_id() == DataType::INT64,
                     "Column::binary_search_rle: RLE decode supports only INT64 columns",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(pos_list_ != nullptr,
                     "Column::binary_search_rle requires an existing position list");
  if (pos_list_->is_compressed()) { pos_list_->decode_indices(stream, mr); }
  // The binary search below lands on an arbitrary boundary, so delta-bitpacked ones are restored
  // first. This is the column's first use of them, and afterwards it is an ordinary RLE tree.
  decode_rle_run_ends(stream, mr);

  unsigned int const num_runs = data_.slot(rle_node_offset).metadata.rle.num_runs;

  // Map each selected row to its run.
  SizeType const* const row_indices = pos_list_->indices();
  auto run_index_pos_list           = PositionList::from_device_uvector(gather_rle_run_indices(
    static_cast<SizeType const*>(data_.slot(rle_run_ends_offset).buffer.data()),
    num_runs,
    row_indices,
    num_rows_,
    stream,
    mr));

  // Peel the run values out without copying them, preserving their codec for the later gather. The
  // gather above still reads the boundaries on `stream`, so order their release after it first.
  data_.slot(rle_run_ends_offset).buffer.order_release_after(stream);
  data_ = data_.release_subtree(rle_run_values_offset);

  // The gather above still reads the old indices too; order their release after it as well.
  pos_list_->order_release_after(stream);
  pos_list_ = std::move(run_index_pos_list);
}

void Column::direct_decode_rle(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::rle,
                     "Column::direct_decode_rle: column is not RLE-encoded");
  DBCOMPILER_EXPECTS(type_.type_id() == DataType::INT64,
                     "Column::direct_decode_rle: decoding runs supports only INT64 columns",
                     NotImplementedError);

  RleMetadata const runs       = data_.slot(rle_node_offset).metadata.rle;
  RleSpec const& original_node = std::get<RleSpec>(data_.spec().node());
  if (!original_node.run_ends->is_plain()) { decode_rle_run_ends(stream, mr); }
  decode_rle_run_values(stream, mr, AccessClass::plain);
  RleSpec const& node = std::get<RleSpec>(data_.spec().node());
  DBCOMPILER_EXPECTS(node.run_values->is_plain() && node.run_ends->is_plain(),
                     "Column::direct_decode_rle: both run streams must be plain");

  Buffer values = decode_rle<int64_t>(
    static_cast<SizeType const*>(data_.slot(rle_run_ends_offset).buffer.data()),
    static_cast<int64_t const*>(data_.slot(rle_run_values_offset).buffer.data()),
    runs.num_runs,
    runs.num_physical_rows,
    stream,
    mr);

  // Release the run streams after the asynchronous decode.
  data_.order_release_after(stream);
  data_ = EncodedSequence{std::move(values)};
}

void Column::decode_value_stream(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(data_.spec().num_nodes() == 1 && !data_.spec().is_plain(),
                     "Column::materialize: whole-stream decode requires one encoded leaf",
                     NotImplementedError);
  CodecKind const kind = data_.spec().kind();
  SizeType const count =
    kind == CodecKind::delta_bitpack ? data_.slot(0).metadata.delta_bitpack.num_values : num_rows_;
  DBCOMPILER_EXPECTS(count > 0, "Column::materialize: the encoding records no element count");
  DBCOMPILER_EXPECTS(
    kind == CodecKind::delta_bitpack || pos_list_ == nullptr,
    "Column::materialize: cannot decode a whole value stream whose physical length is hidden "
    "behind a position list",
    NotImplementedError);

  Buffer values = decode_full_stream(kind, data_.slot(0), type_, count, stream, mr);
  // The decode still reads the payload on `stream`; order its release after that.
  data_.order_release_after(stream);
  data_.replace_subtree(0, std::move(values));
}

void Column::gather_to_dense(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(pos_list_ != nullptr,
                     "Column::gather_to_dense requires a position-list-backed column");
  DBCOMPILER_EXPECTS(
    data_.spec().num_nodes() == 1 && data_.spec().access_class() <= AccessClass::random,
    "Column::gather_to_dense requires a prepared random-access value stream");
  DBCOMPILER_EXPECTS(
    pos_list_->spec().num_nodes() == 1 && pos_list_->spec().access_class() <= AccessClass::random,
    "Column::gather_to_dense requires a prepared random-access position list");

  CodecKind const value_kind           = data_.spec().kind();
  CompressionMetadata const value_meta = data_.slot(0).metadata;
  std::size_t const width              = fixed_element_size(type_.type_id());
  auto data_storage =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_) * width, stream, mr);
  Buffer materialized_validity{};

  auto launch = [&](auto positions) {
    dispatch_gather_by_width(
      value_kind, data(), value_meta, width, positions, data_storage->data(), num_rows_, stream);
    if (!validity_.empty()) {
      auto validity_storage =
        std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_), stream, mr);
      detail::launch_gather<std::uint8_t>(
        detail::PlainValueReader<std::uint8_t>{static_cast<std::uint8_t const*>(validity_.data())},
        positions,
        static_cast<std::uint8_t*>(validity_storage->data()),
        num_rows_,
        stream);
      materialized_validity = std::move(validity_storage);
    }
  };

  CodecKind const position_kind           = pos_list_->spec().kind();
  CompressionMetadata const position_meta = pos_list_->metadata();
  switch (position_kind) {
    case CodecKind::plain: launch(detail::PlainPositionReader{pos_list_->indices()}); break;
    case CodecKind::for_bitpack:
      launch(detail::ForBitpackPositionReader{pos_list_->raw_data(), position_meta.packed});
      break;
    case CodecKind::linear:
      launch(detail::LinearPositionReader{pos_list_->raw_data(), position_meta.linear});
      break;
    case CodecKind::delta_bitpack:
    case CodecKind::rle: throw LogicError{"gather: position codec was not prepared"};
  }

  data_.order_release_after(stream);
  validity_.order_release_after(stream);
  pos_list_->order_release_after(stream);
  data_     = EncodedSequence{Buffer{std::move(data_storage)}};
  validity_ = std::move(materialized_validity);
  pos_list_ = nullptr;
}

void Column::gather_varlen(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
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
    materialize(stream, mr, MaterializationTarget{AccessClass::plain, RowLayout::dense});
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
    detail::launch_gather<std::uint8_t>(
      detail::PlainValueReader<std::uint8_t>{static_cast<std::uint8_t const*>(validity_.data())},
      detail::PlainPositionReader{indices},
      static_cast<std::uint8_t*>(validity_storage->data()),
      num_rows_,
      stream);
    materialized_validity = Buffer{std::move(validity_storage)};
  }

  // Plan and then scatter against the source words through the position list.
  rmm::device_scalar<unsigned long long> total_size =
    zeroed_device_scalar<unsigned long long>(stream, mr);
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

  // Order the old buffers' release after the pending reads.
  data_.order_release_after(stream);
  varlen_.order_release_after(stream);
  validity_.order_release_after(stream);
  pos_list_->order_release_after(stream);
  data_     = EncodedSequence{Buffer{std::move(words_storage)}};
  varlen_   = varlen_storage ? Buffer{std::move(varlen_storage)} : Buffer{};
  validity_ = std::move(materialized_validity);
  pos_list_ = nullptr;
}

}  // namespace dbcompiler
