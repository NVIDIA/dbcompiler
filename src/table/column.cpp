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
#include <dbcompiler/compression/delta_bitpack.hpp>
#include <dbcompiler/compression/linear.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <variant>

namespace dbcompiler {

namespace {

void validate_encoded_value_type(DataType type, Buffer const& validity)
{
  DataType::TypeId const type_id = type.type_id();
  DBCOMPILER_EXPECTS(type_id == DataType::INT32 || type_id == DataType::DATE ||
                       type_id == DataType::INT64 || type_id == DataType::DECIMAL64,
                     "bit-packing supports only INT32/DATE/INT64/DECIMAL64 columns",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(
    !type.nullable(), "bit-packed columns must be non-nullable", NotImplementedError);
  DBCOMPILER_EXPECTS(
    validity.empty(), "bit-packed columns must not carry a validity mask", NotImplementedError);
}

void validate_leaf_payload(CodecSpec const& spec,
                           EncodedSlot const& encoded,
                           std::size_t elem_size,
                           std::optional<SizeType> count)
{
  DBCOMPILER_EXPECTS(spec.num_nodes() == 1,
                     "an encoded value leaf must be a single codec node",
                     NotImplementedError);
  switch (spec.kind()) {
    case CodecKind::plain:
      if (count.has_value()) {
        DBCOMPILER_EXPECTS(encoded.buffer.size() >= static_cast<std::size_t>(*count) * elem_size,
                           "an encoded value buffer is smaller than its element count needs");
      }
      return;
    case CodecKind::for_bitpack:
      DBCOMPILER_EXPECTS(encoded.metadata.packed.bit_width <= 8 * elem_size,
                         "FOR_BITPACK bit_width must fit the element type");
      return;
    case CodecKind::delta_bitpack: {
      DeltaBitpackMetadata const params = encoded.metadata.delta_bitpack;
      DBCOMPILER_EXPECTS(params.bit_width <= 8 * elem_size,
                         "DELTA_BITPACK bit_width must fit the element type");
      if (count.has_value()) {
        DBCOMPILER_EXPECTS(
          encoded.buffer.size() >= delta_bitpack_payload_bytes(*count, params.bit_width),
          "DELTA_BITPACK payload is smaller than its element count needs");
      }
      return;
    }
    case CodecKind::linear: {
      LinearMetadata const params = encoded.metadata.linear;
      DBCOMPILER_EXPECTS(params.bit_width <= 8 * elem_size,
                         "LINEAR bit_width must fit the element type");
      if (count.has_value()) {
        DBCOMPILER_EXPECTS(encoded.buffer.size() >= linear_payload_bytes(*count, params.bit_width),
                           "LINEAR payload is smaller than its element count needs");
      }
      return;
    }
    case CodecKind::rle: throw NotImplementedError{"an encoded value leaf cannot itself be RLE"};
  }
  throw LogicError{"validate_leaf_payload: unhandled codec"};
}

void validate_rle_structure(DataType type,
                            SizeType num_rows,
                            EncodedSequence const& data,
                            Buffer const& validity,
                            std::size_t elem_size)
{
  DBCOMPILER_EXPECTS(!type.nullable(), "RLE columns must be non-nullable", NotImplementedError);
  DBCOMPILER_EXPECTS(
    validity.empty(), "RLE columns don't carry a validity mask", NotImplementedError);
  DBCOMPILER_EXPECTS(data.slot(rle_node_offset).buffer.empty(),
                     "an RLE node carries a run count, not a payload of its own");
  DBCOMPILER_EXPECTS(num_rows == 0 || !data.slot(rle_run_ends_offset).buffer.empty(),
                     "an RLE column with rows must have run boundaries");

  RleSpec const& runs = std::get<RleSpec>(data.spec().node());
  DBCOMPILER_EXPECTS(runs.run_values->num_nodes() == 1,
                     "an RLE column's run values must be a single codec node",
                     NotImplementedError);
  if (num_rows == 0) { return; }

  RleMetadata const& node_metadata = data.slot(rle_node_offset).metadata.rle;
  SizeType const num_runs          = node_metadata.num_runs;
  DBCOMPILER_EXPECTS(node_metadata.num_physical_rows >= num_runs,
                     "an RLE node must record the row count its runs cover");
  validate_leaf_payload(*runs.run_values, data.slot(rle_run_values_offset), elem_size, num_runs);

  SizeType const num_boundaries = num_runs + 1;
  EncodedSlot const& run_ends   = data.slot(rle_run_ends_offset);
  if (runs.run_ends->is_plain()) {
    DBCOMPILER_EXPECTS(
      run_ends.buffer.size() >= static_cast<std::size_t>(num_boundaries) * sizeof(SizeType),
      "an RLE column's run-boundary buffer is smaller than the run count needs");
  } else if (runs.run_ends->kind() == CodecKind::delta_bitpack) {
    unsigned int const bit_width = run_ends.metadata.delta_bitpack.bit_width;
    DBCOMPILER_EXPECTS(bit_width <= 8 * sizeof(SizeType),
                       "DELTA_BITPACK run-boundary bit_width must fit a SizeType");
    DBCOMPILER_EXPECTS(
      run_ends.buffer.size() >= delta_bitpack_payload_bytes(num_boundaries, bit_width),
      "DELTA_BITPACK run-boundary payload is smaller than the run count needs");
  }
}

void check_buffer_invariants(DataType type,
                             SizeType num_rows,
                             EncodedSequence const& data,
                             Buffer const& varlen,
                             Buffer const& validity,
                             std::shared_ptr<PositionList> const& pos_list)
{
  DBCOMPILER_EXPECTS(!data.empty(), "Column data must be a value stream, even an empty one");
  // Rows have to be stored somewhere, but which node stores them is the codec's business: an
  // interior node like RLE's carries parameters and no payload at all.
  bool const has_payload =
    std::any_of(data.slots().begin(), data.slots().end(), [](EncodedSlot const& slot) {
      return !slot.buffer.empty();
    });
  DBCOMPILER_EXPECTS(num_rows == 0 || has_payload,
                     "Column data must hold bytes when num_rows is positive");
  DBCOMPILER_EXPECTS(varlen.data() != nullptr || varlen.size() == 0,
                     "varlen size must be zero when varlen is empty");
  DBCOMPILER_EXPECTS(type.type_id() == DataType::STRING || varlen.empty(),
                     "non-string columns must not set varlen");

  auto const elem_size    = fixed_element_size(type.type_id());
  bool const has_pos_list = pos_list != nullptr;

  // With a position list, `num_rows` describes the index layer rather than the value payload.
  if (has_pos_list) {
    DBCOMPILER_EXPECTS(pos_list->size() == static_cast<std::size_t>(num_rows),
                       "Column pos_list size must equal num_rows");
  }

  CodecKind const data_kind = data.spec().kind();
  if (data_kind != CodecKind::plain && data_kind != CodecKind::rle) {
    validate_encoded_value_type(type, validity);
    std::optional<SizeType> payload_count;
    if (!has_pos_list && num_rows > 0) { payload_count = num_rows; }
    validate_leaf_payload(data.spec(), data.slot(0), elem_size, payload_count);
    return;
  }

  if (data_kind == CodecKind::rle) {
    validate_rle_structure(type, num_rows, data, validity, elem_size);
    return;
  }

  DBCOMPILER_EXPECTS(data.spec().is_plain(),
                     "Column: this codec is not supported on a value stream yet",
                     NotImplementedError);
  Buffer const& data_buffer = data.slot(0).buffer;

  // Without a position list, the data buffer must hold one element per row.
  if (!has_pos_list) {
    DBCOMPILER_EXPECTS(data_buffer.size() >= static_cast<std::size_t>(num_rows) * elem_size,
                       "Column data buffer is smaller than num_rows * element_size");
  }

  // Validity is 1 byte per row. For columns with a position list it applies to the physical
  // entries in `data`; otherwise it applies to `num_rows`.
  if (!validity.empty()) {
    auto const physical_rows =
      has_pos_list ? data_buffer.size() / elem_size : static_cast<std::size_t>(num_rows);
    DBCOMPILER_EXPECTS(validity.size() >= physical_rows,
                       "Column validity buffer is smaller than the row count it covers");
  }
}

}  // namespace

Column::Column(DataType type,
               SizeType num_rows,
               EncodedSequence data,
               Buffer validity,
               Buffer varlen,
               std::shared_ptr<PositionList> pos_list)
  : type_(type),
    num_rows_(num_rows),
    data_(std::move(data)),
    varlen_(std::move(varlen)),
    validity_(std::move(validity)),
    pos_list_(std::move(pos_list))
{ check_buffer_invariants(type_, num_rows_, data_, varlen_, validity_, pos_list_); }

Column::Column(ColumnContents contents)
  : type_(contents.type),
    num_rows_(contents.num_rows),
    data_(std::move(contents.data)),
    varlen_(std::move(contents.varlen)),
    validity_(std::move(contents.validity)),
    pos_list_(std::move(contents.pos_list))
{ check_buffer_invariants(type_, num_rows_, data_, varlen_, validity_, pos_list_); }

std::unique_ptr<Column> Column::create_fixed_width_column(DataType type,
                                                          SizeType num_rows,
                                                          rmm::cuda_stream_view stream,
                                                          rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(type.type_id() != DataType::STRING,
                     "Column::create_fixed_width_column: string columns are not yet supported");

  auto data_buffer = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(num_rows) * fixed_element_size(type.type_id()), stream, mr);

  Buffer validity{};
  if (type.nullable()) { validity = std::make_unique<rmm::device_buffer>(num_rows, stream, mr); }

  return std::make_unique<Column>(
    type, num_rows, Buffer{std::move(data_buffer)}, std::move(validity));
}

std::unique_ptr<Column> Column::view() const
{
  return std::make_unique<Column>(type_,
                                  num_rows_,
                                  data_.view(),
                                  Buffer{validity(), validity_size(), validity_.memory_resource()},
                                  Buffer{varlen(), varlen_size(), varlen_.memory_resource()},
                                  pos_list_);
}

void* Column::mutable_data()
{
  DBCOMPILER_EXPECTS(owns_data(), "mutable_data() requires an owning column");
  return data_.slot(0).buffer.mutable_data();
}

void Column::decode_rle_run_ends(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::rle,
                     "Column::decode_rle_run_ends: column is not RLE-encoded");
  RleSpec const& node = std::get<RleSpec>(data_.spec().node());
  if (node.run_ends->is_plain()) { return; }
  DBCOMPILER_EXPECTS(node.run_ends->kind() == CodecKind::delta_bitpack,
                     "Column::decode_rle_run_ends: this run-boundary encoding cannot be restored",
                     NotImplementedError);
  // `rle_run_ends_offset` names the boundary slot only while the run values occupy a single node.
  DBCOMPILER_EXPECTS(node.run_values->num_nodes() == 1,
                     "Column::decode_rle_run_ends: an RLE tree with a cascade under its run values "
                     "is not supported",
                     NotImplementedError);
  SizeType const count        = data_.slot(rle_node_offset).metadata.rle.num_runs + 1;
  EncodedSlot const& run_ends = data_.slot(rle_run_ends_offset);
  Buffer boundaries =
    decode_full_stream<SizeType>(node.run_ends->kind(), run_ends, count, stream, mr);
  // The decode still reads the payload on `stream`; order its release after that.
  data_.set_stream(stream);
  data_.replace_subtree(rle_run_ends_offset, std::move(boundaries));
}

void Column::decode_rle_run_values(rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr,
                                   AccessClass readable_at)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::rle,
                     "Column::decode_rle_run_values: column is not RLE-encoded");
  RleSpec const& node = std::get<RleSpec>(data_.spec().node());
  if (node.run_values->access_class() <= readable_at) { return; }
  DBCOMPILER_EXPECTS(node.run_values->num_nodes() == 1,
                     "Column::decode_rle_run_values: a run-values cascade cannot be restored",
                     NotImplementedError);

  SizeType const count          = data_.slot(rle_node_offset).metadata.rle.num_runs;
  EncodedSlot const& run_values = data_.slot(rle_run_values_offset);
  Buffer values = decode_full_stream(node.run_values->kind(), run_values, type_, count, stream, mr);
  // The decode still reads the payload on `stream`; order its release after that.
  data_.set_stream(stream);
  data_.replace_subtree(rle_run_values_offset, std::move(values));
}

void Column::decode_rle_to_pos_list(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::rle,
                     "Column::decode_rle_to_pos_list: column is not RLE-encoded");
  DBCOMPILER_EXPECTS(type_.type_id() == DataType::INT64,
                     "Column::decode_rle_to_pos_list: RLE decode supports only INT64 columns",
                     NotImplementedError);
  // The binary search below lands on an arbitrary boundary, so delta-bitpacked ones are restored
  // first. This is the column's first use of them, and afterwards it is an ordinary RLE tree.
  decode_rle_run_ends(stream, mr);

  unsigned int const num_runs = data_.slot(rle_node_offset).metadata.rle.num_runs;

  // Map each logical row to its run; null row indices represent the dense identity mapping.
  SizeType const* const row_indices = pos_list_ == nullptr ? nullptr : pos_list_->indices();
  auto run_index_pos_list           = PositionList::from_device_uvector(gather_rle_run_indices(
    static_cast<SizeType const*>(data_.slot(rle_run_ends_offset).buffer.data()),
    num_runs,
    row_indices,
    num_rows_,
    stream,
    mr));

  // Peel the run values out without copying them, preserving their codec for the later gather. The
  // gather above still reads the boundaries on `stream`, so order their release after it first.
  data_.set_stream(stream);
  data_ = data_.release_subtree(rle_run_values_offset);

  // The gather above still reads the old indices too; order their release after it as well.
  if (pos_list_ != nullptr) { pos_list_->set_stream(stream); }
  pos_list_ = std::move(run_index_pos_list);
}

void Column::reindex(std::shared_ptr<PositionList> pos_list)
{
  DBCOMPILER_EXPECTS(pos_list != nullptr, "reindex: pos_list must not be null");
  DBCOMPILER_EXPECTS(
    pos_list->size() <= static_cast<std::size_t>(std::numeric_limits<SizeType>::max()),
    "reindex: pos_list size exceeds SizeType range");
  num_rows_ = static_cast<SizeType>(pos_list->size());
  pos_list_ = std::move(pos_list);
}

void Column::gather_varlen_dense(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(type_.type_id() == DataType::STRING,
                     "Column::gather_varlen_dense requires a STRING column");
  DBCOMPILER_EXPECTS(pos_list_ == nullptr,
                     "Column::gather_varlen_dense requires directly indexed StringView data");
  DBCOMPILER_EXPECTS(data_.spec().is_plain(),
                     "Column::gather_varlen_dense requires plain StringView data",
                     NotImplementedError);

  // Offsets are rewritten in place, so borrowed StringView words first become mutable. Copying a
  // borrowed validity mask at the same ownership boundary makes the complete STRING column
  // independent, not only its data/varlen pair.
  if (!owns_data()) {
    data_.set_stream(stream);
    data_ = data_.copy(stream, mr);
  }
  if (!validity_.empty() && !validity_.owns()) {
    validity_.set_stream(stream);
    validity_ = validity_.copy(stream, mr);
  }

  if (varlen_.owns()) { return; }
  std::unique_ptr<rmm::device_buffer> gathered_varlen = compact_string_varlen(
    data_.slot(0).buffer.mutable_data(), num_rows_, varlen(), validity(), stream, mr);
  varlen_ = gathered_varlen != nullptr ? Buffer{std::move(gathered_varlen)} : Buffer{};
}

void Column::relocate(rmm::cuda_stream_view stream,
                      rmm::device_async_resource_ref mr,
                      BufferMask buffers)
{
  // Residency is per buffer, so copy only the selected buffers that reside outside `mr` and leave
  // the rest untouched.
  auto relocate_buffer = [&](Buffer& buffer) {
    if (buffer.empty() || buffer.memory_resource() == mr) { return; }
    Buffer copied = buffer.copy(stream, mr);
    // Retarget the deallocation onto `stream` so it is ordered after the copy.
    buffer.set_stream(stream);
    buffer = std::move(copied);
  };
  // Every node of the value tree is its own allocation, so residency is decided per node.
  if ((buffers & data_buffer) != 0) {
    for (unsigned int slot_idx = 0; slot_idx < data_.num_slots(); ++slot_idx) {
      relocate_buffer(data_.slot(slot_idx).buffer);
    }
  }
  if ((buffers & validity_buffer) != 0) { relocate_buffer(validity_); }
  if ((buffers & varlen_buffer) != 0) { relocate_buffer(varlen_); }
  if ((buffers & pos_list_buffer) != 0 && pos_list_ != nullptr &&
      pos_list_->memory_resource() != mr) {
    std::shared_ptr<PositionList> copied = pos_list_->copy(stream, mr);
    // Retarget `pos_list_`'s deallocation onto `stream` to order it after the pending copy.
    pos_list_->set_stream(stream);
    pos_list_ = std::move(copied);
  }
}

void Column::set_stream(rmm::cuda_stream_view stream) { set_stream(stream, all_buffers); }

void Column::set_stream(rmm::cuda_stream_view stream, BufferMask buffers)
{
  if ((buffers & data_buffer) != 0) { data_.set_stream(stream); }
  if ((buffers & varlen_buffer) != 0) { varlen_.set_stream(stream); }
  if ((buffers & validity_buffer) != 0) { validity_.set_stream(stream); }
  if ((buffers & pos_list_buffer) != 0 && pos_list_ != nullptr) { pos_list_->set_stream(stream); }
}

ColumnContents Column::release()
{
  return {type_,
          num_rows_,
          std::move(data_),
          std::move(varlen_),
          std::move(pos_list_),
          std::move(validity_)};
}

}  // namespace dbcompiler
