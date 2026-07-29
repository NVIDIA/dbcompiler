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

#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <utility>

namespace dbcompiler {

namespace {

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

  // These are properties of a whole-column codec: it consumes every row of the column, so nothing
  // else may reinterpret the rows underneath it. Once a codec tree can sit behind a position list
  // -- which is exactly what peeling an RLE node's run values produces -- they become properties of
  // individual nodes instead.
  CodecKind const data_kind = data.spec().kind();
  if (data_kind == CodecKind::for_bitpack) {
    auto const type_id = type.type_id();
    DBCOMPILER_EXPECTS(type_id == DataType::INT32 || type_id == DataType::DATE ||
                         type_id == DataType::INT64 || type_id == DataType::DECIMAL64,
                       "FOR-bitpack supports only INT32/DATE/INT64/DECIMAL64 columns",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(
      !type.nullable(), "FOR-bitpack columns must be non-nullable", NotImplementedError);
    DBCOMPILER_EXPECTS(
      validity.empty(), "FOR-bitpack columns must not carry a validity mask", NotImplementedError);
    DBCOMPILER_EXPECTS(
      !has_pos_list, "FOR-bitpack columns must not carry a position list", NotImplementedError);
    
    return;
  }

  if (data.spec().kind() == CodecKind::rle) {
    DBCOMPILER_EXPECTS(!type.nullable(), "RLE columns must be non-nullable", NotImplementedError);
    DBCOMPILER_EXPECTS(
      validity.empty(), "RLE columns don't carry a validity mask", NotImplementedError);
    DBCOMPILER_EXPECTS(
      !has_pos_list, "RLE columns don't carry a position list", NotImplementedError);
    DBCOMPILER_EXPECTS(data.slot(rle_node_offset).buffer.empty(),
                       "an RLE node carries a run count, not a payload of its own");
    DBCOMPILER_EXPECTS(num_rows == 0 || !data.slot(rle_run_ends_offset).buffer.empty(),
                       "an RLE column with rows must have run boundaries");
    return;
  }

  DBCOMPILER_EXPECTS(data.spec().is_plain(),
                     "Column: this codec is not supported on a value stream yet",
                     NotImplementedError);
  Buffer const& data_buffer = data.slot(0).buffer;

  // pos_list, when present, indexes the physical data buffer once per logical row.
  if (has_pos_list) {
    DBCOMPILER_EXPECTS(pos_list->size() == static_cast<std::size_t>(num_rows),
                       "Column pos_list size must equal num_rows");
  } else {
    // Without a position list, the data buffer must hold one element per row.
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

void Column::reindex(std::shared_ptr<PositionList> pos_list)
{
  DBCOMPILER_EXPECTS(pos_list != nullptr, "reindex: pos_list must not be null");
  DBCOMPILER_EXPECTS(
    pos_list->size() <= static_cast<std::size_t>(std::numeric_limits<SizeType>::max()),
    "reindex: pos_list size exceeds SizeType range");
  num_rows_ = static_cast<SizeType>(pos_list->size());
  pos_list_ = std::move(pos_list);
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
