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

#include <dbcompiler/compression/codec_host.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

std::shared_ptr<PositionList> copy_pos_list(
  std::shared_ptr<PositionList> const& pos_list,
  std::unordered_map<PositionList const*, std::shared_ptr<PositionList>>& copied_by_original,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  if (pos_list == nullptr) { return nullptr; }
  auto const it = copied_by_original.find(pos_list.get());
  if (it != copied_by_original.end()) { return it->second; }

  SizeType const count = pos_list->size();
  rmm::device_uvector<SizeType> indices(static_cast<std::size_t>(count), stream, mr);
  if (count > 0) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(indices.data(),
                                        pos_list->data(),
                                        static_cast<std::size_t>(count) * sizeof(SizeType),
                                        cudaMemcpyDefault,
                                        stream.value()));
  }

  std::shared_ptr<PositionList> copied = PositionList::from_device_uvector(std::move(indices));
  copied_by_original.emplace(pos_list.get(), copied);
  return copied;
}

}  // namespace

Table::Table(SizeType num_rows, std::vector<std::unique_ptr<Column>> columns)
  : num_rows_(num_rows), columns_(std::move(columns))
{
  for (auto const& col : columns_) {
    DBCOMPILER_EXPECTS(col != nullptr, "Table columns must not be null");
    DBCOMPILER_EXPECTS(col->num_rows() == num_rows_,
                       "Table column row count must match the table row count");
  }
}

std::unique_ptr<rmm::device_uvector<void const*>> Table::column_device_ptrs(
  rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) const
{
  auto const num_cols    = num_columns();
  auto const num_entries = 4 * num_cols;
  std::vector<void const*> host_ptrs(num_entries);
  for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
    host_ptrs[4 * col_idx]     = column(col_idx)->data();
    host_ptrs[4 * col_idx + 1] = column(col_idx)->varlen();
    host_ptrs[4 * col_idx + 2] =
      column(col_idx)->pos_list() ? column(col_idx)->pos_list()->data() : nullptr;
    host_ptrs[4 * col_idx + 3] = column(col_idx)->validity();
  }
  return copy_to_device(host_ptrs, stream, mr);
}

std::unique_ptr<rmm::device_uvector<void*>> Table::mutable_column_device_ptrs(
  rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  auto const num_cols    = num_columns();
  auto const num_entries = 4 * num_cols;
  std::vector<void*> host_ptrs(num_entries);
  for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
    DBCOMPILER_EXPECTS(column(col_idx)->pos_list() == nullptr,
                       "mutable_column_device_ptrs: output columns must not carry a position list");
    host_ptrs[4 * col_idx]     = column(col_idx)->mutable_data();
    host_ptrs[4 * col_idx + 1] = column(col_idx)->mutable_varlen();
    host_ptrs[4 * col_idx + 2] = nullptr;
    host_ptrs[4 * col_idx + 3] = column(col_idx)->mutable_validity();
  }
  return copy_to_device(host_ptrs, stream, mr);
}

ColumnLayoutResult Table::column_layout(std::vector<SizeType> const& preload_columns,
                                        SizeType tile_rows,
                                        rmm::cuda_stream_view stream) const
{
  SizeType const num_cols = num_columns();
  DBCOMPILER_EXPECTS(num_cols <= static_cast<SizeType>(column_layout_max_columns),
                     "Table::column_layout: table exceeds column_layout_max_columns columns",
                     NotImplementedError);
  if (!preload_columns.empty()) {
    DBCOMPILER_EXPECTS(tile_rows > 0 && tile_rows % 128 == 0,
                       "Table::column_layout: tile_rows must be a positive multiple of 128 when "
                       "preloading columns");
  }

  ColumnLayoutResult result;
  ColumnLayout& cols = result.cols;

  // staged[col] is true when that column should be preloaded into the shared-memory tile; false
  // means the kernel reads it directly from global memory.
  std::vector<bool> staged(static_cast<std::size_t>(num_cols), false);
  for (SizeType const col : preload_columns) {
    DBCOMPILER_EXPECTS(col < num_cols, "Table::column_layout: preload column index out of range");
    Column const* table_column = column(col);
    DBCOMPILER_EXPECTS(table_column->type().type_id() != DataType::STRING,
                       "Table::column_layout: preloading variable-length columns is not supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(table_column->pos_list() == nullptr,
                       "Table::column_layout: preloading position-list-backed columns is not "
                       "supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(!table_column->has_validity_mask(),
                       "Table::column_layout: preloading columns with a validity mask is not "
                       "supported",
                       NotImplementedError);
    std::size_t const elem_size = fixed_element_size(table_column->type().type_id());
    DBCOMPILER_EXPECTS(
      elem_size > 0 && elem_size <= 8,
      "Table::column_layout: preloaded columns must be fixed-width and at most 8 bytes",
      NotImplementedError);
    staged[col] = true;
  }

  // Fill the descriptor per column: codec metadata + buffer bases (header stripped). Non-staged
  // columns keep the `column_layout_not_preloaded` sentinel.
  for (SizeType col = 0; col < num_cols; ++col) {
    Column const* table_column    = column(col);
    Compression const compression = table_column->data_compression();
    std::size_t const elem_size   = fixed_element_size(table_column->type().type_id());
    CompressionMetadata const meta =
      codec_read_column_meta(compression, table_column->data(), elem_size, stream);
    cols.comp_metadata[4 * col]  = meta;
    cols.buffer_ptr[4 * col + 0] = codec_packed_base(compression, table_column->data());
    cols.buffer_ptr[4 * col + 1] = table_column->varlen();
    // A non-staged column may carry a position list.
    // Staged columns are asserted dense above, so their position-list slot stays null.
    std::shared_ptr<PositionList> const& pos_list = table_column->pos_list();
    cols.buffer_ptr[4 * col + 2]                  = pos_list ? pos_list->data() : nullptr;
    cols.buffer_ptr[4 * col + 3]                  = table_column->validity();
    cols.shared_offset[4 * col]                   = column_layout_not_preloaded;
  }

  // Reserve a 16B-aligned shared tile slice for each staged column: one tile's packed bytes padded
  // to cp.async.bulk's 16B granularity, plus 16B so word-sized loads stay inside the slice.
  unsigned int running_offset = 0;
  for (SizeType col = 0; col < num_cols; ++col) {
    if (!staged[col]) { continue; }
    std::size_t const packed_bits =
      static_cast<std::size_t>(tile_rows) * cols.comp_metadata[4 * col].bit_width;
    std::size_t const packed_bytes = divide_round_up(packed_bits, std::size_t{8});
    std::size_t const reservation  = ((packed_bytes + 15) & ~std::size_t{15}) + 16;
    cols.shared_offset[4 * col]    = running_offset;
    running_offset += static_cast<unsigned int>(reservation);
    result.tile_buffer_bytes += reservation;
  }

  return result;
}

std::unique_ptr<Table> Table::view() const
{
  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(columns_.size());
  for (auto const& col : columns_) {
    view_columns.push_back(col->view());
  }
  return std::make_unique<Table>(num_rows_, std::move(view_columns));
}

std::unique_ptr<Table> Table::view(std::vector<SizeType> const& projection) const
{
  DBCOMPILER_EXPECTS(!projection.empty(), "Table::view: projection must be non-empty");

  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(projection.size());
  for (SizeType const col_idx : projection) {
    DBCOMPILER_EXPECTS(col_idx < num_columns(), "Table::view: projection index out of range");
    view_columns.push_back(columns_[col_idx]->view());
  }
  return std::make_unique<Table>(num_rows_, std::move(view_columns));
}

std::unique_ptr<Table> Table::view(SizeType start_idx,
                                   SizeType end_idx,
                                   std::vector<SizeType> const& projection) const
{
  DBCOMPILER_EXPECTS(start_idx <= end_idx, "Table::view: start_idx must be <= end_idx");
  DBCOMPILER_EXPECTS(end_idx <= num_rows_, "Table::view: end_idx must be <= num_rows()");
  DBCOMPILER_EXPECTS(!projection.empty(), "Table::view: projection must be non-empty");

  for (SizeType const col_idx : projection) {
    DBCOMPILER_EXPECTS(col_idx < num_columns(), "Table::view: projection index out of range");
  }

  SizeType const slice_rows = end_idx - start_idx;
  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(projection.size());
  for (SizeType const col_idx : projection) {
    Column const* col = columns_[col_idx].get();

    // A compressed column's data buffer is a self-describing blob, not a dense array, so it cannot
    // be row-sliced; only whole-partition views are supported. The view carries the full blob and
    // its compression tag through unchanged.
    if (col->data_compression() != Compression::NONE) {
      DBCOMPILER_EXPECTS(start_idx == 0 && end_idx == num_rows_,
                         "Table::view: row-slicing a compressed column is not yet supported",
                         NotImplementedError);
      view_columns.push_back(col->view());
      continue;
    }

    if (auto const& pos_list = col->pos_list()) {
      SizeType const* pos_list_data = slice_rows > 0 ? pos_list->data() + start_idx : nullptr;
      view_columns.push_back(
        std::make_unique<Column>(col->type(),
                                 slice_rows,
                                 Buffer{col->data(), col->data_size()},
                                 Buffer{col->validity(), col->validity_size()},
                                 Buffer{col->varlen(), col->varlen_size()},
                                 PositionList::borrow(pos_list_data, slice_rows)));
      continue;
    }

    std::size_t const elem_size = fixed_element_size(col->type().type_id());

    // Slice the fixed-width data buffer to the requested row range.
    Buffer data_view;
    if (slice_rows > 0) {
      std::byte const* data_base = static_cast<std::byte const*>(col->data()) +
                                   static_cast<std::size_t>(start_idx) * elem_size;
      data_view = Buffer{data_base, static_cast<std::size_t>(slice_rows) * elem_size};
    }

    // Slice the validity mask to the same row range when one is materialized.
    Buffer validity_view;
    if (col->has_validity_mask() && slice_rows > 0) {
      std::byte const* validity_base = static_cast<std::byte const*>(col->validity()) + start_idx;
      validity_view                  = Buffer{validity_base, slice_rows};
    }

    // STRING long-form offsets are absolute into the source varlen buffer, so the slice
    // shares the full buffer unchanged. Non-string columns carry an empty varlen.
    Buffer varlen_view{col->varlen(), col->varlen_size()};

    view_columns.push_back(std::make_unique<Column>(col->type(),
                                                    slice_rows,
                                                    std::move(data_view),
                                                    std::move(validity_view),
                                                    std::move(varlen_view)));
  }
  return std::make_unique<Table>(slice_rows, std::move(view_columns));
}

std::unique_ptr<Table> Table::copy(rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr) const
{
  std::vector<std::unique_ptr<Column>> copied_columns;
  copied_columns.reserve(columns_.size());
  std::unordered_map<PositionList const*, std::shared_ptr<PositionList>> copied_pos_lists;

  for (auto const& column : columns_) {
    Buffer data{column->data(), column->data_size(), column->data_compression()};
    Buffer validity{column->validity(), column->validity_size()};
    Buffer varlen{column->varlen(), column->varlen_size()};
    std::shared_ptr<PositionList> pos_list =
      copy_pos_list(column->pos_list(), copied_pos_lists, stream, mr);

    copied_columns.push_back(std::make_unique<Column>(column->type(),
                                                      column->num_rows(),
                                                      data.copy(stream, mr),
                                                      validity.copy(stream, mr),
                                                      varlen.copy(stream, mr),
                                                      std::move(pos_list)));
  }

  return std::make_unique<Table>(num_rows_, std::move(copied_columns));
}

}  // namespace dbcompiler
