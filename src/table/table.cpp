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

#include <dbcompiler/error.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/memory.hpp>

namespace dbcompiler {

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

}  // namespace dbcompiler
