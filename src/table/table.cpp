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
  rmm::cuda_stream_view stream) const
{
  auto const num_cols    = num_columns();
  auto const num_entries = 4 * num_cols;
  std::vector<void const*> host_ptrs(num_entries);
  for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
    host_ptrs[4 * col_idx]     = column(col_idx)->data();
    host_ptrs[4 * col_idx + 1] = column(col_idx)->varlen();
    host_ptrs[4 * col_idx + 2] =
      column(col_idx)->dict_indices() ? column(col_idx)->dict_indices()->data() : nullptr;
    host_ptrs[4 * col_idx + 3] = column(col_idx)->validity();
  }
  return copy_to_device(host_ptrs, stream);
}

std::unique_ptr<rmm::device_uvector<void*>> Table::mutable_column_device_ptrs(
  rmm::cuda_stream_view stream)
{
  auto const num_cols    = num_columns();
  auto const num_entries = 4 * num_cols;
  std::vector<void*> host_ptrs(num_entries);
  for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
    DBCOMPILER_EXPECTS(column(col_idx)->dict_indices() == nullptr,
                       "mutable_column_device_ptrs: output columns must not be dictionary-encoded");
    host_ptrs[4 * col_idx]     = column(col_idx)->mutable_data();
    host_ptrs[4 * col_idx + 1] = column(col_idx)->mutable_varlen();
    host_ptrs[4 * col_idx + 2] = nullptr;
    host_ptrs[4 * col_idx + 3] = column(col_idx)->mutable_validity();
  }
  return copy_to_device(host_ptrs, stream);
}

std::unique_ptr<Table> Table::view() const
{
  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(columns_.size());
  for (auto const& col : columns_) {
    view_columns.push_back(std::make_unique<Column>(col->type(),
                                                    col->num_rows(),
                                                    Buffer{col->data(), col->data_size()},
                                                    Buffer{col->validity(), col->validity_size()},
                                                    Buffer{col->varlen(), col->varlen_size()},
                                                    col->dict_indices()));
  }
  return std::make_unique<Table>(num_rows_, std::move(view_columns));
}

}  // namespace dbcompiler
