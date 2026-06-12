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
#include <dbcompiler/operator/project.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>

#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dbcompiler {

ProjectOperator::ProjectOperator(std::vector<SizeType> column_indices)
  : column_indices_{std::move(column_indices)}
{
  std::unordered_set<SizeType> seen;
  seen.reserve(column_indices_.size());
  for (SizeType const column_idx : column_indices_) {
    DBCOMPILER_EXPECTS(seen.insert(column_idx).second,
                       "ProjectOperator: projection contains a duplicate column index");
  }
}

OperatorState ProjectOperator::execute(std::unique_ptr<Table> input,
                                       std::unique_ptr<Table>& output,
                                       rmm::cuda_stream_view /* stream */,
                                       rmm::device_async_resource_ref /* mr */)
{
  DBCOMPILER_EXPECTS(input != nullptr, "ProjectOperator::execute requires non-null input");

  SizeType const num_rows    = input->num_rows();
  SizeType const num_columns = input->num_columns();

  // Validate every index before moving any column so that a bad index leaves the input intact.
  for (SizeType const column_idx : column_indices_) {
    DBCOMPILER_EXPECTS(column_idx < num_columns,
                       "ProjectOperator: column index out of range for input chunk");
  }

  // Move the kept columns into the output in the configured order, dropping the rest when the
  // released vector goes out of scope.
  std::vector<std::unique_ptr<Column>> input_columns = input->release();
  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(column_indices_.size());
  for (SizeType const column_idx : column_indices_) {
    output_columns.push_back(std::move(input_columns[column_idx]));
  }

  output = std::make_unique<Table>(num_rows, std::move(output_columns));
  return OperatorState::finished;
}

}  // namespace dbcompiler
