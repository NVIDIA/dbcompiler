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
#include <dbcompiler/utilities/helper.hpp>

#include <cuda.h>

#include <algorithm>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dbcompiler {

ProjectCodeContainer::ProjectCodeContainer(NvvmSource source)
{
  add_link_unit(
    {/*nvrtc_sources=*/},
    {std::move(source)},
    {KernelObject{PROJECT_KERNEL_LTOIR_PATH, PROJECT_KERNEL_RELOC_PATH, "project_kernel"}},
    [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void ProjectCodeContainer::resolve_kernels(LTOIRModule const& module)
{ project_kernel_ = module.get_function("project_kernel"); }

CUfunction ProjectCodeContainer::project_kernel() const { return project_kernel_; }

ProjectOperator::ProjectOperator(std::vector<SizeType> column_indices) : code_{nullptr}
{
  output_columns_.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    output_columns_.push_back(ProjectColumn{ProjectColumn::Source::input_column, column_idx});
  }

  std::unordered_set<SizeType> seen;
  seen.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    DBCOMPILER_EXPECTS(seen.insert(column_idx).second,
                       "ProjectOperator: projection contains a duplicate input column index");
  }
}

ProjectOperator::ProjectOperator(ProjectCodeContainer const* code,
                                 std::vector<ProjectColumn> output_columns,
                                 std::vector<DataType> computed_column_types)
  : code_{code},
    output_columns_{std::move(output_columns)},
    computed_column_types_{std::move(computed_column_types)}
{
  DBCOMPILER_EXPECTS((code_ != nullptr) == !computed_column_types_.empty(),
                     "ProjectOperator: generated code and computed columns must be provided "
                     "together");

  std::unordered_set<SizeType> seen_input_columns;
  std::vector<bool> seen_computed_columns(computed_column_types_.size(), false);
  for (ProjectColumn const& output_column : output_columns_) {
    if (output_column.source == ProjectColumn::Source::input_column) {
      DBCOMPILER_EXPECTS(seen_input_columns.insert(output_column.column_idx).second,
                         "ProjectOperator: projection contains a duplicate input column index");
      continue;
    }
    DBCOMPILER_EXPECTS(
      output_column.column_idx < computed_column_types_.size(),
      "ProjectOperator: computed column index is out of range of the computed schema");
    DBCOMPILER_EXPECTS(!seen_computed_columns[output_column.column_idx],
                       "ProjectOperator: projection contains a duplicate computed column index");
    seen_computed_columns[output_column.column_idx] = true;
  }
  DBCOMPILER_EXPECTS(
    std::all_of(
      seen_computed_columns.begin(), seen_computed_columns.end(), [](bool seen) { return seen; }),
    "ProjectOperator: every computed column must appear exactly once in the output");

  for (DataType const type : computed_column_types_) {
    DBCOMPILER_EXPECTS(!type.nullable(),
                       "ProjectOperator: nullable computed columns are not supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(type.type_id() != DataType::STRING,
                       "ProjectOperator: computed STRING columns are not supported; move an input "
                       "column instead",
                       NotImplementedError);
  }
}

OperatorState ProjectOperator::execute(std::unique_ptr<Table> input,
                                       std::unique_ptr<Table>& output,
                                       rmm::cuda_stream_view stream,
                                       rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "ProjectOperator::execute requires non-null input");

  SizeType const num_rows    = input->num_rows();
  SizeType const num_columns = input->num_columns();
  for (ProjectColumn const& output_column : output_columns_) {
    if (output_column.source == ProjectColumn::Source::input_column) {
      DBCOMPILER_EXPECTS(output_column.column_idx < num_columns,
                         "ProjectOperator: input column index is out of range for input chunk");
    }
  }

  // Evaluate the expressions for computed columns.
  std::unique_ptr<Table> computed_table;
  if (!computed_column_types_.empty()) {
    std::vector<std::unique_ptr<Column>> computed_columns;
    computed_columns.reserve(computed_column_types_.size());
    for (DataType const type : computed_column_types_) {
      computed_columns.push_back(Column::create_fixed_width_column(type, num_rows, stream, mr));
    }
    computed_table = std::make_unique<Table>(num_rows, std::move(computed_columns));

    if (num_rows > 0) {
      ColumnLayoutResult input_layout = input->column_layout({}, 0, stream);
      std::unique_ptr<rmm::device_uvector<void*>> output_layout =
        computed_table->mutable_column_layout(stream, mr);
      constexpr int block_size    = 128;
      constexpr int max_grid_size = 80000;
      SizeType const grid_size =
        std::min(divide_round_up(num_rows, static_cast<SizeType>(block_size)),
                 static_cast<SizeType>(max_grid_size));
      SizeType num_rows_argument = num_rows;
      void** output_columns      = output_layout->data();
      void* arguments[]          = {&input_layout.cols, &num_rows_argument, &output_columns};
      DBCOMPILER_CU_TRY(cuLaunchKernel(code_->project_kernel(),
                                       grid_size,
                                       1,
                                       1,
                                       block_size,
                                       1,
                                       1,
                                       0,
                                       stream.value(),
                                       arguments,
                                       nullptr));
    }
  }

  // Assemble the output columns by moving the input and computed columns.
  std::vector<std::unique_ptr<Column>> input_columns = input->release();
  std::vector<std::unique_ptr<Column>> computed_columns =
    computed_table == nullptr ? std::vector<std::unique_ptr<Column>>{} : computed_table->release();
  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(output_columns_.size());
  for (ProjectColumn const& output_column : output_columns_) {
    if (output_column.source == ProjectColumn::Source::input_column) {
      output_columns.push_back(std::move(input_columns[output_column.column_idx]));
    } else {
      output_columns.push_back(std::move(computed_columns[output_column.column_idx]));
    }
  }

  // The kernel above may still be reading the unselected input columns, which are destroyed when
  // `input_columns` goes out of scope. They may have been allocated on a different stream, so
  // their deallocation is not necessarily ordered after the launch; retarget it onto `stream`.
  // This could happen, for example, if the project's pipeline starts with a ResultEmitter source.
  if (!computed_column_types_.empty() && num_rows > 0) {
    for (std::unique_ptr<Column> const& dropped_column : input_columns) {
      if (dropped_column != nullptr) { dropped_column->set_stream(stream); }
    }
  }

  output = std::make_unique<Table>(num_rows, std::move(output_columns));
  return OperatorState::finished;
}

}  // namespace dbcompiler
