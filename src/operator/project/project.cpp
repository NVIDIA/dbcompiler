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
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

constexpr SizeType project_block_size    = 128;
constexpr SizeType project_max_grid_size = 80000;

}  // namespace

ProjectCodeContainer::ProjectCodeContainer(NvvmSource source)
{
  add_link_unit(
    {/*nvrtc_sources=*/},
    {std::move(source)},
    {KernelObject{PROJECT_KERNEL_LTOIR_PATH, PROJECT_KERNEL_RELOC_PATH, "project_kernel"}},
    [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void ProjectCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  project_kernel_         = module.get_function("project_kernel");
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(project_kernel_));
}

CUfunction ProjectCodeContainer::project_kernel() const { return project_kernel_; }

SizeType ProjectCodeContainer::max_dynamic_smem_bytes() const { return max_dynamic_smem_bytes_; }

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
                                 std::vector<DataType> computed_column_types,
                                 std::vector<SizeType> preload_columns,
                                 SizeType tile_rows)
  : code_{code},
    output_columns_{std::move(output_columns)},
    computed_column_types_{std::move(computed_column_types)},
    preload_columns_{std::move(preload_columns)},
    tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS((code_ != nullptr) == !computed_column_types_.empty(),
                     "ProjectOperator: generated code and computed columns must be provided "
                     "together");
  DBCOMPILER_EXPECTS(preload_columns_.empty() || code_ != nullptr,
                     "ProjectOperator: input columns cannot be preloaded without computed "
                     "expressions");
  DBCOMPILER_EXPECTS(tile_rows_ % 128 == 0 && tile_rows_ >= project_block_size,
                     "ProjectOperator: tile_rows must be a positive multiple of 128 and >= the "
                     "kernel block size");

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

    ColumnLayoutResult input_layout = input->column_layout(preload_columns_, tile_rows_, stream);
    std::size_t const smem_bytes    = input_layout.tile_buffer_bytes;
    DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
                       "ProjectOperator: staged TMA tile exceeds the kernel's dynamic "
                       "shared-memory limit; reduce tile_rows or the preloaded column set");

    if (num_rows > 0) {
      std::unique_ptr<rmm::device_uvector<void*>> output_layout =
        computed_table->mutable_column_layout(stream, mr);
      SizeType const grid_size =
        std::min(divide_round_up(num_rows, tile_rows_), project_max_grid_size);
      SizeType num_rows_argument        = num_rows;
      SizeType tile_rows_argument       = tile_rows_;
      void** output_columns             = output_layout->data();
      SizeType preload_enabled_argument = preload_columns_.empty() ? 0 : 1;
      void* arguments[]                 = {&input_layout.cols,
                                           &num_rows_argument,
                                           &tile_rows_argument,
                                           &output_columns,
                                           &preload_enabled_argument};
      DBCOMPILER_CU_TRY(cuLaunchKernel(code_->project_kernel(),
                                       grid_size,
                                       1,
                                       1,
                                       project_block_size,
                                       1,
                                       1,
                                       static_cast<unsigned int>(smem_bytes),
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
