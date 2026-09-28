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
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace dbcompiler {

namespace {

constexpr SizeType project_block_size    = 128;
constexpr SizeType project_max_grid_size = 80000;

std::vector<ComputedColumnPlan> computed_column_plans(
  std::vector<ProjectColumn> const& output_columns)
{
  std::vector<ComputedColumnPlan> plans;
  for (ProjectColumn const& output_column : output_columns) {
    if (ComputedColumnPlan const* plan = std::get_if<ComputedColumnPlan>(&output_column)) {
      plans.push_back(*plan);
    }
  }
  return plans;
}

}  // namespace

ProjectCodeContainer::ProjectCodeContainer(NvvmSource source)
  : preload_columns_{source.preload_columns}
{
  add_link_unit(
    {/*nvrtc_sources=*/},
    {std::move(source)},
    {KernelObject{PROJECT_KERNEL_LTOIR_PATH, PROJECT_KERNEL_RELOC_PATH, "project_kernel"}},
    [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void ProjectCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  project_kernel_         = module.get_kernel("project_kernel");
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(project_kernel_));
}

CUfunction ProjectCodeContainer::project_kernel() const { return project_kernel_.get(); }

SizeType ProjectCodeContainer::max_dynamic_smem_bytes() const { return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& ProjectCodeContainer::preload_columns() const
{ return preload_columns_; }

ProjectOperator::ProjectOperator(std::vector<SizeType> column_indices) : code_{nullptr}
{
  output_columns_.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    output_columns_.push_back(MovedInputColumn{column_idx});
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
                                 SizeType tile_rows)
  : code_{code},
    output_columns_{std::move(output_columns)},
    computed_columns_{computed_column_plans(output_columns_)},
    tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS((code_ != nullptr) == !computed_columns_.empty(),
                     "ProjectOperator: generated code and computed columns must be provided "
                     "together");
  DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(tile_rows_) && tile_rows_ >= project_block_size,
                     "ProjectOperator: tile_rows must be a positive multiple of 128 and >= the "
                     "kernel block size");

  std::unordered_set<SizeType> seen_input_columns;
  for (ProjectColumn const& output_column : output_columns_) {
    if (MovedInputColumn const* moved = std::get_if<MovedInputColumn>(&output_column)) {
      DBCOMPILER_EXPECTS(seen_input_columns.insert(moved->input_column_idx).second,
                         "ProjectOperator: projection contains a duplicate input column index");
    }
  }

  for (ComputedColumnPlan const& plan : computed_columns_) {
    DBCOMPILER_EXPECTS(!plan.type.nullable(),
                       "ProjectOperator: nullable computed columns are not supported",
                       NotImplementedError);
    bool const is_string = plan.type.type_id() == DataType::STRING;
    switch (plan.kind) {
      case ComputedColumnPlan::Kind::fixed_width:
        DBCOMPILER_EXPECTS(!is_string && !plan.view_source.has_value(),
                           "ProjectOperator: a fixed-width computed column must not be a STRING "
                           "and names no view source");
        break;
      case ComputedColumnPlan::Kind::inline_string:
        DBCOMPILER_EXPECTS(is_string && !plan.view_source.has_value(),
                           "ProjectOperator: an inline string column must be a STRING and names "
                           "no view source");
        break;
      case ComputedColumnPlan::Kind::view_string:
        DBCOMPILER_EXPECTS(is_string && plan.view_source.has_value(),
                           "ProjectOperator: a view string column must be a STRING and name the "
                           "input column its views point into");
        break;
    }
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
    if (MovedInputColumn const* moved = std::get_if<MovedInputColumn>(&output_column)) {
      DBCOMPILER_EXPECTS(moved->input_column_idx < num_columns,
                         "ProjectOperator: input column index is out of range for input chunk");
    }
  }

  // Evaluate the expressions for computed columns.
  std::unique_ptr<Table> computed_table;
  if (!computed_columns_.empty()) {
    std::vector<std::unique_ptr<Column>> computed_columns;
    computed_columns.reserve(computed_columns_.size());
    for (ComputedColumnPlan const& plan : computed_columns_) {
      computed_columns.push_back(
        Column::create_fixed_width_column(plan.type, num_rows, stream, mr));
    }
    computed_table = std::make_unique<Table>(num_rows, std::move(computed_columns));

    ColumnLayoutResult input_layout =
      input->column_layout(code_->preload_columns(), tile_rows_, stream);
    std::size_t const smem_bytes = input_layout.tile_buffer_bytes;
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
      SizeType preload_enabled_argument = code_->preload_columns().empty() ? 0 : 1;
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

  // A view string was written as words pointing into its source column's varlen buffer. Gather the
  // referenced bytes into canonical storage owned by the output column, restoring aligned offsets
  // and zero-padded tails while removing its dependency on the source. Fixed-width and inline
  // string results are already complete.
  std::vector<std::unique_ptr<Column>> computed_columns =
    computed_table == nullptr ? std::vector<std::unique_ptr<Column>>{} : computed_table->release();
  for (SizeType computed_idx = 0; computed_idx < computed_columns.size(); ++computed_idx) {
    ComputedColumnPlan const& plan = computed_columns_[computed_idx];
    if (plan.kind != ComputedColumnPlan::Kind::view_string) { continue; }
    DBCOMPILER_EXPECTS(*plan.view_source < num_columns,
                       "ProjectOperator: view string source column is out of range");
    Column const* source = input->column(*plan.view_source);
    DBCOMPILER_EXPECTS(source->type().type_id() == DataType::STRING,
                       "ProjectOperator: view string source column must be a STRING column");
    ColumnContents words = computed_columns[computed_idx]->release();
    // words.varlen is an empty buffer at this point, so we attach a non-owning view of the source
    // column's varlen buffer.
    words.varlen                   = Buffer{source->varlen(),
                                            source->varlen_size(),
                                            source->varlen_memory_resource(),
                                            source->varlen_location()};
    computed_columns[computed_idx] = std::make_unique<Column>(std::move(words));
    computed_columns[computed_idx]->gather_varlen(stream, mr);
  }

  // Assemble the output columns by moving the input and computed columns, the latter in the order
  // they appear among the outputs.
  std::vector<std::unique_ptr<Column>> input_columns = input->release();
  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(output_columns_.size());
  SizeType next_computed_idx = 0;
  for (ProjectColumn const& output_column : output_columns_) {
    if (MovedInputColumn const* moved = std::get_if<MovedInputColumn>(&output_column)) {
      output_columns.push_back(std::move(input_columns[moved->input_column_idx]));
    } else {
      output_columns.push_back(std::move(computed_columns[next_computed_idx++]));
    }
  }

  // The kernel above may still be reading the unselected input columns, which are destroyed when
  // `input_columns` goes out of scope. They may have been allocated on a different stream, so
  // their deallocation is not necessarily ordered after the launch; retarget it onto `stream`.
  // This could happen, for example, if the project's pipeline starts with a ResultEmitter source.
  if (!computed_columns_.empty() && num_rows > 0) {
    for (std::unique_ptr<Column> const& dropped_column : input_columns) {
      if (dropped_column != nullptr) { dropped_column->set_stream(stream); }
    }
  }

  output = std::make_unique<Table>(num_rows, std::move(output_columns));
  return OperatorState::finished;
}

}  // namespace dbcompiler
