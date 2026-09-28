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

#include "../join_common/join_config.hpp"
#include "../preload_columns.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/preaggregated_group_join.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

PreaggregatedGroupJoinProbeCodeContainer::PreaggregatedGroupJoinProbeCodeContainer(
  NvvmSource hasher_source, NvvmSource row_pack_source)
  : preload_columns_{common_preload_columns("PreaggregatedGroupJoinProbeCodeContainer",
                                            {hasher_source, row_pack_source})}
{
  add_link_unit({},
                {std::move(hasher_source), std::move(row_pack_source)},
                {KernelObject{PREAGGREGATED_GROUP_JOIN_PROBE_LTOIR_PATH,
                              PREAGGREGATED_GROUP_JOIN_PROBE_RELOC_PATH,
                              "preaggregated_group_join_probe_kernel"}},
                [this](LTOIRModule const& module) {
                  probe_kernel_ = module.get_kernel("preaggregated_group_join_probe_kernel");
                  max_dynamic_smem_bytes_ =
                    static_cast<SizeType>(set_max_dynamic_shared_memory(probe_kernel_));
                });
}

CUfunction PreaggregatedGroupJoinProbeCodeContainer::probe_kernel() const
{ return probe_kernel_.get(); }

std::vector<SizeType> const& PreaggregatedGroupJoinProbeCodeContainer::preload_columns() const
{ return preload_columns_; }

SizeType PreaggregatedGroupJoinProbeCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

PreaggregatedGroupJoinProbeOperator::PreaggregatedGroupJoinProbeOperator(
  PreaggregatedGroupJoinProbeCodeContainer const* code,
  GlobalGroupbyRetainedOperator const* preaggregation,
  std::vector<SizeType> key_column_indices,
  std::vector<DataType> key_column_types,
  SizeType tile_rows)
  : code_{code},
    preaggregation_{preaggregation},
    key_column_indices_{std::move(key_column_indices)},
    key_column_types_{std::move(key_column_types)},
    tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr,
                     "PreaggregatedGroupJoinProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(preaggregation_ != nullptr,
                     "PreaggregatedGroupJoinProbeOperator: preaggregation must not be null");
  DBCOMPILER_EXPECTS(!key_column_types_.empty(),
                     "PreaggregatedGroupJoinProbeOperator requires at least one key");
  DBCOMPILER_EXPECTS(key_column_indices_.size() == key_column_types_.size(),
                     "PreaggregatedGroupJoinProbeOperator key index and type counts must match");
  for (SizeType key_idx = 0; key_idx < static_cast<SizeType>(key_column_indices_.size());
       ++key_idx) {
    DBCOMPILER_EXPECTS(
      std::find(key_column_indices_.begin(),
                key_column_indices_.begin() + key_idx,
                key_column_indices_[key_idx]) == key_column_indices_.begin() + key_idx,
      "PreaggregatedGroupJoinProbeOperator key columns must be unique");
  }
  DBCOMPILER_EXPECTS(preaggregation_->aggregate_state_size() == sizeof(int64_t),
                     "PreaggregatedGroupJoinProbeOperator supports one COUNT aggregate only");
  DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(tile_rows_),
                     "PreaggregatedGroupJoinProbeOperator: tile_rows must be a positive multiple "
                     "of 128");
}

OperatorState PreaggregatedGroupJoinProbeOperator::execute(std::unique_ptr<Table> input,
                                                           std::unique_ptr<Table>& output,
                                                           rmm::cuda_stream_view stream,
                                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "PreaggregatedGroupJoinProbeOperator requires non-null input");
  for (SizeType key_idx = 0; key_idx < static_cast<SizeType>(key_column_indices_.size());
       ++key_idx) {
    SizeType const column_idx = key_column_indices_[key_idx];
    DBCOMPILER_EXPECTS(column_idx < input->num_columns(),
                       "PreaggregatedGroupJoinProbeOperator key index is out of range");
    DBCOMPILER_EXPECTS(input->column(column_idx)->type() == key_column_types_[key_idx],
                       "PreaggregatedGroupJoinProbeOperator key type does not match the compiled "
                       "schema");
  }

  SizeType const num_rows = input->num_rows();
  std::unique_ptr<Column> count_column =
    Column::create_fixed_width_column(DataType{DataType::INT64}, num_rows, stream, mr);
  int64_t* output_counts = static_cast<int64_t*>(count_column->mutable_data());

  preaggregation_->wait_for_packed_table(stream);
  void const* const slot_storage = preaggregation_->packed_slot_storage();
  SizeType const capacity        = preaggregation_->packed_slot_capacity();
  if (num_rows > 0 && capacity == 0) {
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(
      output_counts, 0, static_cast<std::size_t>(num_rows) * sizeof(int64_t), stream.value()));
  } else if (num_rows > 0) {
    std::vector<SizeType> const& preload_columns = code_->preload_columns();
    SizeType const kernel_tile_rows =
      preload_columns.empty() ? join_internal::block_size : tile_rows_;
    ColumnLayoutResult layout = input->column_layout(preload_columns, kernel_tile_rows, stream);
    DBCOMPILER_EXPECTS(layout.tile_buffer_bytes <= code_->max_dynamic_smem_bytes(),
                       "PreaggregatedGroupJoinProbeOperator staged tile exceeds the kernel's "
                       "dynamic shared-memory limit; reduce tile_rows or the preloaded column set");

    SizeType const grid_size =
      std::min(divide_round_up(num_rows, kernel_tile_rows), join_internal::max_grid_size);
    ColumnLayout probe_cols      = layout.cols;
    SizeType num_rows_arg        = num_rows;
    SizeType tile_rows_arg       = kernel_tile_rows;
    void const* slot_storage_arg = slot_storage;
    SizeType capacity_arg        = capacity;
    SizeType state_size_arg      = preaggregation_->aggregate_state_size();
    int64_t* output_counts_arg   = output_counts;
    SizeType preload_enabled_arg = preload_columns.empty() ? 0 : 1;
    void* args[]                 = {&probe_cols,
                                    &num_rows_arg,
                                    &tile_rows_arg,
                                    &slot_storage_arg,
                                    &capacity_arg,
                                    &state_size_arg,
                                    &output_counts_arg,
                                    &preload_enabled_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->probe_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     join_internal::block_size,
                                     1,
                                     1,
                                     static_cast<unsigned int>(layout.tile_buffer_bytes),
                                     stream.value(),
                                     args,
                                     nullptr));
  }

  std::vector<std::unique_ptr<Column>> input_columns = input->release();
  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(key_column_indices_.size() + 1);
  for (SizeType const column_idx : key_column_indices_) {
    output_columns.push_back(std::move(input_columns[column_idx]));
  }
  for (std::unique_ptr<Column> const& dropped_column : input_columns) {
    if (dropped_column != nullptr) { dropped_column->set_stream(stream); }
  }
  output_columns.push_back(std::move(count_column));
  output = std::make_unique<Table>(num_rows, std::move(output_columns));
  return OperatorState::finished;
}

}  // namespace dbcompiler
