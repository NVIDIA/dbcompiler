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
#include "../join_common/routing_shim.hpp"
#include "../preload_columns.hpp"
#include "helper.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// Probe sources for the generic inner join: the logical left hasher routed into `row_hash_probe`,
std::vector<NvrtcSource> generic_inner_probe_sources(NvrtcSource left_hasher, NvrtcSource predicate)
{
  std::vector<NvrtcSource> sources;
  sources.reserve(3);
  sources.push_back(std::move(left_hasher));
  sources.push_back(std::move(predicate));
  sources.push_back(join_common::make_hash_routing_shim("row_hash_probe", "row_hash_left"));
  return sources;
}

}  // namespace

GenericInnerJoinProbeCodeContainer::GenericInnerJoinProbeCodeContainer(NvrtcSource left_hasher,
                                                                       NvrtcSource predicate)
  : preload_columns_{
      common_preload_columns("GenericInnerJoinProbeCodeContainer", {left_hasher, predicate})}
{
  add_link_unit(generic_inner_probe_sources(std::move(left_hasher), std::move(predicate)),
                {},
                {KernelObject{GENERIC_INNER_JOIN_PROBE_LTOIR_PATH,
                              GENERIC_INNER_JOIN_PROBE_RELOC_PATH,
                              "generic_inner_join_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

GenericInnerJoinProbeCodeContainer::GenericInnerJoinProbeCodeContainer(NvvmSource left_hasher,
                                                                       NvvmSource predicate)
  : preload_columns_{
      common_preload_columns("GenericInnerJoinProbeCodeContainer", {left_hasher, predicate})}
{
  std::vector<NvrtcSource> nvrtc_sources;
  nvrtc_sources.push_back(join_common::make_hash_routing_shim("row_hash_probe", "row_hash_left"));
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(left_hasher));
  nvvm_sources.push_back(std::move(predicate));
  add_link_unit(std::move(nvrtc_sources),
                std::move(nvvm_sources),
                {KernelObject{GENERIC_INNER_JOIN_PROBE_LTOIR_PATH,
                              GENERIC_INNER_JOIN_PROBE_RELOC_PATH,
                              "generic_inner_join_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void GenericInnerJoinProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  count_kernel_            = module.get_function("generic_inner_join_count_kernel");
  emit_kernel_             = module.get_function("generic_inner_join_emit_kernel");
  SizeType const count_max = static_cast<SizeType>(set_max_dynamic_shared_memory(count_kernel_));
  SizeType const emit_max  = static_cast<SizeType>(set_max_dynamic_shared_memory(emit_kernel_));
  max_dynamic_smem_bytes_  = std::min(count_max, emit_max);
}

CUfunction GenericInnerJoinProbeCodeContainer::count_kernel() const { return count_kernel_; }

CUfunction GenericInnerJoinProbeCodeContainer::emit_kernel() const { return emit_kernel_; }

SizeType GenericInnerJoinProbeCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& GenericInnerJoinProbeCodeContainer::preload_columns() const
{ return preload_columns_; }

GenericInnerJoinProbeOperator::GenericInnerJoinProbeOperator(
  GenericInnerJoinProbeCodeContainer const* code,
  JoinBuildConcatenateOperator const* build,
  SizeType tile_rows)
  : code_{code}, build_{build}, tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "GenericInnerJoinProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr, "GenericInnerJoinProbeOperator: build must not be null");
  DBCOMPILER_EXPECTS(
    is_valid_preload_tile_rows(tile_rows_) && tile_rows_ >= join_internal::block_size,
    "GenericInnerJoinProbeOperator: tile_rows must be a positive multiple of 128 "
    "and >= block_size");
}

OperatorState GenericInnerJoinProbeOperator::execute(std::unique_ptr<Table> input,
                                                     std::unique_ptr<Table>& output,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "GenericInnerJoinProbeOperator::execute: input must not be null");

  SizeType const num_rows      = input->num_rows();
  ColumnLayoutResult layout    = input->column_layout(code_->preload_columns(), tile_rows_, stream);
  ColumnLayout& probe_cols     = layout.cols;
  std::size_t const smem_bytes = layout.tile_buffer_bytes;
  DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
                     "GenericInnerJoinProbeOperator: staged TMA tile exceeds the kernels' dynamic "
                     "shared-memory limit; reduce tile_rows or the preloaded column set");

  // The output count is unbounded, so the index arrays are sized exactly after the counting pass
  // rather than presized to the probe row count.
  rmm::device_uvector<SizeType> probe_indices(0, stream, mr);
  rmm::device_uvector<SizeType> build_indices(0, stream, mr);
  SizeType total_matches = 0;

  if (num_rows > 0) {
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, tile_rows_), join_internal::max_grid_size);

    // The offsets array carries one trailing entry beyond the per-block offsets so the scan can
    // deposit the grand total there.
    rmm::device_uvector<SizeType> block_match_counts(grid_size, stream, mr);
    rmm::device_uvector<SizeType> block_output_offsets(grid_size + 1, stream, mr);

    SizeType num_rows_arg           = num_rows;
    SizeType tile_rows_arg          = tile_rows_;
    hash_map::Slot const* slots_ptr = build_->slots();
    SizeType capacity_arg           = build_->capacity();
    ColumnLayout build_cols         = build_->build_column_layout();
    SizeType* block_counts_ptr      = block_match_counts.data();
    uint32_t const* bloom_ptr       = build_->bloom_filter();
    SizeType bloom_num_words_arg    = build_->bloom_num_words();
    SizeType preload_enabled_arg    = code_->preload_columns().empty() ? 0 : 1;

    // Pass 1: count matches per block.
    void* count_args[] = {&probe_cols,
                          &num_rows_arg,
                          &tile_rows_arg,
                          &slots_ptr,
                          &capacity_arg,
                          &build_cols,
                          &block_counts_ptr,
                          &bloom_ptr,
                          &bloom_num_words_arg,
                          &preload_enabled_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->count_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     join_internal::block_size,
                                     1,
                                     1,
                                     static_cast<unsigned int>(smem_bytes),
                                     stream.value(),
                                     count_args,
                                     nullptr));

    // Turn the per-block counts into exclusive per-block output offsets, with the grand total in
    // the trailing entry.
    inner_join::launch_block_offsets_scan(
      block_counts_ptr, grid_size, block_output_offsets.data(), stream, mr);

    // Read the total back from the trailing offsets entry and size the two output index arrays to
    // exactly the match count.
    total_matches = block_output_offsets.back_element(stream);
    probe_indices.resize(total_matches, stream);
    build_indices.resize(total_matches, stream);

    if (total_matches > 0) {
      // Pass 2: re-walk the same rows with the same grid and emit each pair into its block's
      // region.
      SizeType* block_offsets_ptr = block_output_offsets.data();
      SizeType* probe_indices_ptr = probe_indices.data();
      SizeType* build_indices_ptr = build_indices.data();
      void* emit_args[]           = {&probe_cols,
                                     &num_rows_arg,
                                     &tile_rows_arg,
                                     &slots_ptr,
                                     &capacity_arg,
                                     &build_cols,
                                     &block_offsets_ptr,
                                     &probe_indices_ptr,
                                     &build_indices_ptr,
                                     &bloom_ptr,
                                     &bloom_num_words_arg,
                                     &preload_enabled_arg};
      DBCOMPILER_CU_TRY(cuLaunchKernel(code_->emit_kernel(),
                                       grid_size,
                                       1,
                                       1,
                                       join_internal::block_size,
                                       1,
                                       1,
                                       static_cast<unsigned int>(smem_bytes),
                                       stream.value(),
                                       emit_args,
                                       nullptr));
    }
  }

  // Assemble output in logical left-then-right order: the probe (left) columns over the input chunk
  // through out_probe_indices, followed by the build (right) output columns over a non-owning view
  // of the concatenated build through out_build_indices.
  auto left_table = compose_table_pos_list(
    std::move(input), PositionList::from_device_uvector(std::move(probe_indices)), stream, mr);

  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(left_table->num_columns() + build_->build_output_column_indices().size());
  for (auto& column : left_table->release()) {
    output_columns.push_back(std::move(column));
  }

  // Append the build (right) output columns named by `build_output_column_indices`.
  std::vector<SizeType> const& build_output_indices = build_->build_output_column_indices();
  if (!build_output_indices.empty()) {
    Table const* concatenated_build = build_->concatenated_build();
    if (concatenated_build->num_columns() == 0) {
      // The build stream was empty: no chunk ever arrived, so the concatenated build carries no
      // schema and projecting the absent build columns via view() would throw, so emit the
      // build-side output columns empty, typed from the build operator's declared output types.
      for (DataType const type : build_->build_output_column_types()) {
        output_columns.push_back(std::make_unique<Column>(type, /*num_rows=*/0, Buffer{}));
      }
    } else {
      auto build_view = concatenated_build->view(build_output_indices);
      auto right_table =
        compose_table_pos_list(std::move(build_view),
                               PositionList::from_device_uvector(std::move(build_indices)),
                               stream,
                               mr);
      for (auto& column : right_table->release()) {
        output_columns.push_back(std::move(column));
      }
    }
  }

  output = std::make_unique<Table>(total_matches, std::move(output_columns));
  return OperatorState::finished;
}

}  // namespace dbcompiler
