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
#include "../join_common/mask_compaction.hpp"
#include "../join_common/merged_mask_emit.hpp"
#include "../join_common/routing_shim.hpp"
#include "../preload_columns.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/anti_join.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// Probe sources for build-right anti: the logical left hasher routed into `row_hash_probe`, plus
// the shared predicate.
std::vector<NvrtcSource> build_right_probe_sources(NvrtcSource left_hasher, NvrtcSource predicate)
{
  std::vector<NvrtcSource> sources;
  sources.reserve(3);
  sources.push_back(std::move(left_hasher));
  sources.push_back(std::move(predicate));
  sources.push_back(join_common::make_hash_routing_shim("row_hash_probe", "row_hash_left"));
  return sources;
}

}  // namespace

AntiJoinBuildRightProbeCodeContainer::AntiJoinBuildRightProbeCodeContainer(NvrtcSource left_hasher,
                                                                           NvrtcSource predicate)
  : preload_columns_{
      common_preload_columns("AntiJoinBuildRightProbeCodeContainer", {left_hasher, predicate})}
{
  add_link_unit(build_right_probe_sources(std::move(left_hasher), std::move(predicate)),
                {},
                {KernelObject{ANTI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH,
                              ANTI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH,
                              "anti_join_build_right_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

AntiJoinBuildRightProbeCodeContainer::AntiJoinBuildRightProbeCodeContainer(NvvmSource probe_hasher,
                                                                           NvvmSource predicate)
  : preload_columns_{
      common_preload_columns("AntiJoinBuildRightProbeCodeContainer", {probe_hasher, predicate})}
{
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(probe_hasher));
  nvvm_sources.push_back(std::move(predicate));
  add_link_unit({},
                std::move(nvvm_sources),
                {KernelObject{ANTI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH,
                              ANTI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH,
                              "anti_join_build_right_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void AntiJoinBuildRightProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  probe_kernel_           = module.get_kernel("anti_join_build_right_probe_kernel");
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(probe_kernel_));
}

CUfunction AntiJoinBuildRightProbeCodeContainer::probe_kernel() const
{ return probe_kernel_.get(); }

SizeType AntiJoinBuildRightProbeCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& AntiJoinBuildRightProbeCodeContainer::preload_columns() const
{ return preload_columns_; }

AntiJoinBuildRightProbeOperator::AntiJoinBuildRightProbeOperator(
  AntiJoinBuildRightProbeCodeContainer const* code,
  JoinBuildMultiChunkOperator const* build,
  SizeType tile_rows)
  : code_{code}, build_{build}, tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "AntiJoinBuildRightProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr, "AntiJoinBuildRightProbeOperator: build must not be null");
  DBCOMPILER_EXPECTS(
    is_valid_preload_tile_rows(tile_rows_) && tile_rows_ >= join_internal::block_size,
    "AntiJoinBuildRightProbeOperator: tile_rows must be a positive multiple of "
    "128 and >= block_size");
}

OperatorState AntiJoinBuildRightProbeOperator::execute(std::unique_ptr<Table> input,
                                                       std::unique_ptr<Table>& output,
                                                       cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "AntiJoinBuildRightProbeOperator::execute: input must not be null");

  SizeType const num_rows      = input->num_rows();
  ColumnLayoutResult layout    = input->column_layout(code_->preload_columns(), tile_rows_, stream);
  ColumnLayout& probe_cols     = layout.cols;
  std::size_t const smem_bytes = layout.tile_buffer_bytes;
  DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
                     "AntiJoinBuildRightProbeOperator: staged TMA tile exceeds the kernel's "
                     "dynamic shared-memory limit; reduce tile_rows or the preloaded column set");

  // Worst case every probe row is a non-match and is emitted, so size the output to num_rows.
  rmm::device_uvector<SizeType> output_indices(num_rows, stream, mr);
  rmm::device_scalar<SizeType> output_count = zeroed_device_scalar<SizeType>(stream, mr);

  if (num_rows > 0) {
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, tile_rows_), join_internal::max_grid_size);

    SizeType num_rows_arg                   = num_rows;
    SizeType tile_rows_arg                  = tile_rows_;
    hash_map::Slot const* slots_ptr         = build_->slots();
    SizeType capacity_arg                   = build_->capacity();
    ColumnLayout const* build_chunk_layouts = build_->chunk_column_layouts();
    SizeType* out_indices_ptr               = output_indices.data();
    SizeType* out_count_ptr                 = output_count.data();
    uint32_t const* bloom_ptr               = build_->bloom_filter();
    SizeType bloom_num_words_arg            = build_->bloom_num_words();
    SizeType preload_enabled_arg            = code_->preload_columns().empty() ? 0 : 1;
    void* args[]                            = {&probe_cols,
                                               &num_rows_arg,
                                               &tile_rows_arg,
                                               &slots_ptr,
                                               &capacity_arg,
                                               &build_chunk_layouts,
                                               &out_indices_ptr,
                                               &out_count_ptr,
                                               &bloom_ptr,
                                               &bloom_num_words_arg,
                                               &preload_enabled_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->probe_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     join_internal::block_size,
                                     1,
                                     1,
                                     static_cast<unsigned int>(smem_bytes),
                                     stream.get(),
                                     args,
                                     nullptr));
  }

  // Read back the non-match count (synchronizes), shrink the index buffer, and late-materialize the
  // unmatched probe rows as a position list over the input chunk's columns.
  SizeType const emitted = output_count.value(stream);
  output_indices.resize(emitted, stream);
  output = compose_table_pos_list(
    std::move(input), PositionList::from_device_uvector(std::move(output_indices)), stream, mr);
  return OperatorState::finished;
}

AntiJoinBuildLeftEmitOperator::AntiJoinBuildLeftEmitOperator(
  JoinBuildMultiChunkOperator const* build, MatchMaskSource const* probe)
  : build_{build}, probe_{probe}
{
  DBCOMPILER_EXPECTS(build_ != nullptr, "AntiJoinBuildLeftEmitOperator: build must not be null");
  DBCOMPILER_EXPECTS(probe_ != nullptr, "AntiJoinBuildLeftEmitOperator: probe must not be null");
}

AntiJoinBuildLeftEmitOperator::~AntiJoinBuildLeftEmitOperator() = default;
AntiJoinBuildLeftEmitOperator::AntiJoinBuildLeftEmitOperator(
  JoinBuildMultiChunkOperator const* build,
  std::unique_ptr<ExchangeInput> masks,
  SizeType num_instances,
  cuda::stream_ref stream)
  : build_{build},
    probe_{nullptr},
    merged_masks_{std::make_unique<join_common::MergedMaskEmitOperator>(
      build, std::move(masks), num_instances, stream, join_common::MaskPolarity::no_match)}
{
}

OperatorState AntiJoinBuildLeftEmitOperator::execute(std::unique_ptr<Table> input,
                                                     std::unique_ptr<Table>& output,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(
    input == nullptr,
    "AntiJoinBuildLeftEmitOperator::execute: input must be null (source operator)");

  if (merged_masks_) { return merged_masks_->execute(nullptr, output, stream, mr); }
  SizeType const num_chunks = build_->num_chunks();
  SizeType const chunk_idx  = next_chunk_.fetch_add(1, std::memory_order_relaxed);
  if (chunk_idx >= num_chunks) {
    output = nullptr;
    return OperatorState::finished;
  }

  Table const* build_chunk  = build_->build_chunk(chunk_idx);
  SizeType const chunk_rows = build_chunk->num_rows();

  uint8_t const* mask = probe_->chunk_mask(chunk_idx);
  std::unique_ptr<rmm::device_uvector<uint8_t>> empty_probe_mask;
  if (mask == nullptr) {
    // If the probe never ran (zero right chunks), the mask was never allocated and chunk_mask() is
    // null. Treat it as an all-zero mask and still construct a position list so this path has the
    // same late-materialized output representation as every other build-left anti result.
    empty_probe_mask = std::make_unique<rmm::device_uvector<uint8_t>>(chunk_rows, stream, mr);
    if (chunk_rows > 0) {
      DBCOMPILER_CUDA_TRY(cudaMemsetAsync(empty_probe_mask->data(), 0, chunk_rows, stream.get()));
    }
    mask = empty_probe_mask->data();
  }

  // Compact this chunk's mask slice into the local indices of the unmatched rows (mask == 0), then
  // late-materialize them as a position list over a non-owning view of the build chunk.
  rmm::device_uvector<SizeType> local_indices(chunk_rows, stream, mr);
  rmm::device_scalar<SizeType> emit_count = zeroed_device_scalar<SizeType>(stream, mr);

  join_common::launch_compact_mask(mask,
                                   chunk_rows,
                                   local_indices.data(),
                                   emit_count.data(),
                                   join_common::MaskPolarity::no_match,
                                   stream);

  SizeType const emitted = emit_count.value(stream);
  local_indices.resize(emitted, stream);

  auto build_view = build_chunk->view(build_->build_output_column_indices());
  output          = compose_table_pos_list(
    std::move(build_view), PositionList::from_device_uvector(std::move(local_indices)), stream, mr);

  return chunk_idx + 1 < num_chunks ? OperatorState::has_more_output : OperatorState::finished;
}

}  // namespace dbcompiler
