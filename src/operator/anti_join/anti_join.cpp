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
#include "../join_common/routing_shim.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/anti_join.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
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
  sources.push_back(join_common::make_hash_routing_shim_legacy("row_hash_probe", "row_hash_left"));
  return sources;
}

}  // namespace

AntiJoinBuildRightProbeCodeContainer::AntiJoinBuildRightProbeCodeContainer(NvrtcSource left_hasher,
                                                                           NvrtcSource predicate)
{
  add_link_unit(build_right_probe_sources(std::move(left_hasher), std::move(predicate)),
                {},
                {KernelObject{ANTI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH,
                              ANTI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH,
                              "anti_join_build_right_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void AntiJoinBuildRightProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{ probe_kernel_ = module.get_function("anti_join_build_right_probe_kernel"); }

CUfunction AntiJoinBuildRightProbeCodeContainer::probe_kernel() const { return probe_kernel_; }

AntiJoinBuildRightProbeOperator::AntiJoinBuildRightProbeOperator(
  AntiJoinBuildRightProbeCodeContainer const* code, JoinBuildMultiChunkOperator const* build)
  : code_{code}, build_{build}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "AntiJoinBuildRightProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr, "AntiJoinBuildRightProbeOperator: build must not be null");
}

OperatorState AntiJoinBuildRightProbeOperator::execute(std::unique_ptr<Table> input,
                                                       std::unique_ptr<Table>& output,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "AntiJoinBuildRightProbeOperator::execute: input must not be null");

  SizeType const num_rows      = input->num_rows();
  auto const probe_column_ptrs = input->column_device_ptrs(stream, mr);

  // Worst case every probe row is a non-match and is emitted, so size the output to num_rows.
  rmm::device_uvector<SizeType> output_indices(num_rows, stream, mr);
  rmm::device_scalar<SizeType> output_count(0, stream, mr);

  if (num_rows > 0) {
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, join_internal::block_size), join_internal::max_grid_size);

    void const* const* probe_ptr               = probe_column_ptrs->data();
    SizeType num_rows_arg                      = num_rows;
    hash_map::Slot const* slots_ptr            = build_->slots();
    SizeType capacity_arg                      = build_->capacity();
    void const* const* const* build_chunks_ptr = build_->chunk_columns_array();
    SizeType* out_indices_ptr                  = output_indices.data();
    SizeType* out_count_ptr                    = output_count.data();
    uint32_t const* bloom_ptr                  = build_->bloom_filter();
    SizeType bloom_num_words_arg               = build_->bloom_num_words();
    void* args[]                               = {&probe_ptr,
                                                  &num_rows_arg,
                                                  &slots_ptr,
                                                  &capacity_arg,
                                                  &build_chunks_ptr,
                                                  &out_indices_ptr,
                                                  &out_count_ptr,
                                                  &bloom_ptr,
                                                  &bloom_num_words_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->probe_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     join_internal::block_size,
                                     1,
                                     1,
                                     0,
                                     stream.value(),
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

OperatorState AntiJoinBuildLeftEmitOperator::execute(std::unique_ptr<Table> input,
                                                     std::unique_ptr<Table>& output,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(
    input == nullptr,
    "AntiJoinBuildLeftEmitOperator::execute: input must be null (source operator)");

  SizeType const num_chunks = build_->num_chunks();
  SizeType const chunk_idx  = next_chunk_.fetch_add(1, std::memory_order_relaxed);
  if (chunk_idx >= num_chunks) {
    output = nullptr;
    return OperatorState::finished;
  }

  Table const* build_chunk  = build_->build_chunk(chunk_idx);
  SizeType const chunk_rows = build_chunk->num_rows();

  uint8_t const* mask = probe_->chunk_mask(chunk_idx);
  if (mask == nullptr) {
    // If the probe never ran (zero right chunks), the mask was never allocated and chunk_mask() is
    // null. For anti join that means no left row matched, so every row is emitted.
    output = build_chunk->view(build_->build_output_column_indices());
    return chunk_idx + 1 < num_chunks ? OperatorState::has_more_output : OperatorState::finished;
  }

  // Compact this chunk's mask slice into the local indices of the unmatched rows (mask == 0), then
  // late-materialize them as a position list over a non-owning view of the build chunk.
  rmm::device_uvector<SizeType> local_indices(chunk_rows, stream, mr);
  rmm::device_scalar<SizeType> emit_count(0, stream, mr);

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
