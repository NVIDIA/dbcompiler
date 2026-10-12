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
#include "../preload_columns.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/semi_join.hpp>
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
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// Probe sources for build-right semi: the logical left hasher routed into `row_hash_probe`, plus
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

SemiJoinBuildRightProbeCodeContainer::SemiJoinBuildRightProbeCodeContainer(NvrtcSource left_hasher,
                                                                           NvrtcSource predicate)
  : preload_columns_{
      common_preload_columns("SemiJoinBuildRightProbeCodeContainer", {left_hasher, predicate})}
{
  add_link_unit(build_right_probe_sources(std::move(left_hasher), std::move(predicate)),
                {},
                {KernelObject{SEMI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH,
                              SEMI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH,
                              "semi_join_build_right_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

SemiJoinBuildRightProbeCodeContainer::SemiJoinBuildRightProbeCodeContainer(NvvmSource probe_hasher,
                                                                           NvvmSource predicate)
  : preload_columns_{
      common_preload_columns("SemiJoinBuildRightProbeCodeContainer", {probe_hasher, predicate})}
{
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(probe_hasher));
  nvvm_sources.push_back(std::move(predicate));
  add_link_unit({},
                std::move(nvvm_sources),
                {KernelObject{SEMI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH,
                              SEMI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH,
                              "semi_join_build_right_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void SemiJoinBuildRightProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  probe_kernel_           = module.get_kernel("semi_join_build_right_probe_kernel");
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(probe_kernel_));
}

CUfunction SemiJoinBuildRightProbeCodeContainer::probe_kernel() const
{ return probe_kernel_.get(); }

SizeType SemiJoinBuildRightProbeCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& SemiJoinBuildRightProbeCodeContainer::preload_columns() const
{ return preload_columns_; }

SemiJoinBuildRightProbeOperator::SemiJoinBuildRightProbeOperator(
  SemiJoinBuildRightProbeCodeContainer const* code,
  JoinBuildMultiChunkOperator const* build,
  SizeType tile_rows)
  : code_{code}, build_{build}, tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "SemiJoinBuildRightProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr, "SemiJoinBuildRightProbeOperator: build must not be null");
  DBCOMPILER_EXPECTS(
    is_valid_preload_tile_rows(tile_rows_) && tile_rows_ >= join_internal::block_size,
    "SemiJoinBuildRightProbeOperator: tile_rows must be a positive multiple of "
    "128 and >= block_size");
}

OperatorState SemiJoinBuildRightProbeOperator::execute(std::unique_ptr<Table> input,
                                                       std::unique_ptr<Table>& output,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "SemiJoinBuildRightProbeOperator::execute: input must not be null");

  SizeType const num_rows      = input->num_rows();
  ColumnLayoutResult layout    = input->column_layout(code_->preload_columns(), tile_rows_, stream);
  ColumnLayout& probe_cols     = layout.cols;
  std::size_t const smem_bytes = layout.tile_buffer_bytes;
  DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
                     "SemiJoinBuildRightProbeOperator: staged TMA tile exceeds the kernel's "
                     "dynamic shared-memory limit; reduce tile_rows or the preloaded column set");

  // Worst case every probe row matches, so size the output to num_rows.
  rmm::device_uvector<SizeType> output_indices(num_rows, stream, mr);
  rmm::device_scalar<SizeType> output_count(0, stream, mr);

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
                                     stream.value(),
                                     args,
                                     nullptr));
  }

  // Read back the match count (synchronizes), shrink the index buffer, and late-materialize the
  // matched probe rows as a position list over the input chunk's columns.
  SizeType const matched = output_count.value(stream);
  output_indices.resize(matched, stream);
  output = compose_table_pos_list(
    std::move(input), PositionList::from_device_uvector(std::move(output_indices)), stream, mr);
  return OperatorState::finished;
}

namespace {

// Probe sources for build-left semi: the logical right hasher routed into `row_hash_probe`, plus
// the shared predicate.
std::vector<NvrtcSource> build_left_probe_sources(NvrtcSource right_hasher, NvrtcSource predicate)
{
  std::vector<NvrtcSource> sources;
  sources.reserve(3);
  sources.push_back(std::move(right_hasher));
  sources.push_back(std::move(predicate));
  sources.push_back(join_common::make_hash_routing_shim("row_hash_probe", "row_hash_right"));
  return sources;
}

}  // namespace

SemiJoinBuildLeftProbeCodeContainer::SemiJoinBuildLeftProbeCodeContainer(NvrtcSource right_hasher,
                                                                         NvrtcSource predicate)
  : preload_columns_{
      common_preload_columns("SemiJoinBuildLeftProbeCodeContainer", {right_hasher, predicate})}
{
  add_link_unit(build_left_probe_sources(std::move(right_hasher), std::move(predicate)),
                {},
                {KernelObject{SEMI_JOIN_BUILD_LEFT_PROBE_LTOIR_PATH,
                              SEMI_JOIN_BUILD_LEFT_PROBE_RELOC_PATH,
                              "semi_join_build_left_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

SemiJoinBuildLeftProbeCodeContainer::SemiJoinBuildLeftProbeCodeContainer(NvvmSource probe_hasher,
                                                                         NvvmSource predicate)
  : preload_columns_{
      common_preload_columns("SemiJoinBuildLeftProbeCodeContainer", {probe_hasher, predicate})}
{
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(probe_hasher));
  nvvm_sources.push_back(std::move(predicate));
  add_link_unit({},
                std::move(nvvm_sources),
                {KernelObject{SEMI_JOIN_BUILD_LEFT_PROBE_LTOIR_PATH,
                              SEMI_JOIN_BUILD_LEFT_PROBE_RELOC_PATH,
                              "semi_join_build_left_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void SemiJoinBuildLeftProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  probe_kernel_           = module.get_kernel("semi_join_build_left_probe_kernel");
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(probe_kernel_));
}

CUfunction SemiJoinBuildLeftProbeCodeContainer::probe_kernel() const { return probe_kernel_.get(); }

SizeType SemiJoinBuildLeftProbeCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& SemiJoinBuildLeftProbeCodeContainer::preload_columns() const
{ return preload_columns_; }

SemiJoinBuildLeftProbeOperator::SemiJoinBuildLeftProbeOperator(
  SemiJoinBuildLeftProbeCodeContainer const* code,
  JoinBuildMultiChunkOperator const* build,
  SizeType tile_rows)
  : code_{code}, build_{build}, tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "SemiJoinBuildLeftProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr, "SemiJoinBuildLeftProbeOperator: build must not be null");
  DBCOMPILER_EXPECTS(
    is_valid_preload_tile_rows(tile_rows_) && tile_rows_ >= join_internal::block_size,
    "SemiJoinBuildLeftProbeOperator: tile_rows must be a positive multiple of "
    "128 and >= block_size");
}

void SemiJoinBuildLeftProbeOperator::initialize_byte_mask(rmm::cuda_stream_view stream,
                                                          rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> lock(init_mutex_);
  if (initialized_) { return; }

  // One zeroed byte per build row, addressed per build chunk via a device pointer array parallel to
  // the build operator's chunk_columns_array (so the kernel marks chunk_mask_ptrs[chunk][row]).
  SizeType const total_build_rows = build_->total_build_rows();
  byte_mask_ = std::make_unique<rmm::device_uvector<uint8_t>>(total_build_rows, stream, mr);
  if (total_build_rows > 0) {
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(byte_mask_->data(), 0, total_build_rows, stream.value()));
  }

  SizeType const num_chunks = build_->num_chunks();
  chunk_offsets_.resize(num_chunks);
  std::vector<uint8_t*> host_mask_ptrs(num_chunks);
  SizeType offset = 0;
  for (SizeType chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    chunk_offsets_[chunk_idx] = offset;
    host_mask_ptrs[chunk_idx] = byte_mask_->data() + offset;
    offset += build_->build_chunk(chunk_idx)->num_rows();
  }
  chunk_mask_ptrs_ = copy_to_device(host_mask_ptrs, stream, mr);
  // Publish only after the zeroed mask and pointer array are visible to all streams; without the
  // sync, a concurrent execute() on another stream could mark matches the memset then wipes.
  stream.synchronize();
  initialized_ = true;
}

OperatorState SemiJoinBuildLeftProbeOperator::execute(std::unique_ptr<Table> input,
                                                      std::unique_ptr<Table>& output,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "SemiJoinBuildLeftProbeOperator::execute: input must not be null");
  initialize_byte_mask(stream, mr);

  SizeType const num_rows = input->num_rows();
  if (num_rows > 0) {
    ColumnLayoutResult layout = input->column_layout(code_->preload_columns(), tile_rows_, stream);
    ColumnLayout& probe_cols  = layout.cols;
    std::size_t const smem_bytes = layout.tile_buffer_bytes;
    DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
                       "SemiJoinBuildLeftProbeOperator: staged TMA tile exceeds the kernel's "
                       "dynamic shared-memory limit; reduce tile_rows or the preloaded column set");
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, tile_rows_), join_internal::max_grid_size);

    SizeType num_rows_arg                   = num_rows;
    SizeType tile_rows_arg                  = tile_rows_;
    hash_map::Slot const* slots_ptr         = build_->slots();
    SizeType capacity_arg                   = build_->capacity();
    ColumnLayout const* build_chunk_layouts = build_->chunk_column_layouts();
    uint8_t* const* mask_ptrs               = chunk_mask_ptrs_->data();
    uint32_t const* bloom_ptr               = build_->bloom_filter();
    SizeType bloom_num_words_arg            = build_->bloom_num_words();
    SizeType preload_enabled_arg            = code_->preload_columns().empty() ? 0 : 1;
    void* args[]                            = {&probe_cols,
                                               &num_rows_arg,
                                               &tile_rows_arg,
                                               &slots_ptr,
                                               &capacity_arg,
                                               &build_chunk_layouts,
                                               &mask_ptrs,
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
                                     stream.value(),
                                     args,
                                     nullptr));
  }

  output = nullptr;
  return OperatorState::finished;
}

uint8_t const* SemiJoinBuildLeftProbeOperator::chunk_mask(SizeType chunk_idx) const
{
  if (!byte_mask_) { return nullptr; }
  DBCOMPILER_EXPECTS(chunk_idx < chunk_offsets_.size(),
                     "SemiJoinBuildLeftProbeOperator::chunk_mask index out of range");
  return byte_mask_->data() + chunk_offsets_[chunk_idx];
}

SemiJoinBuildLeftEmitOperator::SemiJoinBuildLeftEmitOperator(
  JoinBuildMultiChunkOperator const* build, MatchMaskSource const* probe)
  : build_{build}, probe_{probe}
{
  DBCOMPILER_EXPECTS(build_ != nullptr, "SemiJoinBuildLeftEmitOperator: build must not be null");
  DBCOMPILER_EXPECTS(probe_ != nullptr, "SemiJoinBuildLeftEmitOperator: probe must not be null");
}

SemiJoinMatchMaskSourceOperator::SemiJoinMatchMaskSourceOperator(
  JoinBuildMultiChunkOperator const* build, MatchMaskSource const* probe)
  : build_{build}, probe_{probe}
{ DBCOMPILER_EXPECTS(build_ != nullptr && probe_ != nullptr, "Missing mask source endpoints"); }

OperatorState SemiJoinMatchMaskSourceOperator::execute(std::unique_ptr<Table> input,
                                                       std::unique_ptr<Table>& output,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input == nullptr, "Match mask source does not accept input");
  SizeType const chunk_idx = next_chunk_.fetch_add(1, std::memory_order_relaxed);
  if (chunk_idx >= build_->num_chunks()) {
    output.reset();
    return OperatorState::finished;
  }
  Table const* chunk = build_->build_chunk(chunk_idx);
  DBCOMPILER_EXPECTS(chunk->exchange_chunk_id.has_value(), "Missing broadcast chunk identity");
  SizeType const rows = chunk->num_rows();
  uint8_t const* mask = probe_->chunk_mask(chunk_idx);
  std::vector<std::unique_ptr<Column>> columns;
  if (mask != nullptr) {
    columns.push_back(
      std::make_unique<Column>(DataType{DataType::BOOL}, rows, Buffer{mask, rows, mr}));
  } else {
    columns.push_back(
      Column::create_fixed_width_column(DataType{DataType::BOOL}, rows, stream, mr));
    if (rows > 0) {
      DBCOMPILER_CUDA_TRY(
        cudaMemsetAsync(columns.front()->mutable_data(), 0, rows, stream.value()));
    }
  }
  output                   = std::make_unique<Table>(rows, std::move(columns));
  output->source_row_range = Table::SourceRowRange{*chunk->exchange_chunk_id, 0};
  return chunk_idx + 1 < build_->num_chunks() ? OperatorState::has_more_output
                                              : OperatorState::finished;
}

SemiJoinBuildLeftEmitOperator::SemiJoinBuildLeftEmitOperator(
  JoinBuildMultiChunkOperator const* build,
  std::unique_ptr<ExchangeInput> masks,
  SizeType num_instances,
  rmm::cuda_stream_view stream)
  : build_{build}, probe_{nullptr}
{
  DBCOMPILER_EXPECTS(build_ != nullptr && masks != nullptr, "Missing mask exchange input");
  std::unordered_map<std::size_t, SizeType> build_chunks;
  for (SizeType chunk_idx = 0; chunk_idx < build_->num_chunks(); ++chunk_idx) {
    auto const& identity = build_->build_chunk(chunk_idx)->exchange_chunk_id;
    DBCOMPILER_EXPECTS(identity.has_value(), "Missing local broadcast chunk identity");
    DBCOMPILER_EXPECTS(build_chunks.emplace(*identity, chunk_idx).second,
                       "Duplicate broadcast chunk identity");
  }
  std::map<std::pair<std::size_t, SizeType>, MaskRange> ranges;
  while (std::unique_ptr<Table> chunk = masks->next(stream)) {
    DBCOMPILER_EXPECTS(chunk->source_row_range.has_value() && chunk->num_columns() == 1,
                       "Invalid mask exchange fragment");
    Table::SourceRowRange const identity = *chunk->source_row_range;
    auto const build_chunk               = build_chunks.find(identity.chunk_id);
    DBCOMPILER_EXPECTS(build_chunk != build_chunks.end(),
                       "Mask fragment refers to an unknown broadcast chunk");
    SizeType const chunk_idx  = build_chunk->second;
    SizeType const rows       = chunk->num_rows();
    SizeType const build_rows = build_->build_chunk(chunk_idx)->num_rows();
    DBCOMPILER_EXPECTS(identity.offset <= build_rows && rows <= build_rows - identity.offset,
                       "Mask fragment exceeds its build chunk");
    Column const& column = *chunk->column(0);
    DBCOMPILER_EXPECTS(column.type() == DataType{DataType::BOOL} && column.data_spec().is_plain() &&
                         column.pos_list() == nullptr,
                       "Mask exchange requires a dense byte column");
    MaskRange& range = ranges
                         .try_emplace(std::pair{identity.chunk_id, identity.offset},
                                      MaskRange{chunk_idx, identity.offset, {}, nullptr})
                         .first->second;
    DBCOMPILER_EXPECTS(range.fragments.empty() || range.fragments.front()->num_rows() == rows,
                       "Replica mask ranges do not align");
    range.fragments.push_back(std::move(chunk));
  }
  for (auto& entry : ranges) {
    MaskRange& range = entry.second;
    DBCOMPILER_EXPECTS(range.fragments.size() == num_instances,
                       "Mask exchange is missing a replica fragment");
    mask_ranges_.push_back(std::move(range));
  }
}

void SemiJoinBuildLeftEmitOperator::prepare_mask_indices(rmm::cuda_stream_view stream,
                                                         rmm::device_async_resource_ref mr)
{
  std::vector<uint8_t const*> pointers;
  for (MaskRange const& range : mask_ranges_) {
    for (auto const& fragment : range.fragments) {
      pointers.push_back(static_cast<uint8_t const*>(fragment->column(0)->data()));
    }
  }
  auto device_pointers = copy_to_device(pointers, stream, mr);
  rmm::device_uvector<SizeType> counts(mask_ranges_.size(), stream, mr);
  DBCOMPILER_CUDA_TRY(
    cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(SizeType), stream.value()));
  std::size_t pointer_offset = 0;
  for (std::size_t range_idx = 0; range_idx < mask_ranges_.size(); ++range_idx) {
    MaskRange& range       = mask_ranges_[range_idx];
    SizeType const rows    = range.fragments.front()->num_rows();
    range.selected_indices = std::make_unique<rmm::device_uvector<SizeType>>(rows, stream, mr);
    join_common::launch_compact_merged_masks(device_pointers->data() + pointer_offset,
                                             range.fragments.size(),
                                             rows,
                                             range.offset,
                                             range.selected_indices->data(),
                                             counts.data() + range_idx,
                                             stream);
    pointer_offset += range.fragments.size();
  }
  std::vector<SizeType> host_counts(mask_ranges_.size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_counts.data(),
                                      counts.data(),
                                      host_counts.size() * sizeof(SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  // All worker streams consume these indices only after call_once completes.
  stream.synchronize();
  for (std::size_t range_idx = 0; range_idx < mask_ranges_.size(); ++range_idx) {
    mask_ranges_[range_idx].selected_indices->resize(host_counts[range_idx], stream);
  }
}

OperatorState SemiJoinBuildLeftEmitOperator::execute(std::unique_ptr<Table> input,
                                                     std::unique_ptr<Table>& output,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(
    input == nullptr,
    "SemiJoinBuildLeftEmitOperator::execute: input must be null (source operator)");

  bool const merging_masks = probe_ == nullptr;
  SizeType const num_chunks =
    merging_masks ? static_cast<SizeType>(mask_ranges_.size()) : build_->num_chunks();
  SizeType const output_idx = next_chunk_.fetch_add(1, std::memory_order_relaxed);
  if (output_idx >= num_chunks) {
    output.reset();
    return OperatorState::finished;
  }
  SizeType const chunk_idx = merging_masks ? mask_ranges_[output_idx].chunk_idx : output_idx;
  Table const* build_chunk = build_->build_chunk(chunk_idx);

  if (merging_masks) {
    std::call_once(prepare_masks_once_, [&] { prepare_mask_indices(stream, mr); });
    MaskRange& range = mask_ranges_[output_idx];
    range.selected_indices->set_stream(stream);
    output =
      compose_table_pos_list(build_chunk->view(build_->build_output_column_indices()),
                             PositionList::from_device_uvector(std::move(*range.selected_indices)),
                             stream,
                             mr);
    return output_idx + 1 < num_chunks ? OperatorState::has_more_output : OperatorState::finished;
  }

  // Compact this chunk's mask slice into local matched row indices, then late-materialize them as a
  // position list over a non-owning view of the build chunk (which the build operator still owns).
  SizeType const chunk_rows = build_chunk->num_rows();
  rmm::device_uvector<SizeType> local_indices(chunk_rows, stream, mr);
  rmm::device_scalar<SizeType> match_count(0, stream, mr);
  join_common::launch_compact_mask(probe_->chunk_mask(chunk_idx),
                                   chunk_rows,
                                   local_indices.data(),
                                   match_count.data(),
                                   join_common::MaskPolarity::match,
                                   stream);

  SizeType const matched = match_count.value(stream);
  local_indices.resize(matched, stream);

  auto build_view = build_chunk->view(build_->build_output_column_indices());
  output          = compose_table_pos_list(
    std::move(build_view), PositionList::from_device_uvector(std::move(local_indices)), stream, mr);

  return chunk_idx + 1 < num_chunks ? OperatorState::has_more_output : OperatorState::finished;
}

}  // namespace dbcompiler
