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

#include "../join_common/block_offsets_scan.hpp"
#include "../join_common/join_config.hpp"
#include "../join_common/mask_compaction.hpp"
#include "../join_common/routing_shim.hpp"
#include "../preload_columns.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/outer_join.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/null_mask.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

char const* probe_hasher_name(JoinBuildSide probe_side)
{ return probe_side == JoinBuildSide::left ? "row_hash_left" : "row_hash_right"; }

std::vector<NvrtcSource> outer_probe_sources(NvrtcSource probe_hasher,
                                             NvrtcSource predicate,
                                             JoinBuildSide probe_side)
{
  std::vector<NvrtcSource> sources;
  sources.reserve(3);
  sources.push_back(std::move(probe_hasher));
  sources.push_back(std::move(predicate));
  sources.push_back(
    join_common::make_hash_routing_shim("row_hash_probe", probe_hasher_name(probe_side)));
  return sources;
}

void make_table_nullable(Table& table)
{
  std::vector<std::unique_ptr<Column>> columns = table.release();
  for (std::unique_ptr<Column>& column : columns) {
    ColumnContents contents = column->release();
    contents.type           = contents.type.with_nullability(true);
    column                  = std::make_unique<Column>(std::move(contents));
  }
  table = Table{table.num_rows(), std::move(columns)};
}

std::unique_ptr<Table> make_empty_columns(std::vector<DataType> const& types, bool nullable)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(types.size());
  for (DataType const type : types) {
    columns.push_back(std::make_unique<Column>(
      type.with_nullability(nullable || type.nullable()), /*num_rows=*/0, Buffer{}));
  }
  return std::make_unique<Table>(0, std::move(columns));
}

std::unique_ptr<Table> make_null_row(std::vector<DataType> const& types,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(types.size());
  for (DataType const type : types) {
    DataType const nullable_type = type.with_nullability(true);
    std::unique_ptr<Column> column =
      Column::create_fixed_width_column(nullable_type, /*num_rows=*/1, stream, mr);
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(column->mutable_validity(), 0, 1, stream.value()));
    fill_sentinels(column->mutable_data(), column->validity(), 1, nullable_type.type_id(), stream);
    columns.push_back(std::move(column));
  }
  return std::make_unique<Table>(1, std::move(columns));
}

std::unique_ptr<Table> compose_outer_probe_output(std::unique_ptr<Table> probe_input,
                                                  rmm::device_uvector<SizeType> probe_indices,
                                                  rmm::device_uvector<SizeType> build_indices,
                                                  JoinBuildConcatenateOperator const& build,
                                                  bool preserve_probe,
                                                  rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr)
{
  SizeType const num_rows = static_cast<SizeType>(probe_indices.size());
  std::unique_ptr<Table> probe_table =
    compose_table_pos_list(std::move(probe_input),
                           PositionList::from_device_uvector(std::move(probe_indices)),
                           stream,
                           mr);
  if (!preserve_probe) { make_table_nullable(*probe_table); }

  std::vector<std::unique_ptr<Column>> output_columns = probe_table->release();
  std::vector<SizeType> const& build_output_indices   = build.build_output_column_indices();
  if (!build_output_indices.empty()) {
    std::unique_ptr<Table> build_table;
    if (preserve_probe) {
      Table const* build_output = build.build_output_with_null_row();
      std::vector<SizeType> identity(build_output_indices.size());
      for (SizeType column_idx = 0; column_idx < identity.size(); ++column_idx) {
        identity[column_idx] = column_idx;
      }
      build_table =
        compose_table_pos_list(build_output->view(identity),
                               PositionList::from_device_uvector(std::move(build_indices)),
                               stream,
                               mr);
    } else {
      Table const* concatenated = build.concatenated_build();
      if (concatenated->num_columns() == 0) {
        build_table = make_empty_columns(build.build_output_column_types(), /*nullable=*/false);
      } else {
        build_table =
          compose_table_pos_list(concatenated->view(build_output_indices),
                                 PositionList::from_device_uvector(std::move(build_indices)),
                                 stream,
                                 mr);
      }
    }
    for (std::unique_ptr<Column>& column : build_table->release()) {
      output_columns.push_back(std::move(column));
    }
  }
  return std::make_unique<Table>(num_rows, std::move(output_columns));
}

}  // namespace

OuterJoinProbeCodeContainer::OuterJoinProbeCodeContainer(NvrtcSource probe_hasher,
                                                         NvrtcSource predicate,
                                                         JoinBuildSide probe_side)
  : preload_columns_{
      common_preload_columns("OuterJoinProbeCodeContainer", {probe_hasher, predicate})}
{
  add_link_unit(
    outer_probe_sources(std::move(probe_hasher), std::move(predicate), probe_side),
    {},
    {KernelObject{
      OUTER_JOIN_PROBE_LTOIR_PATH, OUTER_JOIN_PROBE_RELOC_PATH, "outer_join_probe_kernel"}},
    [this](LTOIRModule const& module) { resolve_kernels(module); });
}

OuterJoinProbeCodeContainer::OuterJoinProbeCodeContainer(NvvmSource probe_hasher,
                                                         NvvmSource predicate,
                                                         JoinBuildSide probe_side)
  : preload_columns_{
      common_preload_columns("OuterJoinProbeCodeContainer", {probe_hasher, predicate})}
{
  std::vector<NvrtcSource> nvrtc_sources;
  nvrtc_sources.push_back(
    join_common::make_hash_routing_shim("row_hash_probe", probe_hasher_name(probe_side)));
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(probe_hasher));
  nvvm_sources.push_back(std::move(predicate));
  add_link_unit(
    std::move(nvrtc_sources),
    std::move(nvvm_sources),
    {KernelObject{
      OUTER_JOIN_PROBE_LTOIR_PATH, OUTER_JOIN_PROBE_RELOC_PATH, "outer_join_probe_kernel"}},
    [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void OuterJoinProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  count_kernel_            = module.get_function("outer_join_count_kernel");
  emit_kernel_             = module.get_function("outer_join_emit_kernel");
  distinct_probe_kernel_   = module.get_function("outer_join_distinct_probe_kernel");
  SizeType const count_max = static_cast<SizeType>(set_max_dynamic_shared_memory(count_kernel_));
  SizeType const emit_max  = static_cast<SizeType>(set_max_dynamic_shared_memory(emit_kernel_));
  SizeType const distinct_max =
    static_cast<SizeType>(set_max_dynamic_shared_memory(distinct_probe_kernel_));
  max_dynamic_smem_bytes_ = std::min({count_max, emit_max, distinct_max});
}

CUfunction OuterJoinProbeCodeContainer::count_kernel() const { return count_kernel_; }

CUfunction OuterJoinProbeCodeContainer::emit_kernel() const { return emit_kernel_; }

CUfunction OuterJoinProbeCodeContainer::distinct_probe_kernel() const
{ return distinct_probe_kernel_; }

SizeType OuterJoinProbeCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& OuterJoinProbeCodeContainer::preload_columns() const
{ return preload_columns_; }

OuterJoinProbeOperator::OuterJoinProbeOperator(OuterJoinProbeCodeContainer const* code,
                                               JoinBuildConcatenateOperator const* build,
                                               bool preserve_probe,
                                               OuterJoinStrategy strategy,
                                               std::vector<DataType> probe_output_types,
                                               SizeType tile_rows)
  : code_{code},
    build_{build},
    preserve_probe_{preserve_probe},
    strategy_{strategy},
    probe_output_types_{std::move(probe_output_types)},
    tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "OuterJoinProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr, "OuterJoinProbeOperator: build must not be null");
  DBCOMPILER_EXPECTS(
    strategy_ == OuterJoinStrategy::generic || strategy_ == OuterJoinStrategy::distinct_build_keys,
    "OuterJoinProbeOperator: unsupported strategy");
  DBCOMPILER_EXPECTS(
    is_valid_preload_tile_rows(tile_rows_) && tile_rows_ >= join_internal::block_size,
    "OuterJoinProbeOperator: tile_rows must be a positive multiple of 128 and >= block_size");
}

void OuterJoinProbeOperator::initialize_match_mask(rmm::cuda_stream_view stream,
                                                   rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (mask_initialized_) { return; }
  SizeType const num_build_rows = build_->total_build_rows();
  match_mask_ = std::make_unique<rmm::device_uvector<uint8_t>>(num_build_rows, stream, mr);
  if (num_build_rows > 0) {
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(match_mask_->data(), 0, num_build_rows, stream.value()));
  }
  stream.synchronize();
  mask_initialized_ = true;
}

OperatorState OuterJoinProbeOperator::execute(std::unique_ptr<Table> input,
                                              std::unique_ptr<Table>& output,
                                              rmm::cuda_stream_view stream,
                                              rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "OuterJoinProbeOperator::execute: input must not be null");
  DBCOMPILER_EXPECTS(input->num_columns() == probe_output_types_.size(),
                     "OuterJoinProbeOperator: probe schema does not match its declared types");
  if (!preserve_probe_) { initialize_match_mask(stream, mr); }

  SizeType const num_rows         = input->num_rows();
  bool const preload_enabled      = !code_->preload_columns().empty();
  SizeType const kernel_tile_rows = preload_enabled ? tile_rows_ : join_internal::block_size;
  ColumnLayoutResult layout =
    input->column_layout(code_->preload_columns(), kernel_tile_rows, stream);
  ColumnLayout& probe_cols     = layout.cols;
  std::size_t const smem_bytes = layout.tile_buffer_bytes;
  DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
                     "OuterJoinProbeOperator: staged TMA tile exceeds the kernels' dynamic "
                     "shared-memory limit; reduce tile_rows or the preloaded column set");

  rmm::device_uvector<SizeType> probe_indices(0, stream, mr);
  rmm::device_uvector<SizeType> build_indices(0, stream, mr);
  SizeType total_output_rows = 0;
  if (num_rows > 0) {
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, kernel_tile_rows), join_internal::max_grid_size);
    SizeType num_rows_arg           = num_rows;
    SizeType tile_rows_arg          = kernel_tile_rows;
    hash_map::Slot const* slots_ptr = build_->slots();
    SizeType capacity_arg           = build_->capacity();
    ColumnLayout build_cols         = build_->build_column_layout();
    uint32_t const* bloom_ptr       = build_->bloom_filter();
    SizeType bloom_num_words_arg    = build_->bloom_num_words();
    SizeType preload_enabled_arg    = preload_enabled ? 1 : 0;
    SizeType preserve_probe_arg     = preserve_probe_ ? 1 : 0;
    SizeType null_build_idx_arg     = build_->total_build_rows();
    uint8_t* match_mask_ptr =
      preserve_probe_ || match_mask_ == nullptr ? nullptr : match_mask_->data();

    if (strategy_ == OuterJoinStrategy::generic) {
      rmm::device_uvector<uint64_t> block_counts(grid_size, stream, mr);
      rmm::device_uvector<uint64_t> block_offsets(grid_size + 1, stream, mr);
      uint64_t* block_counts_ptr = block_counts.data();
      void* count_args[]         = {&probe_cols,
                                    &num_rows_arg,
                                    &tile_rows_arg,
                                    &slots_ptr,
                                    &capacity_arg,
                                    &build_cols,
                                    &block_counts_ptr,
                                    &bloom_ptr,
                                    &bloom_num_words_arg,
                                    &preload_enabled_arg,
                                    &preserve_probe_arg};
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

      join_common::launch_block_offsets_scan(
        block_counts_ptr, grid_size, block_offsets.data(), stream, mr);
      uint64_t const total_output_rows_64 = block_offsets.back_element(stream);
      DBCOMPILER_EXPECTS(total_output_rows_64 <= std::numeric_limits<SizeType>::max(),
                         "OuterJoinProbeOperator output row count exceeds the SizeType range");
      total_output_rows = static_cast<SizeType>(total_output_rows_64);
      probe_indices.resize(total_output_rows, stream);
      build_indices.resize(total_output_rows, stream);

      if (total_output_rows > 0) {
        uint64_t* block_offsets_ptr = block_offsets.data();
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
                                       &preload_enabled_arg,
                                       &preserve_probe_arg,
                                       &null_build_idx_arg,
                                       &match_mask_ptr};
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
    } else {
      probe_indices.resize(num_rows, stream);
      build_indices.resize(num_rows, stream);
      std::unique_ptr<rmm::device_scalar<SizeType>> output_count;
      if (!preserve_probe_) {
        output_count = std::make_unique<rmm::device_scalar<SizeType>>(0, stream, mr);
      }
      SizeType* probe_indices_ptr = probe_indices.data();
      SizeType* build_indices_ptr = build_indices.data();
      SizeType* output_count_ptr  = output_count ? output_count->data() : nullptr;
      void* distinct_args[]       = {&probe_cols,
                                     &num_rows_arg,
                                     &tile_rows_arg,
                                     &slots_ptr,
                                     &capacity_arg,
                                     &build_cols,
                                     &probe_indices_ptr,
                                     &build_indices_ptr,
                                     &output_count_ptr,
                                     &bloom_ptr,
                                     &bloom_num_words_arg,
                                     &preload_enabled_arg,
                                     &preserve_probe_arg,
                                     &null_build_idx_arg,
                                     &match_mask_ptr};
      DBCOMPILER_CU_TRY(cuLaunchKernel(code_->distinct_probe_kernel(),
                                       grid_size,
                                       1,
                                       1,
                                       join_internal::block_size,
                                       1,
                                       1,
                                       static_cast<unsigned int>(smem_bytes),
                                       stream.value(),
                                       distinct_args,
                                       nullptr));
      if (preserve_probe_) {
        total_output_rows = num_rows;
      } else {
        total_output_rows = output_count->value(stream);
        probe_indices.resize(total_output_rows, stream);
        build_indices.resize(total_output_rows, stream);
      }
    }
  }

  std::unique_ptr<Table> joined = compose_outer_probe_output(std::move(input),
                                                             std::move(probe_indices),
                                                             std::move(build_indices),
                                                             *build_,
                                                             preserve_probe_,
                                                             stream,
                                                             mr);
  if (preserve_probe_) {
    output = std::move(joined);
  } else {
    output = nullptr;
    if (total_output_rows > 0) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      buffered_outputs_.push_back(std::move(joined));
    }
  }
  return OperatorState::finished;
}

SizeType OuterJoinProbeOperator::num_buffered_outputs() const
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  return static_cast<SizeType>(buffered_outputs_.size());
}

std::unique_ptr<Table> OuterJoinProbeOperator::take_buffered_output(SizeType output_idx)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  DBCOMPILER_EXPECTS(output_idx < buffered_outputs_.size(),
                     "OuterJoinProbeOperator buffered output index out of range");
  return std::move(buffered_outputs_[output_idx]);
}

uint8_t const* OuterJoinProbeOperator::match_mask() const
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  return match_mask_ ? match_mask_->data() : nullptr;
}

std::vector<DataType> const& OuterJoinProbeOperator::probe_output_types() const
{ return probe_output_types_; }

OuterJoinBuildPreservedEmitOperator::OuterJoinBuildPreservedEmitOperator(
  JoinBuildConcatenateOperator const* build, OuterJoinProbeOperator* probe)
  : build_{build}, probe_{probe}
{
  DBCOMPILER_EXPECTS(build_ != nullptr,
                     "OuterJoinBuildPreservedEmitOperator: build must not be null");
  DBCOMPILER_EXPECTS(probe_ != nullptr,
                     "OuterJoinBuildPreservedEmitOperator: probe must not be null");
}

std::unique_ptr<Table> OuterJoinBuildPreservedEmitOperator::compose_unmatched_output(
  rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  SizeType const num_build_rows = build_->total_build_rows();
  uint8_t const* match_mask     = probe_->match_mask();
  std::unique_ptr<rmm::device_uvector<uint8_t>> empty_mask;
  if (match_mask == nullptr) {
    empty_mask = std::make_unique<rmm::device_uvector<uint8_t>>(num_build_rows, stream, mr);
    if (num_build_rows > 0) {
      DBCOMPILER_CUDA_TRY(cudaMemsetAsync(empty_mask->data(), 0, num_build_rows, stream.value()));
    }
    match_mask = empty_mask->data();
  }

  rmm::device_uvector<SizeType> build_indices(num_build_rows, stream, mr);
  rmm::device_scalar<SizeType> output_count(0, stream, mr);
  join_common::launch_compact_mask(match_mask,
                                   num_build_rows,
                                   build_indices.data(),
                                   output_count.data(),
                                   join_common::MaskPolarity::no_match,
                                   stream);
  SizeType const num_unmatched = output_count.value(stream);
  build_indices.resize(num_unmatched, stream);

  std::unique_ptr<Table> null_probe_row = make_null_row(probe_->probe_output_types(), stream, mr);
  rmm::device_uvector<SizeType> null_indices(num_unmatched, stream, mr);
  if (num_unmatched > 0) {
    DBCOMPILER_CUDA_TRY(
      cudaMemsetAsync(null_indices.data(), 0, num_unmatched * sizeof(SizeType), stream.value()));
  }
  std::unique_ptr<Table> probe_table =
    compose_table_pos_list(std::move(null_probe_row),
                           PositionList::from_device_uvector(std::move(null_indices)),
                           stream,
                           mr);

  std::unique_ptr<Table> build_table;
  std::vector<SizeType> const& build_output_indices = build_->build_output_column_indices();
  if (build_output_indices.empty()) {
    build_table = std::make_unique<Table>(num_unmatched, std::vector<std::unique_ptr<Column>>{});
  } else if (build_->concatenated_build()->num_columns() == 0) {
    build_table = make_empty_columns(build_->build_output_column_types(), /*nullable=*/false);
  } else {
    build_table =
      compose_table_pos_list(build_->concatenated_build()->view(build_output_indices),
                             PositionList::from_device_uvector(std::move(build_indices)),
                             stream,
                             mr);
  }

  std::vector<std::unique_ptr<Column>> output_columns = probe_table->release();
  for (std::unique_ptr<Column>& column : build_table->release()) {
    output_columns.push_back(std::move(column));
  }
  return std::make_unique<Table>(num_unmatched, std::move(output_columns));
}

OperatorState OuterJoinBuildPreservedEmitOperator::execute(std::unique_ptr<Table> input,
                                                           std::unique_ptr<Table>& output,
                                                           rmm::cuda_stream_view stream,
                                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(
    input == nullptr,
    "OuterJoinBuildPreservedEmitOperator::execute: input must be null (source operator)");

  SizeType const buffered_outputs = probe_->num_buffered_outputs();
  SizeType const output_idx       = next_output_.fetch_add(1, std::memory_order_relaxed);
  if (output_idx < buffered_outputs) {
    output = probe_->take_buffered_output(output_idx);
    // A different worker stream may pull a chunk than the one that created its position lists.
    // Downstream operators consume the chunk on `stream`, so order every owning buffer's eventual
    // release after work enqueued there.
    for (SizeType column_idx = 0; column_idx < output->num_columns(); ++column_idx) {
      output->column(column_idx)->set_stream(stream);
    }
    return OperatorState::has_more_output;
  }
  if (output_idx == buffered_outputs) {
    output = compose_unmatched_output(stream, mr);
    return OperatorState::finished;
  }
  output = nullptr;
  return OperatorState::finished;
}

}  // namespace dbcompiler
