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

#include "../groupby_common/helper.hpp"
#include "../join_common/join_config.hpp"
#include "../join_common/routing_shim.hpp"
#include "../preload_columns.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/group_join.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/utilities/cuda_event.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <deque>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

char const* probe_hasher_name(JoinBuildSide probe_side)
{ return probe_side == JoinBuildSide::left ? "row_hash_left" : "row_hash_right"; }

void order_release_after(Table& input, rmm::cuda_stream_view stream)
{
  for (SizeType column_idx = 0; column_idx < input.num_columns(); ++column_idx) {
    input.column(column_idx)->set_stream(stream);
  }
}

}  // namespace

GroupJoinCodeContainer::GroupJoinCodeContainer(NvrtcSource probe_hasher,
                                               NvrtcSource predicate,
                                               NvrtcSource init,
                                               NvrtcSource update,
                                               NvrtcSource extract,
                                               JoinBuildSide probe_side)
  : preload_columns_{
      common_preload_columns("GroupJoinCodeContainer", {probe_hasher, predicate, update})}
{
  add_init_unit({std::move(init)}, {});
  add_probe_unit(
    {std::move(probe_hasher), std::move(predicate), std::move(update)}, {}, probe_side);
  add_extract_unit({std::move(extract)}, {});
}

GroupJoinCodeContainer::GroupJoinCodeContainer(NvvmSource probe_hasher,
                                               NvvmSource predicate,
                                               NvvmSource init,
                                               NvvmSource update,
                                               NvvmSource extract,
                                               JoinBuildSide probe_side)
  : preload_columns_{
      common_preload_columns("GroupJoinCodeContainer", {probe_hasher, predicate, update})}
{
  add_init_unit({}, {std::move(init)});
  add_probe_unit(
    {}, {std::move(probe_hasher), std::move(predicate), std::move(update)}, probe_side);
  add_extract_unit({}, {std::move(extract)});
}

void GroupJoinCodeContainer::add_init_unit(std::vector<NvrtcSource> nvrtc_sources,
                                           std::vector<NvvmSource> nvvm_sources)
{
  add_link_unit(
    std::move(nvrtc_sources),
    std::move(nvvm_sources),
    {KernelObject{GROUPBY_INIT_LTOIR_PATH, GROUPBY_INIT_RELOC_PATH, "groupby_init_kernel"}},
    [this](LTOIRModule const& module) { init_kernel_ = module.get_kernel("groupby_init_kernel"); });
}

void GroupJoinCodeContainer::add_probe_unit(std::vector<NvrtcSource> nvrtc_sources,
                                            std::vector<NvvmSource> nvvm_sources,
                                            JoinBuildSide probe_side)
{
  nvrtc_sources.push_back(
    join_common::make_hash_routing_shim("row_hash_probe", probe_hasher_name(probe_side)));
  add_link_unit(
    std::move(nvrtc_sources),
    std::move(nvvm_sources),
    {KernelObject{
      GROUP_JOIN_PROBE_LTOIR_PATH, GROUP_JOIN_PROBE_RELOC_PATH, "group_join_probe_kernel"}},
    [this](LTOIRModule const& module) {
      probe_kernel_           = module.get_kernel("group_join_probe_kernel");
      max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(probe_kernel_));
    });
}

void GroupJoinCodeContainer::add_extract_unit(std::vector<NvrtcSource> nvrtc_sources,
                                              std::vector<NvvmSource> nvvm_sources)
{
  add_link_unit(
    std::move(nvrtc_sources),
    std::move(nvvm_sources),
    {KernelObject{
      GROUP_JOIN_EXTRACT_LTOIR_PATH, GROUP_JOIN_EXTRACT_RELOC_PATH, "group_join_extract_kernel"}},
    [this](LTOIRModule const& module) {
      extract_kernel_ = module.get_kernel("group_join_extract_kernel");
    });
}

CUfunction GroupJoinCodeContainer::init_kernel() const { return init_kernel_.get(); }

CUfunction GroupJoinCodeContainer::probe_kernel() const { return probe_kernel_.get(); }

CUfunction GroupJoinCodeContainer::extract_kernel() const { return extract_kernel_.get(); }

SizeType GroupJoinCodeContainer::max_dynamic_smem_bytes() const { return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& GroupJoinCodeContainer::preload_columns() const
{ return preload_columns_; }

struct GroupJoinOperator::State {
  std::unique_ptr<rmm::device_buffer> aggregate_states;
  CudaEvent initialized;
  std::deque<CudaEvent> accumulated;

  ~State()
  {
    for (CudaEvent const& event : accumulated) {
      static_cast<void>(cudaEventSynchronize(event.get()));
    }
  }
};

GroupJoinOperator::GroupJoinOperator(GroupJoinCodeContainer const* code,
                                     JoinBuildConcatenateOperator const* build,
                                     SizeType aggregate_state_size,
                                     std::vector<DataType> probe_column_types,
                                     std::vector<DataType> key_column_types,
                                     std::vector<DataType> output_aggregate_column_types,
                                     SizeType tile_rows)
  : code_{code},
    build_{build},
    aggregate_state_size_{aggregate_state_size},
    probe_column_types_{std::move(probe_column_types)},
    key_column_types_{std::move(key_column_types)},
    output_aggregate_column_types_{std::move(output_aggregate_column_types)},
    tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "GroupJoinOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr, "GroupJoinOperator: build must not be null");
  DBCOMPILER_EXPECTS(aggregate_state_size_ > 0,
                     "GroupJoinOperator: aggregate state size must be positive");
  DBCOMPILER_EXPECTS(
    is_valid_preload_tile_rows(tile_rows_) && tile_rows_ >= join_internal::block_size,
    "GroupJoinOperator: tile_rows must be a positive multiple of 128 and >= block_size");
}

GroupJoinOperator::~GroupJoinOperator() = default;

std::unique_ptr<GroupJoinOperator::State> GroupJoinOperator::make_state(
  rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) const
{
  SizeType const num_build_rows = build_->total_build_rows();
  DBCOMPILER_EXPECTS(static_cast<std::size_t>(num_build_rows) <=
                       std::numeric_limits<std::size_t>::max() / aggregate_state_size_,
                     "GroupJoinOperator aggregate-state allocation size overflows size_t");

  auto state = std::make_unique<State>();
  if (num_build_rows == 0) {
    state->aggregate_states = std::make_unique<rmm::device_buffer>(0, stream, mr);
  } else {
    state->aggregate_states = groupby::alloc_init_agg_states(
      code_->init_kernel(), num_build_rows, aggregate_state_size_, stream, mr);
  }
  state->initialized.record(stream);
  return state;
}

OperatorState GroupJoinOperator::execute(std::unique_ptr<Table> input,
                                         std::unique_ptr<Table>& output,
                                         rmm::cuda_stream_view stream,
                                         rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "GroupJoinOperator::execute input must not be null");
  DBCOMPILER_EXPECTS(input->num_columns() == probe_column_types_.size(),
                     "GroupJoinOperator probe column count does not match the compiled schema");
  for (SizeType column_idx = 0; column_idx < input->num_columns(); ++column_idx) {
    DBCOMPILER_EXPECTS(input->column(column_idx)->type() == probe_column_types_[column_idx],
                       "GroupJoinOperator probe column type does not match the compiled schema");
  }
  (void)input->slot_map();
  output = nullptr;

  SizeType const num_rows = input->num_rows();
  State* state            = nullptr;
  CudaEvent* accumulated  = nullptr;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "GroupJoinOperator::execute called after finalize()");
    if (num_rows == 0) { return OperatorState::finished; }
    if (state_ == nullptr) { state_ = make_state(stream, mr); }
    state       = state_.get();
    accumulated = &state_->accumulated.emplace_back();
  }

  state->initialized.stream_wait(stream);
  order_release_after(*input, stream);

  std::vector<SizeType> const& preload_columns = code_->preload_columns();
  SizeType const kernel_tile_rows =
    preload_columns.empty() ? join_internal::block_size : tile_rows_;
  ColumnLayoutResult layout = input->column_layout(preload_columns, kernel_tile_rows, stream);
  DBCOMPILER_EXPECTS(layout.tile_buffer_bytes <= code_->max_dynamic_smem_bytes(),
                     "GroupJoinOperator staged tile exceeds the kernel's dynamic shared-memory "
                     "limit; reduce tile_rows or the preloaded column set");

  SizeType const grid_size =
    std::min(divide_round_up(num_rows, kernel_tile_rows), join_internal::max_grid_size);
  ColumnLayout probe_cols           = layout.cols;
  SizeType num_rows_arg             = num_rows;
  SizeType tile_rows_arg            = kernel_tile_rows;
  hash_map::Slot const* slots_ptr   = build_->slots();
  SizeType capacity_arg             = build_->capacity();
  ColumnLayout build_cols           = build_->build_column_layout();
  void* aggregate_states_ptr        = state->aggregate_states->data();
  SizeType aggregate_state_size_arg = aggregate_state_size_;
  uint32_t const* bloom_ptr         = build_->bloom_filter();
  SizeType bloom_num_words_arg      = build_->bloom_num_words();
  SizeType preload_enabled_arg      = preload_columns.empty() ? 0 : 1;
  void* args[]                      = {&probe_cols,
                                       &num_rows_arg,
                                       &tile_rows_arg,
                                       &slots_ptr,
                                       &capacity_arg,
                                       &build_cols,
                                       &aggregate_states_ptr,
                                       &aggregate_state_size_arg,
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
                                   static_cast<unsigned int>(layout.tile_buffer_bytes),
                                   stream.value(),
                                   args,
                                   nullptr));

  cudaError_t const record_error = cudaEventRecord(accumulated->get(), stream.value());
  if (record_error != cudaSuccess) {
    static_cast<void>(cudaStreamSynchronize(stream.value()));
    DBCOMPILER_CUDA_TRY(record_error);
  }
  return OperatorState::finished;
}

void GroupJoinOperator::finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  std::unique_ptr<State> state;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "GroupJoinOperator::finalize already called");
    finalized_ = true;
    state      = std::move(state_);
  }
  if (state == nullptr) { state = make_state(stream, mr); }

  state->initialized.stream_wait(stream);
  for (CudaEvent const& accumulated : state->accumulated) {
    accumulated.stream_wait(stream);
  }

  SizeType const num_build_rows = build_->total_build_rows();
  result_                       = groupby::make_output_table(
    key_column_types_, output_aggregate_column_types_, num_build_rows, stream, mr);
  if (num_build_rows > 0) {
    std::unique_ptr<rmm::device_uvector<void*>> output_cols_owner =
      result_->mutable_column_layout(stream, mr);
    void* const* output_cols          = output_cols_owner->data();
    ColumnLayout build_cols           = build_->build_column_layout();
    SizeType num_build_rows_arg       = num_build_rows;
    void const* aggregate_states_ptr  = state->aggregate_states->data();
    SizeType aggregate_state_size_arg = aggregate_state_size_;
    void* args[]                      = {&build_cols,
                                         &num_build_rows_arg,
                                         &aggregate_states_ptr,
                                         &aggregate_state_size_arg,
                                         &output_cols};
    SizeType const grid_size = std::min(divide_round_up(num_build_rows, join_internal::block_size),
                                        join_internal::max_grid_size);
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->extract_kernel(),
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

  stream.synchronize();
}

std::unique_ptr<Table> GroupJoinOperator::release_result()
{
  DBCOMPILER_EXPECTS(finalized_, "GroupJoinOperator::release_result called before finalize()");
  DBCOMPILER_EXPECTS(result_ != nullptr, "GroupJoinOperator::release_result already called");
  return std::move(result_);
}

}  // namespace dbcompiler
