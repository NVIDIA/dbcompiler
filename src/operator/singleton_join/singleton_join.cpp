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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/singleton_join.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/primitive/concatenate.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

OperatorState SingletonBuildOperator::execute(std::unique_ptr<Table> input,
                                              std::unique_ptr<Table>& output,
                                              cuda::stream_ref /* stream */,
                                              rmm::device_async_resource_ref /* mr */)
{
  output = nullptr;
  std::lock_guard<std::mutex> const lock{chunks_mutex_};
  DBCOMPILER_EXPECTS(!finalized_, "SingletonBuildOperator::execute called after finalize()");
  if (input == nullptr || input->num_rows() == 0) { return OperatorState::finished; }
  chunks_.push_back(std::move(input));
  return OperatorState::finished;
}

void SingletonBuildOperator::finalize(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> const lock{chunks_mutex_};
  DBCOMPILER_EXPECTS(!finalized_, "SingletonBuildOperator::finalize already called");
  // Rebuild the row into buffers this operator owns, so probes never reach into an upstream
  // endpoint's storage and nothing upstream has to stay alive for the row's sake. This is the right
  // tradeoff since a single row doesn't consume much memory. Empty chunks were dropped in
  // execute(), so an empty list means the right input produced no row at all.
  SizeType total_rows = 0;
  if (!chunks_.empty()) {
    singleton_ = concatenate(std::move(chunks_), stream, mr);
    total_rows = singleton_->num_rows();
  }
  chunks_.clear();
  // The plan promised a scalar. Anything else would make the probe read a row that does not exist
  // or silently ignore rows, so refuse instead.
  DBCOMPILER_EXPECTS(total_rows == 1,
                     "SingletonBuildOperator: the singleton join's right input produced " +
                       std::to_string(total_rows) +
                       " rows; the plan must guarantee exactly one, for example by ending the "
                       "right input with a keyless aggregate");
  column_layout_ = singleton_->column_layout(/*preload_columns=*/{}, /*tile_rows=*/0, stream).cols;
  finalized_     = true;
}

Table const* SingletonBuildOperator::singleton() const
{
  DBCOMPILER_EXPECTS(finalized_, "SingletonBuildOperator::singleton called before finalize()");
  return singleton_.get();
}

ColumnLayout const& SingletonBuildOperator::column_layout() const
{
  DBCOMPILER_EXPECTS(finalized_, "SingletonBuildOperator::column_layout called before finalize()");
  return column_layout_;
}

SingletonJoinProbeCodeContainer::SingletonJoinProbeCodeContainer(NvrtcSource predicate)
  : preload_columns_{predicate.preload_columns}
{
  add_link_unit({std::move(predicate)},
                {},
                {KernelObject{SINGLETON_JOIN_PROBE_LTOIR_PATH,
                              SINGLETON_JOIN_PROBE_RELOC_PATH,
                              "singleton_join_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

SingletonJoinProbeCodeContainer::SingletonJoinProbeCodeContainer(NvvmSource predicate)
  : preload_columns_{predicate.preload_columns}
{
  add_link_unit({},
                {std::move(predicate)},
                {KernelObject{SINGLETON_JOIN_PROBE_LTOIR_PATH,
                              SINGLETON_JOIN_PROBE_RELOC_PATH,
                              "singleton_join_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void SingletonJoinProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  probe_kernel_ = module.get_kernel("singleton_join_probe_kernel");
  // Opt the kernel into its max dynamic shared memory once, at compilation, so execute() never
  // mutates the shared function attribute.
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(probe_kernel_));
}

CUfunction SingletonJoinProbeCodeContainer::probe_kernel() const { return probe_kernel_.get(); }

SizeType SingletonJoinProbeCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& SingletonJoinProbeCodeContainer::preload_columns() const
{ return preload_columns_; }

SingletonJoinProbeOperator::SingletonJoinProbeOperator(SingletonJoinProbeCodeContainer const* code,
                                                       SingletonBuildOperator const* build,
                                                       SizeType tile_rows)
  : code_{code}, build_{build}, tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "SingletonJoinProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr, "SingletonJoinProbeOperator: build must not be null");
  DBCOMPILER_EXPECTS(
    is_valid_preload_tile_rows(tile_rows_) && tile_rows_ >= join_internal::block_size,
    "SingletonJoinProbeOperator: tile_rows must be a positive multiple of 128 and >= block_size");
}

OperatorState SingletonJoinProbeOperator::execute(std::unique_ptr<Table> input,
                                                  std::unique_ptr<Table>& output,
                                                  cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "SingletonJoinProbeOperator::execute: input must not be null");

  SizeType const num_rows      = input->num_rows();
  ColumnLayoutResult layout    = input->column_layout(code_->preload_columns(), tile_rows_, stream);
  ColumnLayout& probe_cols     = layout.cols;
  std::size_t const smem_bytes = layout.tile_buffer_bytes;
  DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
                     "SingletonJoinProbeOperator: staged TMA tile exceeds the kernel's dynamic "
                     "shared-memory limit; reduce tile_rows or the preloaded column set");

  // Worst case every probe row passes, so size the output to num_rows.
  rmm::device_uvector<SizeType> output_indices(num_rows, stream, mr);
  rmm::device_scalar<SizeType> output_count = zeroed_device_scalar<SizeType>(stream, mr);

  if (num_rows > 0) {
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, tile_rows_), join_internal::max_grid_size);

    SizeType num_rows_arg        = num_rows;
    SizeType tile_rows_arg       = tile_rows_;
    ColumnLayout build_cols      = build_->column_layout();
    SizeType* out_indices_ptr    = output_indices.data();
    SizeType* out_count_ptr      = output_count.data();
    SizeType preload_enabled_arg = code_->preload_columns().empty() ? 0 : 1;
    void* args[]                 = {&probe_cols,
                                    &num_rows_arg,
                                    &tile_rows_arg,
                                    &build_cols,
                                    &out_indices_ptr,
                                    &out_count_ptr,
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

  // Read back the pass count (synchronizes), shrink the index buffer, and late-materialize the
  // passing probe rows as a position list over the input chunk's columns.
  SizeType const matched = output_count.value(stream);
  output_indices.resize(matched, stream);
  output = compose_table_pos_list(
    std::move(input), PositionList::from_device_uvector(std::move(output_indices)), stream, mr);
  return OperatorState::finished;
}

}  // namespace dbcompiler
