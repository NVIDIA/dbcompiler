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

#include "../preload_columns.hpp"
#include "reduce_config.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

ReduceCodeContainer::ReduceCodeContainer(NvrtcSource init_source,
                                         NvrtcSource update_source,
                                         NvrtcSource merge_source,
                                         NvrtcSource extract_source)
  : preload_columns_{common_preload_columns(
      "ReduceCodeContainer", {init_source, update_source, merge_source, extract_source})}
{
  add_link_unit({std::move(init_source),
                 std::move(update_source),
                 std::move(merge_source),
                 std::move(extract_source)},
                {},
                {KernelObject{REDUCE_UNFILTERED_KERNEL_LTOIR_PATH,
                              REDUCE_UNFILTERED_KERNEL_RELOC_PATH,
                              "reduce_unfiltered_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

ReduceCodeContainer::ReduceCodeContainer(NvvmSource source)
  : preload_columns_{source.preload_columns}
{
  add_link_unit({},
                {std::move(source)},
                {KernelObject{REDUCE_UNFILTERED_KERNEL_LTOIR_PATH,
                              REDUCE_UNFILTERED_KERNEL_RELOC_PATH,
                              "reduce_unfiltered_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

ReduceCodeContainer::ReduceCodeContainer(NvrtcSource init_source,
                                         NvrtcSource update_source,
                                         NvrtcSource merge_source,
                                         NvrtcSource extract_source,
                                         NvrtcSource filter_source)
  : preload_columns_{common_preload_columns(
      "ReduceCodeContainer",
      {init_source, update_source, merge_source, extract_source, filter_source})}
{
  add_link_unit({std::move(init_source),
                 std::move(update_source),
                 std::move(merge_source),
                 std::move(extract_source),
                 std::move(filter_source)},
                {},
                {KernelObject{REDUCE_FILTERED_KERNEL_LTOIR_PATH,
                              REDUCE_FILTERED_KERNEL_RELOC_PATH,
                              "reduce_filtered_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

ReduceCodeContainer::ReduceCodeContainer(NvvmSource agg_source, NvvmSource filter_source)
  : preload_columns_{common_preload_columns("ReduceCodeContainer", {agg_source, filter_source})}
{
  add_link_unit({},
                {std::move(agg_source), std::move(filter_source)},
                {KernelObject{REDUCE_FILTERED_KERNEL_LTOIR_PATH,
                              REDUCE_FILTERED_KERNEL_RELOC_PATH,
                              "reduce_filtered_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void ReduceCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  init_kernel_       = module.get_kernel("reduce_init_kernel");
  accumulate_kernel_ = module.get_kernel("reduce_accumulate_kernel");
  extract_kernel_    = module.get_kernel("reduce_extract_kernel");
  // Opt the accumulate kernel into its max dynamic shared memory once, at compilation, so launch()
  // never mutates the (shared) function attribute (a data race across concurrent operators). See
  // set_max_dynamic_shared_memory.
  set_max_dynamic_shared_memory(accumulate_kernel_);
}

CUfunction ReduceCodeContainer::init_kernel() const { return init_kernel_.get(); }
CUfunction ReduceCodeContainer::accumulate_kernel() const { return accumulate_kernel_.get(); }
CUfunction ReduceCodeContainer::extract_kernel() const { return extract_kernel_.get(); }

std::vector<SizeType> const& ReduceCodeContainer::preload_columns() const
{ return preload_columns_; }

namespace {

constexpr SizeType reduce_block_size = 128;

static_assert(reduce_default_tile_rows % preload_tile_row_alignment == 0,
              "reduce_default_tile_rows must be a multiple of 128 for 16B TMA alignment");
// Power-of-two for the tree reduction; every tile fills the block since tile_rows is a multiple
// of 128.
static_assert(reduce_block_size >= 32 && reduce_block_size % 32 == 0 &&
                (reduce_block_size & (reduce_block_size - 1)) == 0 && reduce_block_size <= 128,
              "reduce_block_size must be a power of two, a multiple of 32, and <= the tile_rows "
              "granularity of 128");

}  // namespace

ReduceOperator::ReduceOperator(ReduceCodeContainer const* code,
                               SizeType agg_state_size,
                               std::vector<DataType> output_column_types,
                               rmm::cuda_stream_view stream,
                               rmm::device_async_resource_ref mr,
                               SizeType tile_rows)
  : code_{code},
    agg_state_size_{agg_state_size},
    output_column_types_{std::move(output_column_types)},
    global_state_{static_cast<std::size_t>(agg_state_size_), stream, mr},
    tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(agg_state_size_ > 0, "ReduceOperator: agg_state_size must be positive");
  // Each thread owns a private shared agg slot, so cap per-thread state to keep that region small.
  DBCOMPILER_EXPECTS(
    agg_state_size_ <= static_cast<SizeType>(reduce_internal::max_private_state_bytes),
    "ReduceOperator: agg_state_size exceeds the per-thread private-state cap "
    "(reduce_internal::max_private_state_bytes)");
  DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(tile_rows_),
                     "ReduceOperator: tile_rows must be a positive multiple of 128");

  // Initialize the global aggregate state via the JIT-linked aggregate_init fragment.
  auto state_ptr = global_state_.data();
  void* args[]   = {&state_ptr};
  DBCOMPILER_CU_TRY(
    cuLaunchKernel(code_->init_kernel(), 1, 1, 1, 1, 1, 1, 0, stream.value(), args, nullptr));
  stream.synchronize();
}

OperatorState ReduceOperator::execute(std::unique_ptr<Table> input,
                                      std::unique_ptr<Table>& output,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(!finalized_, "ReduceOperator::execute called after finalize()");
  output = nullptr;
  if (input == nullptr || input->num_rows() == 0) { return OperatorState::finished; }

  SizeType const num_rows = input->num_rows();
  launch(std::move(input), num_rows, stream, mr);
  return OperatorState::finished;
}

void ReduceOperator::launch(std::unique_ptr<Table> input,
                            SizeType num_rows,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr)
{
  // Build the per-launch descriptor passed to the kernel as a __grid_constant__ parameter so it is
  // located in the constant memory. Each launch is self-describing, so concurrent streams never
  // alias it.
  ColumnLayoutResult layout = input->column_layout(code_->preload_columns(), tile_rows_, stream);
  ColumnLayout& cols        = layout.cols;

  // Dynamic shared memory holds only the per-thread aggregate slots and the per-column tile
  // buffers.
  std::size_t const tile_buffer_bytes = layout.tile_buffer_bytes;
  std::size_t const smem_bytes =
    align_up(static_cast<std::size_t>(reduce_block_size) * agg_state_size_, std::size_t{16}) +
    tile_buffer_bytes;

  // The accumulate kernel's dynamic shared-memory opt-in is set once at construction; here we only
  // validate that this launch's per-thread slots + tile fit within it.
  int const smem_optin = max_shared_memory_per_block_optin();
  DBCOMPILER_EXPECTS(
    smem_bytes <= static_cast<std::size_t>(smem_optin),
    "ReduceOperator: preload tile exceeds the per-block shared-memory limit; stage fewer/narrower "
    "columns or use a smaller tile_rows",
    NotImplementedError);

  // Grid-stride over processing tiles (`tile_rows_` rows each); cap high so small tiles still
  // feed every SM.
  SizeType const grid_size =
    std::min(divide_round_up(num_rows, tile_rows_), reduce_internal::max_preload_grid_size);

  // The descriptor is passed by value; the driver copies it into the launch's constant-bank
  // parameter space, so it only needs to outlive this launch call. The per-launch scalars follow as
  // ordinary arguments.
  auto num_rows_arg   = num_rows;
  auto tile_rows_arg  = tile_rows_;
  auto state_ptr      = global_state_.data();
  auto state_size_arg = agg_state_size_;
  void* args[]        = {&cols, &num_rows_arg, &tile_rows_arg, &state_ptr, &state_size_arg};

  DBCOMPILER_CU_TRY(cuLaunchKernel(code_->accumulate_kernel(),
                                   grid_size,
                                   1,
                                   1,
                                   static_cast<unsigned int>(reduce_block_size),
                                   1,
                                   1,
                                   static_cast<unsigned int>(smem_bytes),
                                   stream.value(),
                                   args,
                                   nullptr));
  stream.synchronize();
}

void ReduceOperator::finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(!finalized_, "ReduceOperator::finalize already called");

  // Allocate the one-row owning output table.
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(output_column_types_.size());
  for (auto const type : output_column_types_) {
    columns.push_back(Column::create_fixed_width_column(type, SizeType{1}, stream, mr));
  }
  auto output_table = std::make_unique<Table>(SizeType{1}, std::move(columns));

  void const* state_ptr     = global_state_.data();
  auto const out_cols_owner = output_table->mutable_column_layout(stream, mr);
  void* const* out_cols     = out_cols_owner->data();
  void* args[]              = {&state_ptr, &out_cols};

  DBCOMPILER_CU_TRY(
    cuLaunchKernel(code_->extract_kernel(), 1, 1, 1, 1, 1, 1, 0, stream.value(), args, nullptr));
  stream.synchronize();

  finalized_ = true;
  result_    = std::move(output_table);
}

std::unique_ptr<Table> ReduceOperator::release_result()
{
  DBCOMPILER_EXPECTS(finalized_, "ReduceOperator::release_result called before finalize()");
  DBCOMPILER_EXPECTS(result_ != nullptr, "ReduceOperator::release_result already called");
  return std::move(result_);
}

}  // namespace dbcompiler
