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

#include "reduce_config.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

ReduceCodeContainer::ReduceCodeContainer(NvrtcSource init_source,
                                         NvrtcSource update_source,
                                         NvrtcSource merge_source,
                                         NvrtcSource extract_source)
  : ltoir_module_{{std::move(init_source),
                   std::move(update_source),
                   std::move(merge_source),
                   std::move(extract_source)},
                  {},
                  {KernelObject{REDUCE_UNFILTERED_KERNEL_LTOIR_PATH, "reduce_unfiltered_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

ReduceCodeContainer::ReduceCodeContainer(NvvmSource source)
  : ltoir_module_{{},
                  {std::move(source)},
                  {KernelObject{REDUCE_UNFILTERED_KERNEL_LTOIR_PATH, "reduce_unfiltered_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

ReduceCodeContainer::ReduceCodeContainer(NvrtcSource init_source,
                                         NvrtcSource update_source,
                                         NvrtcSource merge_source,
                                         NvrtcSource extract_source,
                                         NvrtcSource filter_source)
  : ltoir_module_{{std::move(init_source),
                   std::move(update_source),
                   std::move(merge_source),
                   std::move(extract_source),
                   std::move(filter_source)},
                  {},
                  {KernelObject{REDUCE_FILTERED_KERNEL_LTOIR_PATH, "reduce_filtered_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

ReduceCodeContainer::ReduceCodeContainer(NvvmSource agg_source, NvvmSource filter_source)
  : ltoir_module_{{},
                  {std::move(agg_source), std::move(filter_source)},
                  {KernelObject{REDUCE_FILTERED_KERNEL_LTOIR_PATH, "reduce_filtered_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

// TODO (2 versions -> 1 version): Revise or delete this preload ctor once unified to dual-index.
ReduceCodeContainer::ReduceCodeContainer(NvrtcSource init_source,
                                         NvrtcSource update_source,
                                         NvrtcSource merge_source,
                                         NvrtcSource extract_source,
                                         NvrtcSource filter_source,
                                         ReducePreloadTag)
  : ltoir_module_{{std::move(init_source),
                   std::move(update_source),
                   std::move(merge_source),
                   std::move(extract_source),
                   std::move(filter_source)},
                  {},
                  {KernelObject{REDUCE_PRELOAD_KERNEL_LTOIR_PATH, "reduce_preload_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")},
    is_preload_{true}
{
}

JitTimings const& ReduceCodeContainer::jit_timings() const { return ltoir_module_.jit_timings(); }

// TODO (2 versions -> 1 version): Revise or delete is_preload() once unified to dual-index.
bool ReduceCodeContainer::is_preload() const { return is_preload_; }

CUfunction ReduceCodeContainer::init_kernel() const { return init_kernel_; }
CUfunction ReduceCodeContainer::accumulate_kernel() const { return accumulate_kernel_; }
CUfunction ReduceCodeContainer::extract_kernel() const { return extract_kernel_; }

ReduceOperator::ReduceOperator(ReduceCodeContainer const* code,
                               SizeType agg_state_size,
                               std::vector<DataType> output_column_types,
                               rmm::cuda_stream_view stream,
                               rmm::device_async_resource_ref mr,
                               std::vector<SizeType> preload_columns)
  : code_{code},
    agg_state_size_{agg_state_size},
    output_column_types_{std::move(output_column_types)},
    global_state_{static_cast<std::size_t>(agg_state_size_), stream, mr},
    preload_columns_{std::move(preload_columns)}
{
  DBCOMPILER_EXPECTS(agg_state_size_ > 0, "ReduceOperator: agg_state_size must be positive");
  DBCOMPILER_EXPECTS(
    static_cast<std::size_t>(reduce_internal::num_agg_locations) * agg_state_size_ <=
      static_cast<std::size_t>(reduce_internal::max_shared_bytes),
    "ReduceOperator: 32 * agg_state_size exceeds the shared-memory safety limit");
  // TODO (2 versions -> 1 version): Revise or delete this preload/plain consistency check once
  // unified to dual-index.
  // The preload-column set and the linked kernel variant must agree: a non-empty set requires the
  // preload kernel (dual-index fragment ABI), and the plain kernel must be paired with an empty
  // set.
  DBCOMPILER_EXPECTS(preload_columns_.empty() != code_->is_preload(),
                     "ReduceOperator: preload_columns must be non-empty iff the code container "
                     "links the preload kernel variant");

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

  SizeType const num_rows       = input->num_rows();
  auto const device_column_ptrs = input->column_device_ptrs(stream, mr);

  if (preload_columns_.empty()) {
    SizeType const grid_size = std::min(divide_round_up(num_rows, reduce_internal::block_size),
                                        reduce_internal::max_grid_size);
    unsigned int const shared_bytes = reduce_internal::num_agg_locations * agg_state_size_;

    auto columns_ptr    = device_column_ptrs->data();
    auto num_rows_arg   = num_rows;
    auto state_ptr      = global_state_.data();
    auto state_size_arg = agg_state_size_;
    void* args[]        = {&columns_ptr, &num_rows_arg, &state_ptr, &state_size_arg};

    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->accumulate_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     reduce_internal::block_size,
                                     1,
                                     1,
                                     shared_bytes,
                                     stream.value(),
                                     args,
                                     nullptr));
    stream.synchronize();
    return OperatorState::finished;
  }

  launch_preload(std::move(input), num_rows, device_column_ptrs->data(), stream, mr);
  return OperatorState::finished;
}

void ReduceOperator::launch_preload(std::unique_ptr<Table> input,
                                    SizeType num_rows,
                                    void const* const* columns_ptr,
                                    rmm::cuda_stream_view stream,
                                    rmm::device_async_resource_ref mr)
{
  SizeType const num_cols = input->num_columns();

  // preload_elem_bytes[col] is the per-column tile-buffer plan: 0 means the column is read
  // straight from global memory; otherwise it is that column's element size, which drives its
  // cp.async.bulk byte count.
  std::vector<unsigned char> preload_elem_bytes(num_cols, 0);
  std::size_t tile_buffer_bytes = 0;  // total bytes of the per-column tile buffers
  for (SizeType const col : preload_columns_) {
    DBCOMPILER_EXPECTS(col < num_cols, "ReduceOperator: preload column index out of range");
    Column const* column = input->column(col);
    // Scope A only stages dense, fixed-width, non-null columns. Anything else fails loudly rather
    // than silently reading the wrong bytes out of the shared tile buffer.
    DBCOMPILER_EXPECTS(column->type().type_id() != DataType::STRING,
                       "ReduceOperator: preloading variable-length columns is not yet supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(column->pos_list() == nullptr,
                       "ReduceOperator: preloading position-list-backed columns is not yet "
                       "supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(!column->has_validity_mask(),
                       "ReduceOperator: preloading columns with a validity mask is not yet "
                       "supported",
                       NotImplementedError);
    std::size_t const elem_size = fixed_element_size(column->type().type_id());
    DBCOMPILER_EXPECTS(elem_size > 0 && elem_size <= 8,
                       "ReduceOperator: preloaded columns must be fixed-width and at most 8 bytes",
                       NotImplementedError);
    preload_elem_bytes[col] = static_cast<unsigned char>(elem_size);
    tile_buffer_bytes += elem_size * reduce_internal::tile_rows;
  }
  auto const preload_elem_bytes_dev = copy_to_device(preload_elem_bytes, stream, mr);

  // Dynamic shared-memory budget, mirroring the layout reduce_accumulate_kernel reconstructs on
  // device: [agg slots](16-aligned) + [per-column tile buffers] + [4*num_cols pointer view]. The
  // tile mbarrier is a separate static cuda::barrier, so it is not part of this allocation.
  std::size_t smem_bytes =
    reduce_internal::align_up(
      static_cast<std::size_t>(reduce_internal::num_agg_locations) * agg_state_size_,
      std::size_t{16}) +
    tile_buffer_bytes;
  smem_bytes = reduce_internal::align_up(smem_bytes, std::size_t{8}) +
               static_cast<std::size_t>(4) * num_cols * sizeof(void*);

  int const smem_optin = max_shared_memory_per_block_optin();
  DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(smem_optin),
                     "ReduceOperator: preload tile exceeds the per-block shared-memory limit; "
                     "fewer/narrower preload columns or a smaller tile are required",
                     NotImplementedError);

  // Opt in to >48KB dynamic shared memory for this kernel before launching with that much.
  DBCOMPILER_CU_TRY(cuFuncSetAttribute(code_->accumulate_kernel(),
                                       CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                       static_cast<int>(smem_bytes)));

  SizeType const grid_size =
    std::min(divide_round_up(num_rows, reduce_internal::tile_rows), reduce_internal::max_grid_size);

  auto columns_arg            = columns_ptr;
  auto preload_elem_bytes_arg = preload_elem_bytes_dev->data();
  auto num_cols_arg           = num_cols;
  auto num_rows_arg           = num_rows;
  auto state_ptr              = global_state_.data();
  auto state_size_arg         = agg_state_size_;
  void* args[]                = {&columns_arg,
                                 &preload_elem_bytes_arg,
                                 &num_cols_arg,
                                 &num_rows_arg,
                                 &state_ptr,
                                 &state_size_arg};

  DBCOMPILER_CU_TRY(cuLaunchKernel(code_->accumulate_kernel(),
                                   grid_size,
                                   1,
                                   1,
                                   reduce_internal::block_size,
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
  auto output_table    = std::make_unique<Table>(SizeType{1}, std::move(columns));
  auto output_mut_ptrs = output_table->mutable_column_device_ptrs(stream, mr);

  void const* state_ptr = global_state_.data();
  auto cols_ptr         = output_mut_ptrs->data();
  void* args[]          = {&state_ptr, &cols_ptr};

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
