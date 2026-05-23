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
#include <dbcompiler/utilities/helper.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

/// Trivial "admit every row" filter. The reduce accumulate kernel now invokes
/// filter_predicate per row (see reduce_kernel.cu), so every container must contribute
/// a definition. The ctors that do not take a user-provided filter inject this stub;
/// nvJitLink + LTO inline the `return true` body into the kernel and DCE the resulting
/// `if (true)`, so the unfiltered runtime cost matches the pre-fusion implementation.
constexpr char const* match_all_predicate_source = R"(
extern "C" __device__ bool filter_predicate(void const* const*, unsigned int) {
  return true;
}
)";

NvrtcSource make_match_all_filter_source()
{ return NvrtcSource{match_all_predicate_source, "match_all_predicate.cu"}; }

}  // namespace

ReduceCodeContainer::ReduceCodeContainer(NvrtcSource init_source,
                                         NvrtcSource update_source,
                                         NvrtcSource merge_source,
                                         NvrtcSource extract_source)
  : ltoir_module_{{std::move(init_source),
                   std::move(update_source),
                   std::move(merge_source),
                   std::move(extract_source),
                   make_match_all_filter_source()},
                  {},
                  {KernelObject{REDUCE_KERNEL_LTOIR_PATH, "reduce_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

ReduceCodeContainer::ReduceCodeContainer(NvvmSource source)
  : ltoir_module_{{make_match_all_filter_source()},
                  {std::move(source)},
                  {KernelObject{REDUCE_KERNEL_LTOIR_PATH, "reduce_kernel"}}},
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
                  {KernelObject{REDUCE_KERNEL_LTOIR_PATH, "reduce_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

ReduceCodeContainer::ReduceCodeContainer(NvvmSource agg_source, NvvmSource filter_source)
  : ltoir_module_{{},
                  {std::move(agg_source), std::move(filter_source)},
                  {KernelObject{REDUCE_KERNEL_LTOIR_PATH, "reduce_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

JitTimings const& ReduceCodeContainer::jit_timings() const { return ltoir_module_.jit_timings(); }

CUfunction ReduceCodeContainer::init_kernel() const { return init_kernel_; }
CUfunction ReduceCodeContainer::accumulate_kernel() const { return accumulate_kernel_; }
CUfunction ReduceCodeContainer::extract_kernel() const { return extract_kernel_; }

ReduceOperator::ReduceOperator(ReduceCodeContainer const* code,
                               SizeType agg_state_size,
                               std::vector<DataType> output_column_types,
                               rmm::cuda_stream_view stream,
                               rmm::device_async_resource_ref mr)
  : code_{code},
    agg_state_size_{agg_state_size},
    output_column_types_{std::move(output_column_types)},
    global_state_{static_cast<std::size_t>(agg_state_size_), stream, mr}
{
  DBCOMPILER_EXPECTS(agg_state_size_ > 0, "ReduceOperator: agg_state_size must be positive");
  DBCOMPILER_EXPECTS(
    static_cast<std::size_t>(reduce_internal::num_agg_locations) * agg_state_size_ <=
      static_cast<std::size_t>(reduce_internal::max_shared_bytes),
    "ReduceOperator: 32 * agg_state_size exceeds the shared-memory safety limit");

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
                                      rmm::device_async_resource_ref /* mr */)
{
  DBCOMPILER_EXPECTS(!finalized_, "ReduceOperator::execute called after finalize()");
  output = nullptr;
  if (input == nullptr || input->num_rows() == 0) { return OperatorState::finished; }

  SizeType const num_rows       = input->num_rows();
  auto const device_column_ptrs = input->column_device_ptrs(stream);

  SizeType const grid_size        = std::min(divide_round_up(num_rows, reduce_internal::block_size),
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

std::unique_ptr<Table> ReduceOperator::finalize(rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(!finalized_, "ReduceOperator::finalize already called");

  // Allocate the one-row owning output table.
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(output_column_types_.size());
  for (auto const type : output_column_types_) {
    columns.push_back(Column::create_fixed_width_column(type, SizeType{1}, stream, mr));
  }
  auto output_table    = std::make_unique<Table>(SizeType{1}, std::move(columns));
  auto output_mut_ptrs = output_table->mutable_column_device_ptrs(stream);

  void const* state_ptr = global_state_.data();
  auto cols_ptr         = output_mut_ptrs->data();
  void* args[]          = {&state_ptr, &cols_ptr};

  DBCOMPILER_CU_TRY(
    cuLaunchKernel(code_->extract_kernel(), 1, 1, 1, 1, 1, 1, 0, stream.value(), args, nullptr));
  stream.synchronize();

  finalized_ = true;
  return output_table;
}

}  // namespace dbcompiler
