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

#pragma once

#include "reduce_config.hpp"

#include <dbcompiler/types.hpp>

#include <cstddef>

#ifndef DBCOMPILER_REDUCE_WITH_FILTER
#error "DBCOMPILER_REDUCE_WITH_FILTER must be defined before including reduce_kernel_impl.cuh"
#endif

namespace dbcompiler {

/// User-defined aggregate fragments, resolved at device link time.
extern "C" __device__ void aggregate_init(void* aggregate);
extern "C" __device__ void aggregate_update(void const* const* columns,
                                            SizeType row_idx,
                                            void* aggregate);
extern "C" __device__ void aggregate_merge(void* dst, void const* src);
extern "C" __device__ void aggregate_extract(void const* state, void** output_columns);

#if DBCOMPILER_REDUCE_WITH_FILTER
/// User-defined predicate fragment for filter+aggregate fusion. The signature matches
/// filter_kernel.cu so the same source can be reused for FilterOperator.
extern "C" __device__ bool filter_predicate(void const* const* columns, SizeType row_idx);
#endif

/// Initializes the device-resident global aggregate state. Called once at operator construction.
extern "C" __global__ void reduce_init_kernel(void* global_state)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) { aggregate_init(global_state); }
}

/// Extracts the accumulated state into the one-row output table. Launched with 1 thread.
extern "C" __global__ void reduce_extract_kernel(void const* global_state, void** output_columns)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) { aggregate_extract(global_state, output_columns); }
}

/// Folds rows from columns into global_state.
extern "C" __global__ void reduce_accumulate_kernel(void const* const* columns,
                                                    SizeType num_rows,
                                                    void* global_state,
                                                    SizeType agg_state_size)
{
  extern __shared__ std::byte shared_states[];  // num_agg_locations * agg_state_size bytes

  // Initialize all shared copies. Threads 0..num_agg_locations-1 each init one slot.
  for (SizeType loc = threadIdx.x; loc < reduce_internal::num_agg_locations; loc += blockDim.x) {
    aggregate_init(shared_states + loc * agg_state_size);
  }
  __syncthreads();

  // Each thread maps to one slot for the entire accumulate loop.
  SizeType const my_location = threadIdx.x % reduce_internal::num_agg_locations;
  std::byte* my_slot         = shared_states + my_location * agg_state_size;

  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
#if DBCOMPILER_REDUCE_WITH_FILTER
    if (filter_predicate(columns, row_idx)) { aggregate_update(columns, row_idx, my_slot); }
#else
    aggregate_update(columns, row_idx, my_slot);
#endif
  }
  __syncthreads();

  // Tree-reduce the num_agg_locations copies down to slot 0. Five iterations for M=32.
#pragma unroll
  for (SizeType stride = reduce_internal::num_agg_locations / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      aggregate_merge(shared_states + threadIdx.x * agg_state_size,
                      shared_states + (threadIdx.x + stride) * agg_state_size);
    }
    __syncthreads();
  }

  // One thread atomically merges this block's state into the global state.
  if (threadIdx.x == 0) { aggregate_merge(global_state, shared_states); }
}

}  // namespace dbcompiler
