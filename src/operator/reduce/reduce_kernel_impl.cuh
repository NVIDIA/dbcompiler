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

#include "../tma_preload.cuh"
#include "reduce_config.hpp"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

// libcu++ wrappers for the TMA (cp.async.bulk) + mbarrier handshake the tile-staging loop uses.
#include <cuda/barrier>
#include <cuda/ptx>

#include <cstddef>
#include <cstdint>
#include <utility>

// Two variants of the reduce accumulate kernel are compiled: one with a filter predicate fused in,
// and one without. The two are linked into separate LTO IR objects but share this implementation.
#ifndef DBCOMPILER_REDUCE_WITH_FILTER
#error "DBCOMPILER_REDUCE_WITH_FILTER must be defined before including reduce_kernel_impl.cuh"
#endif

namespace dbcompiler {

/// User-defined aggregate fragments resolved at device link time.
extern "C" __device__ void aggregate_init(void* aggregate);
extern "C" __device__ void aggregate_merge(void* dst, void const* src);
extern "C" __device__ void aggregate_extract(void const* state, void** output_columns);
extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx,
                                            void* aggregate);
#if DBCOMPILER_REDUCE_WITH_FILTER
extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx);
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

/// TMA-staged, codec-independent accumulate kernel.
///
/// Grid-stride over `tile_rows`-row tiles: the lead thread bulk-copies each preloaded column's
/// slice into its shared tile buffer, then all threads fold the rows -- preloaded columns at the
/// tile-local row, others at the global row.
///
/// The `__grid_constant__` descriptor ensures that the `cols` (buffer bases, staged-tile offsets,
/// and per-column compression metadata) is located in the constant bank to mitigate LSU-pipe
/// utilization. The kernel itself is codec-independent. It stages `bit_width` bits per value and
/// never decodes; the JIT fragments do the codec-specific decode.
///
/// A buffer is preloaded iff its slot's `cols.shared_offset != column_layout_not_preloaded`; the
/// host sizes the matching tile-buffer reservation from `bit_width` and `tile_rows` (the two must
/// agree). `tile_rows` is the shared tile size (positive multiple of 128).
extern "C" __global__ void reduce_accumulate_kernel(__grid_constant__ const ColumnLayout cols,
                                                    SizeType num_cols,
                                                    SizeType num_rows,
                                                    SizeType tile_rows,
                                                    void* global_state,
                                                    SizeType agg_state_size)
{
  extern __shared__ __align__(16) std::byte shared_states[];  // agg slots, then tile buffers

  // Shared layout (must match ReduceOperator::launch's smem_bytes): one aggregate slot per thread
  // (accumulated in place by the hot loop, then tree-reduced at block end), then a 16B-aligned tile
  // buffer per preloaded column. The mbarrier is the separate static __shared__ `bar` below.
  std::size_t const tile_offset =
    align_up(static_cast<std::size_t>(blockDim.x) * agg_state_size, std::size_t{16});
  std::byte* const tile_buffer = shared_states + tile_offset;

  // cuda::barrier has a non-trivial constructor, which nvcc flags in __shared__ memory. We init it
  // explicitly here, so the (skipped) dynamic initialization is benign.
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;  // per-tile bulk-copy completion barrier
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
    // Order the generic-proxy barrier init before the async-proxy cp.async.bulk that consumes it.
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }
  __syncthreads();

  // Each thread accumulates into its own shared slot (one per thread, so the per-row update is a
  // plain add -- no atomics and no contention), reused by the end-of-block tree reduction below. A
  // private stack accumulator would instead spill to local memory under the fragment's `void*` ABI
  // (its address escapes to the LTO-inlined fragment), which the hot fold loop pays for; the shared
  // slot keeps the accumulator off local memory.
  std::byte* const my_slot = shared_states + static_cast<std::size_t>(threadIdx.x) * agg_state_size;
  aggregate_init(my_slot);

  SizeType const num_tiles = divide_round_up(num_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);

    // Stage this tile's column slices into shared, then wait for the bulk copies to land.
    cuda::barrier<cuda::thread_scope_block>::arrival_token token =
      stage_tile(bar, tile_buffer, cols, num_cols, tile_start_row, tile_num_rows);
    bar.wait(std::move(token));

    // Fold this tile's rows: preloaded columns read at the tile-local row; non-preloaded columns at
    // the global row (dense, or compressed whole-column decoded at `global_idx`).
    for (SizeType local_row = threadIdx.x; local_row < tile_num_rows; local_row += blockDim.x) {
      SizeType const global_row = tile_start_row + local_row;
#if DBCOMPILER_REDUCE_WITH_FILTER
      if (filter_predicate(&cols, tile_buffer, local_row, global_row)) {
        aggregate_update(&cols, tile_buffer, local_row, global_row, my_slot);
      }
#else
      aggregate_update(&cols, tile_buffer, local_row, global_row, my_slot);
#endif
    }
    __syncthreads();  // finish reading the tile buffer before the next tile reuses it
  }

  // Tree-reduce the per-thread shared slots down to slot 0 (blockDim is a power of two), then one
  // thread merges slot 0 into the global state.
  __syncthreads();
  for (SizeType stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      aggregate_merge(shared_states + threadIdx.x * agg_state_size,
                      shared_states + (threadIdx.x + stride) * agg_state_size);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) { aggregate_merge(global_state, shared_states); }
}

}  // namespace dbcompiler
