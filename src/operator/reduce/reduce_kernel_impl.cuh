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
#include <dbcompiler/utilities/helper.hpp>

#include <cstddef>
#include <cstdint>

#ifndef DBCOMPILER_REDUCE_WITH_FILTER
#error "DBCOMPILER_REDUCE_WITH_FILTER must be defined before including reduce_kernel_impl.cuh"
#endif

// TODO (2 versions -> 1 version): Revise or delete this whole DBCOMPILER_REDUCE_WITH_PRELOAD split
// (and the #else single-index branch below) once unified to dual-index.
// The TMA-preload accumulate kernel variant is isolated behind this flag so it links into its own
// LTO IR object (reduce_preload_kernel.cu.o) with a distinct fragment ABI. When unset, this header
// emits the original kernels verbatim, so the filtered/unfiltered objects and their (columns,
// row_idx) fragment ABI are completely unaffected.
#ifndef DBCOMPILER_REDUCE_WITH_PRELOAD
#define DBCOMPILER_REDUCE_WITH_PRELOAD 0
#endif

#if DBCOMPILER_REDUCE_WITH_PRELOAD && !DBCOMPILER_REDUCE_WITH_FILTER
#error "DBCOMPILER_REDUCE_WITH_PRELOAD requires DBCOMPILER_REDUCE_WITH_FILTER"
#endif

#if DBCOMPILER_REDUCE_WITH_PRELOAD

#include <dbcompiler/nvrtc/table.hpp>

// libcu++ wrappers for the TMA (cp.async.bulk) + mbarrier handshake. Pulled in only for the
// preload kernel variant so the filtered/unfiltered objects keep their lean include set.
#include <cuda/barrier>
#include <cuda/ptx>

#include <utility>
#endif

namespace dbcompiler {

/// User-defined aggregate fragments shared by every variant, resolved at device link time.
extern "C" __device__ void aggregate_init(void* aggregate);
extern "C" __device__ void aggregate_merge(void* dst, void const* src);
extern "C" __device__ void aggregate_extract(void const* state, void** output_columns);

#if DBCOMPILER_REDUCE_WITH_PRELOAD
// Preload variant: fragments are preload-aware and take two indices. They read preloaded columns
// from the shared memory tile buffer at `local_idx` and non-preloaded columns from global memory at
// `global_idx`; codegen picks the index per column based on whether it is staged.
extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            CompressionMetadata const* meta,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx,
                                            void* aggregate);
extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            CompressionMetadata const* meta,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx);
#else
// TODO (2 versions -> 1 version): Revise or delete this #else single-index fragment ABI once
// unified to dual-index.
extern "C" __device__ void aggregate_update(void const* const* columns,
                                            SizeType row_idx,
                                            void* aggregate);
#if DBCOMPILER_REDUCE_WITH_FILTER
/// User-defined predicate fragment for filter+aggregate fusion. The signature matches
/// filter_kernel.cu so the same source can be reused for FilterOperator.
extern "C" __device__ bool filter_predicate(void const* const* columns, SizeType row_idx);
#endif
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

#if DBCOMPILER_REDUCE_WITH_PRELOAD

/// Bytes one staged column contributes to this tile's bulk copy, padded to cp.async.bulk's 16B
/// granularity. Codec-independent: `bit_width` is the bits per stored value (the FOR packed width,
/// or `8 * elem_size` for an uncompressed column).
__device__ __forceinline__ unsigned preload_tile_bytes(unsigned bit_width, SizeType tile_num_rows)
{
  unsigned const col_bytes = static_cast<unsigned>(
    divide_round_up(static_cast<unsigned long long>(tile_num_rows) * bit_width, 8ull));
  return (col_bytes + 15u) & ~15u;
}

/// Stages this tile's preloaded column slices from global into the shared tile buffer: thread 0
/// issues one cp.async.bulk per staged column and registers the total transaction bytes on `bar`
/// (other threads just arrive), returning the token to wait on. The over-read stays inside the
/// >=256B-aligned source allocation and the tile buffer's +16B slack.
__device__ __forceinline__ cuda::barrier<cuda::thread_scope_block>::arrival_token stage_tile(
  cuda::barrier<cuda::thread_scope_block>& bar,
  std::byte* tile_buffer,
  ColumnLayout const& cols,
  SizeType num_cols,
  SizeType tile_start_row,
  SizeType tile_num_rows)
{
  if (threadIdx.x != 0) { return bar.arrive(); }

  // The barrier needs the total padded transaction bytes before any copy is issued.
  unsigned total_bytes = 0;
  for (SizeType col = 0; col < num_cols; ++col) {
    if (cols.shared_offset[4 * col] == column_layout_not_preloaded) { continue; }
    total_bytes += preload_tile_bytes(cols.comp_metadata[4 * col].bit_width, tile_num_rows);
  }
  cuda::barrier<cuda::thread_scope_block>::arrival_token token =
    cuda::device::barrier_arrive_tx(bar, 1, total_bytes);

  // Issue one bulk copy per staged column into its slot in the shared tile buffer.
  for (SizeType col = 0; col < num_cols; ++col) {
    if (cols.shared_offset[4 * col] == column_layout_not_preloaded) { continue; }
    unsigned const bit_width  = cols.comp_metadata[4 * col].bit_width;
    unsigned const bulk_bytes = preload_tile_bytes(bit_width, tile_num_rows);
    if (bulk_bytes == 0) { continue; }
    void const* src = static_cast<std::byte const*>(cols.buffer_ptr[4 * col]) +
                      static_cast<std::size_t>(tile_start_row) * bit_width / 8;
    cuda::ptx::cp_async_bulk(cuda::ptx::space_shared,
                             cuda::ptx::space_global,
                             tile_buffer + cols.shared_offset[4 * col],
                             src,
                             bulk_bytes,
                             cuda::device::barrier_native_handle(bar));
  }
  return token;
}

/// TMA-preload, codec-independent, tile-stride filtered accumulate kernel.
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
/// A column is preloaded iff `cols.shared_offset[4 * col] != column_layout_not_preloaded`; the host
/// sizes the matching tile-buffer reservation from `bit_width` and `tile_rows` (the two must
/// agree). `tile_rows` is the shared tile size (positive multiple of 128).
extern "C" __global__ void reduce_accumulate_kernel(__grid_constant__ const ColumnLayout cols,
                                                    SizeType num_cols,
                                                    SizeType num_rows,
                                                    SizeType tile_rows,
                                                    void* global_state,
                                                    SizeType agg_state_size)
{
  extern __shared__ __align__(16) std::byte shared_states[];  // agg slots, then tile buffers

  // Shared layout (must match ReduceOperator::launch_preload's smem_bytes): one aggregate slot per
  // thread (accumulated in place by the hot loop, then tree-reduced at block end), then a 16B-
  // aligned tile buffer per preloaded column. The mbarrier is the separate static __shared__ `bar`
  // below.
  std::size_t const tile_offset = reduce_internal::align_up(
    static_cast<std::size_t>(blockDim.x) * agg_state_size, std::size_t{16});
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

  SizeType const num_tiles = (num_rows + tile_rows - 1) / tile_rows;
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
      if (filter_predicate(&cols, cols.comp_metadata, tile_buffer, local_row, global_row)) {
        aggregate_update(&cols, cols.comp_metadata, tile_buffer, local_row, global_row, my_slot);
      }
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

// TODO (2 versions -> 1 version): Revise or delete the plain single-index kernel below once
// unified to dual-index.
#else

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

#endif  // DBCOMPILER_REDUCE_WITH_PRELOAD

}  // namespace dbcompiler
