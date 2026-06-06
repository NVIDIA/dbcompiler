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
// from the shared tile buffer at `local_idx` and non-preloaded columns from global memory at
// `global_idx`; codegen picks the index per column based on whether it is staged.
extern "C" __device__ void aggregate_update(void const* const* columns,
                                            SizeType local_idx,
                                            SizeType global_idx,
                                            void* aggregate);
extern "C" __device__ bool filter_predicate(void const* const* columns,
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

/// TMA-preload filtered accumulate kernel.
///
/// Advances over the input in `tile_rows`-row tiles with grid-stride scheduling. A per-CTA
/// interleaved `columns[]` view is built once up front: preloaded columns point at their shared
/// tile buffer, the rest at global memory. Each tile's lead thread then bulk-copies every
/// preloaded column (`preload_elem_bytes[col] != 0`) into its tile buffer via cp.async.bulk, and
/// all threads fold the tile's rows -- reading preloaded columns at the tile-local row and the
/// rest at the global row.
extern "C" __global__ void reduce_accumulate_kernel(void const* const* columns,
                                                    unsigned char const* preload_elem_bytes,
                                                    SizeType num_cols,
                                                    SizeType num_rows,
                                                    void* global_state,
                                                    SizeType agg_state_size)
{
  extern __shared__ __align__(16) std::byte shared_states[];  // agg slots, tile buffers, view

  // Initialize all shared copies. Threads 0..num_agg_locations-1 each init one slot.
  for (SizeType loc = threadIdx.x; loc < reduce_internal::num_agg_locations; loc += blockDim.x) {
    aggregate_init(shared_states + loc * agg_state_size);
  }

  // TMA scratch carved out right after the aggregate slots (must match ReduceOperator::execute's
  // smem_bytes computation): one 16B-aligned tile buffer per preloaded column, then the per-CTA
  // interleaved 4*num_cols pointer view rebuilt each tile. The mbarrier is the separate static
  // __shared__ `bar` object below, not carved from here.
  std::size_t offset = reduce_internal::align_up(
    static_cast<std::size_t>(reduce_internal::num_agg_locations) * agg_state_size, std::size_t{16});
  std::byte* const tile_buffer = shared_states + offset;
  for (SizeType col = 0; col < num_cols; ++col) {
    offset += static_cast<std::size_t>(preload_elem_bytes[col]) * reduce_internal::tile_rows;
  }
  offset                         = reduce_internal::align_up(offset, std::size_t{8});
  void const** const column_view = reinterpret_cast<void const**>(shared_states + offset);

  // cuda::barrier has a non-trivial constructor, which nvcc flags in __shared__ memory. We init it
  // explicitly here, so the (skipped) dynamic initialization is benign.
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;  // per-tile bulk-copy completion barrier
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
    // Order the generic-proxy barrier init before the async-proxy cp.async.bulk that consumes it.
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);

    // Build the per-CTA column view once: the tile buffer is single-buffered, so a preloaded
    // column always resolves to the same shared address (read at local_row), the rest to global.
    std::byte* base = tile_buffer;
    for (SizeType col = 0; col < num_cols; ++col) {
      unsigned const elem = preload_elem_bytes[col];
      if (elem != 0) {
        column_view[4 * col + 0] = base;
        column_view[4 * col + 3] = nullptr;
        base += static_cast<std::size_t>(elem) * reduce_internal::tile_rows;
      } else {
        column_view[4 * col + 0] = columns[4 * col + 0];
        column_view[4 * col + 3] = columns[4 * col + 3];
      }
      column_view[4 * col + 1] = nullptr;  // varlen / pos_list unused in scope A
      column_view[4 * col + 2] = nullptr;
    }
  }
  __syncthreads();

  // Each thread maps to one slot for the entire accumulate loop.
  SizeType const my_location = threadIdx.x % reduce_internal::num_agg_locations;
  std::byte* my_slot         = shared_states + my_location * agg_state_size;

  // Accumulate loop. The only structural difference from the plain kernel: instead of a grid-stride
  // row loop, it strides in tile_rows-row TMA tiles, bulk-copying each preloaded column into its
  // tile buffer before folding the tile's rows. Everything around this loop matches the plain
  // kernel.
  SizeType const num_tiles =
    (num_rows + reduce_internal::tile_rows - 1) / reduce_internal::tile_rows;

  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * reduce_internal::tile_rows;
    SizeType const tile_end_row   = min(tile_start_row + reduce_internal::tile_rows, num_rows);
    SizeType const tile_num_rows  = tile_end_row - tile_start_row;

    // Thread 0 TMA-loads this tile's preloaded columns into the tile buffer; all threads meet at
    // the barrier. The copy byte count is rounded *up* to cp.async.bulk's 16B granularity. On a
    // ragged final tile this over-reads < 16B past a column's end, which is safe: device
    // allocations are >= 256B aligned, so the over-read stays within the column's allocation, and
    // the extra bytes land in tile-buffer slots past tile_num_rows that the fold loop never reads.
    cuda::barrier<cuda::thread_scope_block>::arrival_token token;
    if (threadIdx.x == 0) {
      unsigned total_bytes = 0;
      for (SizeType col = 0; col < num_cols; ++col) {
        unsigned const col_bytes = static_cast<unsigned>(tile_num_rows) * preload_elem_bytes[col];
        total_bytes += (col_bytes + 15u) & ~15u;
      }
      token          = cuda::device::barrier_arrive_tx(bar, 1, total_bytes);
      std::byte* dst = tile_buffer;
      for (SizeType col = 0; col < num_cols; ++col) {
        unsigned const elem       = preload_elem_bytes[col];
        unsigned const bulk_bytes = (static_cast<unsigned>(tile_num_rows) * elem + 15u) & ~15u;
        if (bulk_bytes != 0) {
          std::byte const* src = static_cast<std::byte const*>(columns[4 * col]) +
                                 static_cast<std::size_t>(tile_start_row) * elem;
          cuda::ptx::cp_async_bulk(cuda::ptx::space_shared,
                                   cuda::ptx::space_global,
                                   dst,
                                   src,
                                   bulk_bytes,
                                   cuda::device::barrier_native_handle(bar));
        }
        dst += static_cast<std::size_t>(elem) * reduce_internal::tile_rows;
      }
    } else {
      token = bar.arrive();
    }
    bar.wait(std::move(token));

    // Filter and fold this tile's rows: preloaded columns are read at local_row, the rest (e.g. the
    // aggregate's payload column) at global_row.
    for (SizeType local_row = threadIdx.x; local_row < tile_num_rows; local_row += blockDim.x) {
      SizeType const global_row = tile_start_row + local_row;
      if (filter_predicate(column_view, local_row, global_row)) {
        aggregate_update(column_view, local_row, global_row, my_slot);
      }
    }
    __syncthreads();  // finish reading the tile buffer before the next tile reuses it
  }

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
