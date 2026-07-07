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

#include "../tma_preload.cuh"
#include "filter_config.hpp"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda/barrier>
#include <cuda/ptx>

#include <cstddef>
#include <utility>

namespace dbcompiler {

/// Predicate to be linked at device link time.
extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx);

constexpr unsigned warp_full_mask = 0xFFFFFFFFu;

/// Flushes this warp's staged row indices to the global output buffer.
///
/// Lane 0 reserves a contiguous output range for `flush_count` entries, then
/// all lanes cooperatively copy the warp-local staged indices into that range.
__device__ __forceinline__ void flush_buffered_indices(SizeType const* buffered_indices,
                                                       SizeType flush_count,
                                                       int lane_idx,
                                                       SizeType* out_indices,
                                                       SizeType* out_count)
{
  SizeType flush_global_offset = 0;
  if ((lane_idx == 0) && (flush_count > 0)) {
    flush_global_offset = atomicAdd(out_count, flush_count);
  }
  flush_global_offset = __shfl_sync(warp_full_mask, flush_global_offset, 0);

  for (SizeType buffered_idx = lane_idx; buffered_idx < flush_count;
       buffered_idx += filter_internal::warp_size) {
    out_indices[flush_global_offset + buffered_idx] = buffered_indices[buffered_idx];
  }
}

extern "C" __global__ void filter_kernel(__grid_constant__ const ColumnLayout cols,
                                         SizeType num_cols,
                                         SizeType num_rows,
                                         SizeType tile_rows,
                                         SizeType* out_indices,
                                         SizeType* out_count)
{
  int const lane_idx = threadIdx.x % filter_internal::warp_size;
  int const warp_idx = threadIdx.x / filter_internal::warp_size;
  // Warp-private staging area for passing row indices.
  // Buffering in shared memory lets each warp reserve global output space once per batch (single
  // atomicAdd) instead of once per passing row. This lowers atomic contention and writes indices in
  // coalesced chunks.
  __shared__ SizeType buffered_indices[filter_internal::warps_per_block]
                                      [filter_internal::shared_output_buffer_size_per_warp];
  // Number of valid entries currently staged in this warp's shared slice.
  SizeType buffered_count = 0;

  // Dynamic shared memory holding the TMA-preloaded buffers.
  extern __shared__ __align__(16) std::byte tile_buffer[];

  // cuda::barrier has a non-trivial constructor, which nvcc flags in __shared__ memory
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;  // per-tile bulk-copy completion barrier
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
    // Order the generic-proxy barrier init before the async-proxy cp.async.bulk that consumes it.
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }
  __syncthreads();

  // Each block processes a contiguous run of tiles so that a warp's flushed index runs come from
  // adjacent row ranges. This improves spatial locality of the output position list compared to a
  // grid-stride loop, and therefore the performance of subsequent operators consuming the output.
  SizeType const num_tiles       = divide_round_up(num_rows, tile_rows);
  SizeType const tiles_per_block = divide_round_up(num_tiles, gridDim.x);
  SizeType const tile_begin      = blockIdx.x * tiles_per_block;
  SizeType const tile_end        = min(tile_begin + tiles_per_block, num_tiles);
  for (SizeType tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);

    // Stage this tile's buffer slices into shared memory, then wait for the bulk copies to land.
    cuda::barrier<cuda::thread_scope_block>::arrival_token token =
      stage_tile(bar, tile_buffer, cols, num_cols, tile_start_row, tile_num_rows);
    bar.wait(std::move(token));

    // Each warp processes a contiguous chunk of the tile (rather than block-size-strided rows) to
    // improve the spatial locality of its staged output indices. The chunk bounds are warp-uniform,
    // keeping every lane in the ballot.
    SizeType const rows_per_warp = divide_round_up(tile_num_rows, filter_internal::warps_per_block);
    SizeType const warp_chunk_begin = warp_idx * rows_per_warp;
    SizeType const warp_chunk_end   = min(warp_chunk_begin + rows_per_warp, tile_num_rows);
    for (SizeType warp_base_row = warp_chunk_begin; warp_base_row < warp_chunk_end;
         warp_base_row += filter_internal::warp_size) {
      SizeType const local_row  = warp_base_row + lane_idx;
      SizeType const global_row = tile_start_row + local_row;
      bool const passed =
        (local_row < warp_chunk_end) && filter_predicate(&cols, tile_buffer, local_row, global_row);

      // Warp-level ballot to compute prefix and aggregate of passing rows.
      unsigned const ballot         = __ballot_sync(warp_full_mask, passed);
      SizeType const warp_aggregate = __popc(ballot);
      SizeType const warp_prefix    = __popc(ballot & ((1u << lane_idx) - 1));

      // If appending this iteration would overflow the warp-local buffer, flush
      // staged rows first, then restart this iteration at offset 0.
      auto const should_flush =
        buffered_count + warp_aggregate > filter_internal::shared_output_buffer_size_per_warp;
      auto const flush_count      = should_flush ? buffered_count : 0;
      auto const iteration_offset = should_flush ? 0 : buffered_count;

      flush_buffered_indices(
        buffered_indices[warp_idx], flush_count, lane_idx, out_indices, out_count);
      buffered_count = iteration_offset + warp_aggregate;
      __syncwarp();

      // Scatter passing global row indices into shared memory.
      if (passed) {
        auto const buffer_idx                  = iteration_offset + warp_prefix;
        buffered_indices[warp_idx][buffer_idx] = global_row;
      }
      __syncwarp();
    }
    __syncthreads();  // finish reading the tile buffer before the next tile reuses it
  }

  // Drain any rows still staged in this warp-local buffer.
  auto const flush_count = buffered_count;
  flush_buffered_indices(buffered_indices[warp_idx], flush_count, lane_idx, out_indices, out_count);
}

}  // namespace dbcompiler
