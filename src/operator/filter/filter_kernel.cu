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

#include "filter_config.hpp"

#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

namespace dbcompiler {

/// Predicate to be linked at device link time.
extern "C" __device__ bool filter_predicate(void const* const* columns, SizeType row_idx);

constexpr unsigned warp_full_mask = 0xFFFFFFFFu;

/// Flushes this warp's staged row indices to the global output buffer.
///
/// Lane 0 reserves a contiguous output range for @p flush_count entries, then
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

extern "C" __global__ void filter_kernel(void const* const* columns,
                                         SizeType num_rows,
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

  // Each warp processes a contiguous chunk of the input so that successive iterations touch
  // adjacent cache lines. This improves spatial locality for the output indices compared to a
  // grid-stride loop, and therefore the performance of subsequent operators consuming the output.
  SizeType const global_warp_idx = blockIdx.x * filter_internal::warps_per_block + warp_idx;
  SizeType const total_warps     = gridDim.x * filter_internal::warps_per_block;
  SizeType const rows_per_warp   = divide_round_up(num_rows, total_warps);
  SizeType const chunk_start     = global_warp_idx * rows_per_warp;
  SizeType const chunk_end       = min(chunk_start + rows_per_warp, num_rows);

  for (SizeType warp_base_row_idx = chunk_start; warp_base_row_idx < chunk_end;
       warp_base_row_idx += filter_internal::warp_size) {
    SizeType const row_idx = warp_base_row_idx + lane_idx;
    bool const passed      = (row_idx < chunk_end) && filter_predicate(columns, row_idx);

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

    // Scatter passing indices into shared memory.
    if (passed) {
      auto const buffer_idx                  = iteration_offset + warp_prefix;
      buffered_indices[warp_idx][buffer_idx] = row_idx;
    }
    __syncwarp();
  }

  // Drain any rows still staged in this warp-local buffer.
  auto const flush_count = buffered_count;
  flush_buffered_indices(buffered_indices[warp_idx], flush_count, lane_idx, out_indices, out_count);
}

}  // namespace dbcompiler
