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

#include "sort_config.hpp"

#include <dbcompiler/types.hpp>

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

namespace dbcompiler {

/// Less-than comparator to be linked at device link time.
extern "C" __device__ bool sort_less(void const* const* columns,
                                     SizeType lhs_row_idx,
                                     SizeType rhs_row_idx);

namespace sort_internal {

/// Wraps `sort_less` with a padding guard. 
__device__ __forceinline__ bool padded_less(void const* const* columns,
                                            SizeType num_rows,
                                            SizeType lhs,
                                            SizeType rhs)
{
  if (lhs >= num_rows) { return false; }
  if (rhs >= num_rows) { return true; }
  return sort_less(columns, lhs, rhs);
}

}  // namespace sort_internal

/// Cluster-cooperative bitonic sort. Sorts `in[0..pad_n_rows)` and writes the result into
/// either `in` or `out` depending on the parity of the number of swap phases.
///
extern "C" __global__ __launch_bounds__(sort_internal::block_size, 1)
void sort_kernel(void const* const* columns,
                 SizeType num_rows,
                 SizeType pad_n_rows,
                 SizeType* in,
                 SizeType* out,
                 int chunk_size,
                 int cluster_dim)
{
  cg::grid_group grid       = cg::this_grid();
  cg::cluster_group cluster = cg::this_cluster();
  cg::thread_block block    = cg::this_thread_block();

  SizeType* cur   = in;
  SizeType* other = out;

  int const lane_idx = threadIdx.x % 32;
  int const warp_idx = threadIdx.x / 32;

  // Walk the contiguous elements this warp owns.
  SizeType const base =
    (blockIdx.x * sort_internal::warps_per_block + warp_idx) * (chunk_size / sort_internal::warps_per_block);
  SizeType const bound = base + (chunk_size / sort_internal::warps_per_block);

  auto sorter_block =
    [&](bool is_shuffle, SizeType t, SizeType w, SizeType* cur_, SizeType v, SizeType i) {
      SizeType v1 = is_shuffle ? v : cur_[i];
      SizeType v2 = is_shuffle ? __shfl_xor_sync(0xffffffff, v, w) : cur_[i ^ w];

      bool sort_parity = (i & (t << 1)) != 0;
      bool is_left     = (i & w) == 0;

      bool v1_lt_v2 = sort_internal::padded_less(columns, num_rows, v1, v2);
      if (sort_parity ^ is_left ^ v1_lt_v2) {
        return v2;
      } else {
        return v1;
      }
    };

  auto next_exceeds = [&](SizeType t, SizeType w, SizeType thr) {
    bool next_w_iter_exceeds = w >= thr;
    bool next_t_iter_exceeds = w == 1 && (2 * t >= thr);
    return next_w_iter_exceeds || next_t_iter_exceeds;
  };

  auto do_sync = [&](SizeType t, SizeType w) {
    if (w < 1) { __builtin_unreachable(); }

    if (next_exceeds(t, w, static_cast<SizeType>(chunk_size) * cluster_dim)) {
      grid.sync();
    } else if (next_exceeds(t, w, static_cast<SizeType>(chunk_size))) {
      cluster.sync();
    } else if (next_exceeds(t, w, 32)) {
      block.sync();
    }
  };

  for (SizeType t = 1; t < pad_n_rows; t <<= 1) {
    SizeType w;
    for (w = t; w >= 32; w >>= 1) {
#pragma unroll 8
      for (SizeType i = base + lane_idx; i < bound; i += 32) {
        other[i] = sorter_block(false, t, w, cur, 0, i);
      }
      do_sync(t, w);
      SizeType* tmp = cur;
      cur           = other;
      other         = tmp;
    }

    // Interchange loops to expose warp shuffle (w in {16, 8, 4, 2, 1}).
#pragma unroll 8
    for (SizeType i = base + lane_idx; i < bound; i += 32) {
      SizeType v = cur[i];
      switch (w) {
        case 16: v = sorter_block(true, t, 16, cur, v, i);
        case 8: v = sorter_block(true, t, 8, cur, v, i);
        case 4: v = sorter_block(true, t, 4, cur, v, i);
        case 2: v = sorter_block(true, t, 2, cur, v, i);
        case 1: v = sorter_block(true, t, 1, cur, v, i);
        default: break;
      }
      cur[i] = v;
    }
    do_sync(t, 1);
  }
}

}  // namespace dbcompiler
