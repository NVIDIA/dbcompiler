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

#include "../join_common/join_config.hpp"
#include "../tma_preload.cuh"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cub/block/block_scan.cuh>
#include <cuda/barrier>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dbcompiler {

// The singleton join's predicate in physical (probe, build) order. The build side is the one right
// row, so the kernel always passes build row 0.
extern "C" __device__ uint32_t row_predicate(ColumnLayout const* probe_cols,
                                             void const* probe_shared,
                                             SizeType probe_local_idx,
                                             SizeType probe_global_idx,
                                             ColumnLayout const* build_cols,
                                             SizeType build_row_idx);

/**
 * @brief Keeps the probe (left) rows whose predicate holds against the single build (right) row.
 *
 * Every probe row calls `row_predicate` once, and the indices of the rows that pass are compacted
 * into `out_indices` via a BlockScan + one atomicAdd per chunk. Output has at most `num_probe_rows`
 * entries. This is the shape of a filter kernel whose predicate can also read a second, one-row
 * table. But it doesn't use the shared-memory bounce buffer for indices.
 *
 * @param[in]     probe_cols      Column layout of the probe (left) chunk.
 * @param[in]     num_probe_rows  Number of probe rows.
 * @param[in]     tile_rows       Rows per staged probe tile.
 * @param[in]     build_cols      Column layout of the one-row build (right) table.
 * @param[out]    out_indices     Compacted passing probe row indices.
 * @param[in,out] out_count       Number of passing probe rows; must start at 0.
 * @param[in]     preload_enabled Nonzero stages probe tiles via TMA.
 */
extern "C" __global__ void singleton_join_probe_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  SizeType num_probe_rows,
  SizeType tile_rows,
  __grid_constant__ const ColumnLayout build_cols,
  SizeType* out_indices,
  SizeType* out_count,
  SizeType preload_enabled)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  using BlockScan = cub::BlockScan<SizeType, join_internal::block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ SizeType block_offset;

  if (preload_enabled) {
    if (threadIdx.x == 0) {
      init(&bar, blockDim.x);
      cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();
  }

  SizeType const num_tiles = divide_round_up(num_probe_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_probe_rows - tile_start_row);
    if (preload_enabled) {
      cuda::barrier<cuda::thread_scope_block>::arrival_token token =
        stage_tile(bar, tile_buffer, probe_cols, tile_start_row, tile_num_rows);
      bar.wait(std::move(token));
    }

    // The chunk start advances uniformly across the block, so every thread makes the same number
    // of collective BlockScan calls.
    for (SizeType chunk_start = 0; chunk_start < tile_num_rows; chunk_start += blockDim.x) {
      SizeType const local_idx  = chunk_start + threadIdx.x;
      SizeType const global_idx = tile_start_row + local_idx;

      bool matched = false;
      if (local_idx < tile_num_rows) {
        matched = row_predicate(&probe_cols,
                                tile_buffer,
                                local_idx,
                                global_idx,
                                &build_cols,
                                /*build_row_idx=*/0) != 0;
      }

      SizeType thread_prefix;
      SizeType block_aggregate;
      BlockScan(scan_storage)
        .ExclusiveSum(static_cast<SizeType>(matched), thread_prefix, block_aggregate);

      if (threadIdx.x == 0) { block_offset = atomicAdd(out_count, block_aggregate); }
      __syncthreads();

      if (matched) { out_indices[block_offset + thread_prefix] = global_idx; }
      __syncthreads();
    }
  }
}

}  // namespace dbcompiler
