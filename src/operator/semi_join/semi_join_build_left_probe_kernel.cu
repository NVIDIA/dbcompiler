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

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda/barrier>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dbcompiler {

// The probe-side hasher (here probe == logical right) for keys.
extern "C" __device__ uint32_t row_hash_probe(ColumnLayout const* cols,
                                              void const* shared_base,
                                              SizeType local_idx,
                                              SizeType global_idx);
// Key equality and residual predicate in physical (probe, build) order.
extern "C" __device__ uint32_t row_predicate(ColumnLayout const* probe_cols,
                                             void const* probe_shared,
                                             SizeType probe_local_idx,
                                             SizeType probe_global_idx,
                                             ColumnLayout const* build_cols,
                                             SizeType build_row_idx);

/**
 * @brief Probe one right chunk for left semi join with the hash table built on the left table.
 *
 * For each probe (right) row, walks the entire probe chain (does NOT break) and, for every matching
 * build (left) row, sets its byte in the shared mask. A later emit pass compacts the mask.
 * @param[in]     probe_cols          Column layout of the probe (right) chunk.
 * @param[in]     num_probe_rows      Number of probe rows.
 * @param[in]     tile_rows           Rows per staged probe tile.
 * @param[in]     slots               Finalized hash table built over the left table.
 * @param[in]     capacity            Number of slots.
 * @param[in]     build_chunk_layouts `build_chunk_layouts[i]` is the i-th build chunk's column
 *                                    layout, indexed by a slot's chunk_idx.
 * @param[in,out] chunk_mask_ptrs     Mask base pointers for all build chunks, indexed by a slot's
 *                                    chunk_idx. `chunk_mask_ptrs[c][r]` is build chunk c row r.
 * @param[in]     bloom_filter        Optional build-side Bloom filter word array.
 * @param[in]     bloom_num_words     Number of 32-bit words in `bloom_filter`.
 * @param[in]     preload_enabled     Nonzero stages probe tiles via TMA.
 */
extern "C" __global__ void semi_join_build_left_probe_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  SizeType num_probe_rows,
  SizeType tile_rows,
  hash_map::Slot const* slots,
  SizeType capacity,
  ColumnLayout const* build_chunk_layouts,
  uint8_t* const* chunk_mask_ptrs,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words,
  SizeType preload_enabled)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;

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

    for (SizeType local_idx = threadIdx.x; local_idx < tile_num_rows; local_idx += blockDim.x) {
      SizeType const global_idx = tile_start_row + local_idx;
      uint32_t const hash       = row_hash_probe(&probe_cols, tile_buffer, local_idx, global_idx);
      // A negative Bloom answer means this probe key cannot be in the build, so skip the walk.
      if (bloom_filter != nullptr && !bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
        continue;
      }
      uint16_t const hash16 = static_cast<uint16_t>(hash);
      SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
      while (true) {
        hash_map::Slot const slot = slots[slot_idx];
        if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }  // empty slot: end of chain
        if (slot.hash_value == hash16) {
          ColumnLayout const* build_cols = &build_chunk_layouts[slot.chunk_idx];
          if (row_predicate(
                &probe_cols, tile_buffer, local_idx, global_idx, build_cols, slot.row_idx)) {
            chunk_mask_ptrs[slot.chunk_idx][slot.row_idx] = 1;
          }
        }
        slot_idx = (slot_idx + 1) % capacity;
      }
    }
    if (preload_enabled) {
      __syncthreads();  // finish reading the tile buffer before the next tile reuses it
    }
  }
}

}  // namespace dbcompiler
