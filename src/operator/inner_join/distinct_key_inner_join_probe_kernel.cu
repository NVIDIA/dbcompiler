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
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cub/block/block_scan.cuh>
#include <cuda/barrier>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dbcompiler {

// The probe-side hasher (probe == logical left) for keys. A preloaded column is read from the
// shared tile `shared_base` at `local_idx`. A non-preloaded column is read from global at
// `global_idx`.
extern "C" __device__ uint32_t row_hash_probe(ColumnLayout const* cols,
                                              void const* shared_base,
                                              SizeType local_idx,
                                              SizeType global_idx);
// Key equality AND any residual predicate, in logical (left, right) order. The left (probe) side
// uses the dual-index ABI. The right (build) side is described by a `ColumnLayout` and is read at
// the absolute build row (it is never preloaded). A row is included in the output iff this returns
// true.
extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols,
                                         void const* left_shared,
                                         SizeType left_local_idx,
                                         SizeType left_global_idx,
                                         ColumnLayout const* right_cols,
                                         SizeType right_row_idx);

/**
 * @brief Probe one left chunk against a right table with unique keys, TMA-preloading probe tiles.
 *
 * The build side is one concatenated table (built with chunk_idx 0) and read at the absolute build
 * row (never preloaded).
 *
 * The probe columns staged one tile at a time into a shared-memory tile buffer. For each probe
 * (left) row the kernel walks the hash table and breaks on the first matching build (right) row --
 * unique build keys guarantee at most one match -- recording the pair `(probe_row, build_row)` into
 * two parallel output arrays compacted by a BlockScan + one atomicAdd per block. Unmatched probe
 * rows are dropped. Output has at most `num_probe_rows` rows.
 *
 * The caller sizes the dynamic shared memory to the tile buffer bytes.
 *
 * @param[in]     probe_cols        Probe column layout (buffer bases, staged-tile offsets, codec).
 * @param[in]     num_probe_cols    Number of probe columns.
 * @param[in]     num_probe_rows    Number of probe rows.
 * @param[in]     tile_rows         Rows per staged tile (positive multiple of 128, >= block_size).
 * @param[in]     slots             Finalized hash table built over the concatenated right table.
 * @param[in]     capacity          Number of slots.
 * @param[in]     build_cols        ColumnLayout describing the concatenated build table's columns.
 * @param[out]    out_probe_indices Probe row index of each emitted pair (sized num_probe_rows).
 * @param[out]    out_build_indices Build row index of each emitted pair (sized num_probe_rows).
 * @param[in,out] out_count         Number of emitted pairs; must start at 0.
 * @param[in]     bloom_filter      Optional build-side Bloom filter word array.
 * @param[in]     bloom_num_words   Number of 32-bit words in `bloom_filter`.
 * @param[in]     preload_enabled   Nonzero stages probe tiles via TMA; zero takes the no-preload
 *                                  fast path (no barrier / stage_tile; all reads from global).
 */
extern "C" __global__ void distinct_key_inner_join_probe_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  SizeType num_probe_cols,
  SizeType num_probe_rows,
  SizeType tile_rows,
  hash_map::Slot const* slots,
  SizeType capacity,
  __grid_constant__ const ColumnLayout build_cols,
  SizeType* out_probe_indices,
  SizeType* out_build_indices,
  SizeType* out_count,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words,
  SizeType preload_enabled)
{
  extern __shared__ __align__(16)
    std::byte tile_buffer[];  // one 16B-aligned slice per staged column

  // cuda::barrier has a non-trivial constructor that nvcc flags in __shared__ memory; init it
  // explicitly so the skipped dynamic initialization is benign.
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;  // per-tile bulk-copy completion barrier
  using BlockScan = cub::BlockScan<SizeType, join_internal::block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ SizeType block_offset;
  // No-preload fast path: when nothing is staged, skip the TMA barrier entirely and read every
  // probe column from global. Only initialize the barrier when preloading.
  if (preload_enabled) {
    if (threadIdx.x == 0) {
      init(&bar, blockDim.x);
      // Order the generic-proxy barrier init before the async-proxy cp.async.bulk that consumes it.
      cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();
  }

  SizeType const num_tiles = divide_round_up(num_probe_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_probe_rows - tile_start_row);

    // Stage this tile's probe column slices into shared, then wait for the bulk copies to land.
    if (preload_enabled) {
      cuda::barrier<cuda::thread_scope_block>::arrival_token token =
        stage_tile(bar, tile_buffer, probe_cols, num_probe_cols, tile_start_row, tile_num_rows);
      bar.wait(std::move(token));
    }

    // Walk the tile in block_size-row chunks so the BlockScan compaction stays block-wide.
    for (SizeType chunk_start = 0; chunk_start < tile_num_rows; chunk_start += blockDim.x) {
      SizeType const local_idx  = chunk_start + threadIdx.x;
      SizeType const global_idx = tile_start_row + local_idx;

      bool matched               = false;
      SizeType matched_build_row = 0;
      if (local_idx < tile_num_rows) {
        uint32_t const hash = row_hash_probe(&probe_cols, tile_buffer, local_idx, global_idx);
        // A negative Bloom answer means this probe key cannot be in the build, so skip the walk.
        if (bloom_filter == nullptr || bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
          uint16_t const hash16 = static_cast<uint16_t>(hash);
          SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
          while (true) {
            hash_map::Slot const slot = slots[slot_idx];
            if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }  // empty slot: miss
            if (slot.hash_value == hash16 &&
                row_predicate(
                  &probe_cols, tile_buffer, local_idx, global_idx, &build_cols, slot.row_idx)) {
              matched           = true;
              matched_build_row = slot.row_idx;
              break;  // unique build keys: at most one match
            }
            slot_idx = (slot_idx + 1) % capacity;
          }
        }
      }

      SizeType thread_prefix;
      SizeType block_aggregate;
      BlockScan(scan_storage)
        .ExclusiveSum(static_cast<SizeType>(matched), thread_prefix, block_aggregate);

      if (threadIdx.x == 0) { block_offset = atomicAdd(out_count, block_aggregate); }
      __syncthreads();

      if (matched) {
        SizeType const output_idx     = block_offset + thread_prefix;
        out_probe_indices[output_idx] = global_idx;
        out_build_indices[output_idx] = matched_build_row;
      }
      __syncthreads();  // reuse scan_storage next chunk only after all threads read block_offset
    }
    // Only the preload path reuses the shared tile buffer across tiles; the no-preload fast path
    // never touches it, so it needs no tile-end barrier.
    if (preload_enabled) {
      __syncthreads();  // finish reading the tile buffer before the next tile reuses it
    }
  }
}

}  // namespace dbcompiler
