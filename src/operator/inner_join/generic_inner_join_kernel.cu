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

#include <cub/block/block_reduce.cuh>
#include <cuda/barrier>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dbcompiler {

// The probe-side hasher (here probe == logical left) for keys.
extern "C" __device__ uint32_t row_hash_probe(ColumnLayout const* cols,
                                              void const* shared_base,
                                              SizeType local_idx,
                                              SizeType global_idx);
// Key equality AND any residual predicate, in logical (left, right) order. A probe/build pair is
// emitted if and only if this function returns nonzero.
extern "C" __device__ uint32_t row_predicate(ColumnLayout const* left_cols,
                                             void const* left_shared,
                                             SizeType left_local_idx,
                                             SizeType left_global_idx,
                                             ColumnLayout const* right_cols,
                                             SizeType right_row_idx);

/**
 * @brief Walks the multimap for one probe row, shared by both probe passes.
 *
 * In the count pass `out_probe_indices` must be null. The walk only counts matches and returns the
 * count, where `block_cursor` and the output arrays are untouched.
 * In the emit pass it claims each match's output slot via an `atomicAdd` on the block-shared
 * `block_cursor` and writes the `(probe_row, build_row)` pair; the return value is then unused.
 * The build is one concatenated table, so every match is read through the single `build_cols`
 * array (slot chunk_idx is always 0).
 */
__device__ __forceinline__ SizeType walk_probe_row(ColumnLayout const* probe_cols,
                                                   void const* shared_base,
                                                   SizeType local_idx,
                                                   SizeType global_idx,
                                                   hash_map::Slot const* slots,
                                                   SizeType capacity,
                                                   ColumnLayout const* build_cols,
                                                   uint32_t const* bloom_filter,
                                                   SizeType bloom_num_words,
                                                   SizeType* block_cursor,
                                                   SizeType* out_probe_indices,
                                                   SizeType* out_build_indices)
{
  uint32_t const hash = row_hash_probe(probe_cols, shared_base, local_idx, global_idx);
  // A negative Bloom answer means this probe key cannot be in the build, so skip the walk entirely.
  if (bloom_filter != nullptr && !bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
    return 0;
  }
  // Starting at `slot_idx` it scans forward over the open-addressed table, applies the cheap
  // low-16-bit `hash_value` pre-filter and then `row_predicate` to every occupied slot, and stops
  // at the first empty slot.
  uint16_t const hash16 = static_cast<uint16_t>(hash);
  SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
  SizeType match_count  = 0;
  while (true) {
    hash_map::Slot const slot = slots[slot_idx];
    if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }  // empty slot: end of the run
    if (slot.hash_value == hash16 &&
        row_predicate(probe_cols, shared_base, local_idx, global_idx, build_cols, slot.row_idx)) {
      if (out_probe_indices != nullptr) {
        SizeType const output_idx     = atomicAdd(block_cursor, 1u);  // shared-memory atomic
        out_probe_indices[output_idx] = global_idx;
        out_build_indices[output_idx] = slot.row_idx;
      } else {
        ++match_count;
      }
    }
    slot_idx = (slot_idx + 1) % capacity;
  }
  return match_count;
}

/**
 * @brief Pass 1: count the matches each thread block will emit.
 *
 * Each thread sums the matches of all its probe rows into a register; a single `cub::BlockReduce`
 * after the grid-stride loop totals the block's matches and thread 0 writes one entry to
 * `block_match_counts`. The grid-stride loop is identical to the emit kernel, so each block
 * processes the same probe rows in both passes.
 *
 * @param[in]  probe_cols         Column layout of the probe (left) chunk.
 * @param[in]  num_probe_rows     Number of probe rows.
 * @param[in]  tile_rows          Rows per staged probe tile.
 * @param[in]  slots              Finalized hash table built over the concatenated right table.
 * @param[in]  capacity           Number of slots.
 * @param[in]  build_cols         Column layout of the concatenated build table.
 * @param[out] block_match_counts Array of size `gridDim.x`: total matches this block will emit.
 * @param[in]  bloom_filter       Optional build-side Bloom filter word array.
 * @param[in]  bloom_num_words    Number of 32-bit words in `bloom_filter`.
 * @param[in]  preload_enabled    Nonzero stages probe tiles via TMA.
 */
extern "C" __global__ void generic_inner_join_count_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  SizeType num_probe_rows,
  SizeType tile_rows,
  hash_map::Slot const* slots,
  SizeType capacity,
  __grid_constant__ const ColumnLayout build_cols,
  SizeType* block_match_counts,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words,
  SizeType preload_enabled)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  using BlockReduce = cub::BlockReduce<SizeType, join_internal::block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  if (preload_enabled) {
    if (threadIdx.x == 0) {
      init(&bar, blockDim.x);
      cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();
  }

  SizeType thread_match_count = 0;
  SizeType const num_tiles    = divide_round_up(num_probe_rows, tile_rows);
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
      thread_match_count += walk_probe_row(&probe_cols,
                                           tile_buffer,
                                           local_idx,
                                           global_idx,
                                           slots,
                                           capacity,
                                           &build_cols,
                                           bloom_filter,
                                           bloom_num_words,
                                           /*block_cursor=*/nullptr,
                                           /*out_probe_indices=*/nullptr,
                                           /*out_build_indices=*/nullptr);
    }
    __syncthreads();
  }

  SizeType const block_total = BlockReduce(reduce_storage).Sum(thread_match_count);
  if (threadIdx.x == 0) { block_match_counts[blockIdx.x] = block_total; }
}

/**
 * @brief Pass 2: emit matched pairs with a block-local shared-memory cursor.
 *
 * Each block initializes a single shared cursor to `block_output_offsets[blockIdx.x]`, re-walks the
 * same probe rows as pass 1, and claims each match's slot in the block's exclusive output region
 * via an `atomicAdd` on that shared cursor -- so the emit pass issues no global atomics. Row order
 * within a block is nondeterministic.
 *
 * @param[in]  probe_cols           Column layout of the probe (left) chunk.
 * @param[in]  num_probe_rows       Number of probe rows.
 * @param[in]  tile_rows            Rows per staged probe tile.
 * @param[in]  slots                Finalized hash table built over the concatenated right table.
 * @param[in]  capacity             Number of slots.
 * @param[in]  build_cols           Column layout of the concatenated build table.
 * @param[in]  block_output_offsets Array of size `gridDim.x`: exclusive prefix sum of the per-block
 *                                  counts.
 * @param[out] out_probe_indices    Array of size `total_matches`: probe row index of each emitted
 *                                  pair.
 * @param[out] out_build_indices    Array of size `total_matches`: build row index of each emitted
 *                                  pair.
 * @param[in]  bloom_filter         Optional build-side Bloom filter word array.
 * @param[in]  bloom_num_words      Number of 32-bit words in `bloom_filter`.
 * @param[in]  preload_enabled      Nonzero stages probe tiles via TMA.
 */
extern "C" __global__ void generic_inner_join_emit_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  SizeType num_probe_rows,
  SizeType tile_rows,
  hash_map::Slot const* slots,
  SizeType capacity,
  __grid_constant__ const ColumnLayout build_cols,
  SizeType const* block_output_offsets,
  SizeType* out_probe_indices,
  SizeType* out_build_indices,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words,
  SizeType preload_enabled)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  __shared__ SizeType block_cursor;
  if (threadIdx.x == 0) {
    block_cursor = block_output_offsets[blockIdx.x];
    if (preload_enabled) {
      init(&bar, blockDim.x);
      cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
  }
  __syncthreads();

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
      walk_probe_row(&probe_cols,
                     tile_buffer,
                     local_idx,
                     global_idx,
                     slots,
                     capacity,
                     &build_cols,
                     bloom_filter,
                     bloom_num_words,
                     &block_cursor,
                     out_probe_indices,
                     out_build_indices);
    }
    __syncthreads();
  }
}

}  // namespace dbcompiler
