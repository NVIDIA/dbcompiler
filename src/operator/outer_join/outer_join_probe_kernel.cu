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
#include <cub/block/block_scan.cuh>
#include <cuda/atomic>
#include <cuda/barrier>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dbcompiler {

extern "C" __device__ uint32_t row_hash_probe(ColumnLayout const* cols,
                                              void const* shared_base,
                                              SizeType local_idx,
                                              SizeType global_idx);
extern "C" __device__ uint32_t row_predicate(ColumnLayout const* probe_cols,
                                             void const* probe_shared,
                                             SizeType probe_local_idx,
                                             SizeType probe_global_idx,
                                             ColumnLayout const* build_cols,
                                             SizeType build_row_idx);

__device__ __forceinline__ void mark_build_row_matched(uint8_t* build_match_mask,
                                                       SizeType build_row_idx)
{
  if (build_match_mask == nullptr) { return; }
  cuda::atomic_ref<uint8_t, cuda::thread_scope_device> match_ref(build_match_mask[build_row_idx]);
  match_ref.store(1, cuda::memory_order_relaxed);
}

/**
 * @brief Counts or emits one probe row's matches.
 *
 * A non-null output pointer selects the emit pass. `preserve_probe` adds one NULL-extended pair
 * when no build row matches. A non-null match mask marks build rows for later unmatched emission.
 */
__device__ __forceinline__ uint64_t walk_outer_probe_row(ColumnLayout const* probe_cols,
                                                         void const* shared_base,
                                                         SizeType local_idx,
                                                         SizeType global_idx,
                                                         hash_map::Slot const* slots,
                                                         SizeType capacity,
                                                         ColumnLayout const* build_cols,
                                                         uint32_t const* bloom_filter,
                                                         SizeType bloom_num_words,
                                                         bool preserve_probe,
                                                         SizeType null_build_idx,
                                                         uint8_t* build_match_mask,
                                                         SizeType* block_cursor,
                                                         SizeType* out_probe_indices,
                                                         SizeType* out_build_indices)
{
  uint32_t const hash = row_hash_probe(probe_cols, shared_base, local_idx, global_idx);
  bool const may_match =
    bloom_filter == nullptr || bloom_filter_query(bloom_filter, bloom_num_words, hash);
  uint64_t match_count = 0;
  if (may_match) {
    uint16_t const hash16 = static_cast<uint16_t>(hash);
    SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
    while (true) {
      hash_map::Slot const slot = slots[slot_idx];
      if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }
      if (slot.hash_value == hash16 &&
          row_predicate(probe_cols, shared_base, local_idx, global_idx, build_cols, slot.row_idx)) {
        ++match_count;
        mark_build_row_matched(build_match_mask, slot.row_idx);
        if (out_probe_indices != nullptr) {
          SizeType const output_idx     = atomicAdd(block_cursor, 1u);
          out_probe_indices[output_idx] = global_idx;
          out_build_indices[output_idx] = slot.row_idx;
        }
      }
      ++slot_idx;
      if (slot_idx == capacity) { slot_idx = 0; }
    }
  }

  if (match_count == 0 && preserve_probe) {
    if (out_probe_indices != nullptr) {
      SizeType const output_idx     = atomicAdd(block_cursor, 1u);
      out_probe_indices[output_idx] = global_idx;
      out_build_indices[output_idx] = null_build_idx;
    }
    return 1;
  }
  return match_count;
}

extern "C" __global__ void outer_join_count_kernel(__grid_constant__ const ColumnLayout probe_cols,
                                                   SizeType num_probe_rows,
                                                   SizeType tile_rows,
                                                   hash_map::Slot const* slots,
                                                   SizeType capacity,
                                                   __grid_constant__ const ColumnLayout build_cols,
                                                   uint64_t* block_match_counts,
                                                   uint32_t const* bloom_filter,
                                                   SizeType bloom_num_words,
                                                   SizeType preload_enabled,
                                                   SizeType preserve_probe)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  using BlockReduce = cub::BlockReduce<uint64_t, join_internal::block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  if (preload_enabled) {
    if (threadIdx.x == 0) {
      init(&bar, blockDim.x);
      cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();
  }

  uint64_t thread_match_count = 0;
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
      thread_match_count += walk_outer_probe_row(&probe_cols,
                                                 tile_buffer,
                                                 local_idx,
                                                 global_idx,
                                                 slots,
                                                 capacity,
                                                 &build_cols,
                                                 bloom_filter,
                                                 bloom_num_words,
                                                 preserve_probe != 0,
                                                 /*null_build_idx=*/0,
                                                 /*build_match_mask=*/nullptr,
                                                 /*block_cursor=*/nullptr,
                                                 /*out_probe_indices=*/nullptr,
                                                 /*out_build_indices=*/nullptr);
    }
    __syncthreads();
  }

  uint64_t const block_total = BlockReduce(reduce_storage).Sum(thread_match_count);
  if (threadIdx.x == 0) { block_match_counts[blockIdx.x] = block_total; }
}

extern "C" __global__ void outer_join_emit_kernel(__grid_constant__ const ColumnLayout probe_cols,
                                                  SizeType num_probe_rows,
                                                  SizeType tile_rows,
                                                  hash_map::Slot const* slots,
                                                  SizeType capacity,
                                                  __grid_constant__ const ColumnLayout build_cols,
                                                  uint64_t const* block_output_offsets,
                                                  SizeType* out_probe_indices,
                                                  SizeType* out_build_indices,
                                                  uint32_t const* bloom_filter,
                                                  SizeType bloom_num_words,
                                                  SizeType preload_enabled,
                                                  SizeType preserve_probe,
                                                  SizeType null_build_idx,
                                                  uint8_t* build_match_mask)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  __shared__ SizeType block_cursor;
  if (threadIdx.x == 0) {
    block_cursor = static_cast<SizeType>(block_output_offsets[blockIdx.x]);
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
      walk_outer_probe_row(&probe_cols,
                           tile_buffer,
                           local_idx,
                           global_idx,
                           slots,
                           capacity,
                           &build_cols,
                           bloom_filter,
                           bloom_num_words,
                           preserve_probe != 0,
                           null_build_idx,
                           build_match_mask,
                           &block_cursor,
                           out_probe_indices,
                           out_build_indices);
    }
    __syncthreads();
  }
}

/**
 * @brief Probes an outer join whose physical build equality keys are unique.
 *
 * Each probe row has at most one match, so this kernel finds and emits the pair in one hash-table
 * walk. Preserved probe rows always emit, using `null_build_idx` on a miss. Non-preserved probe
 * rows emit only on a match and mark the corresponding preserved build row.
 */
extern "C" __global__ void outer_join_distinct_probe_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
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
  SizeType preload_enabled,
  SizeType preserve_probe,
  SizeType null_build_idx,
  uint8_t* build_match_mask)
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

    for (SizeType chunk_start = 0; chunk_start < tile_num_rows; chunk_start += blockDim.x) {
      SizeType const local_idx  = chunk_start + threadIdx.x;
      SizeType const global_idx = tile_start_row + local_idx;

      bool matched               = false;
      SizeType matched_build_row = null_build_idx;
      if (local_idx < tile_num_rows) {
        uint32_t const hash = row_hash_probe(&probe_cols, tile_buffer, local_idx, global_idx);
        if (bloom_filter == nullptr || bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
          uint16_t const hash16 = static_cast<uint16_t>(hash);
          SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
          while (true) {
            hash_map::Slot const slot = slots[slot_idx];
            if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }
            if (slot.hash_value == hash16 &&
                row_predicate(
                  &probe_cols, tile_buffer, local_idx, global_idx, &build_cols, slot.row_idx)) {
              matched           = true;
              matched_build_row = slot.row_idx;
              break;
            }
            ++slot_idx;
            if (slot_idx == capacity) { slot_idx = 0; }
          }
        }
      }

      if (matched) { mark_build_row_matched(build_match_mask, matched_build_row); }
      if (preserve_probe != 0) {
        if (local_idx < tile_num_rows) {
          out_probe_indices[global_idx] = global_idx;
          out_build_indices[global_idx] = matched_build_row;
        }
        continue;
      }

      SizeType thread_prefix;
      SizeType block_aggregate;
      BlockScan(scan_storage)
        .ExclusiveSum(static_cast<SizeType>(matched), thread_prefix, block_aggregate);

      if (threadIdx.x == 0) {
        block_offset = block_aggregate == 0 ? 0 : atomicAdd(out_count, block_aggregate);
      }
      __syncthreads();
      if (matched) {
        SizeType const output_idx     = block_offset + thread_prefix;
        out_probe_indices[output_idx] = global_idx;
        out_build_indices[output_idx] = matched_build_row;
      }
      __syncthreads();
    }
    if (preload_enabled && preserve_probe != 0) { __syncthreads(); }
  }
}

}  // namespace dbcompiler
