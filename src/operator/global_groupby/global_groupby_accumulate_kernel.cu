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
#include "global_groupby_config.hpp"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/atomic>
#include <cuda/barrier>
#include <cuda/ptx>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dbcompiler {

extern "C" __device__ uint32_t row_hash(ColumnLayout const* cols,
                                        void const* shared_base,
                                        SizeType local_idx,
                                        SizeType global_idx);
extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     SizeType lhs_local_idx,
                                     SizeType lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     SizeType rhs_global_idx);
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx);

/**
 * @brief Accumulates one input chunk's rows into the device-wide global groupby hash table.
 *
 * Launched once per input chunk against the same `slots`/`agg_states`, so the hash table persists
 * across chunks and an occupied slot may hold a key inserted from an earlier chunk.
 *
 * @param[in]     current_cols    Columns of the chunk currently being accumulated.
 * @param[in]     chunk_layouts   Per-chunk descriptors indexed by a slot's stored `chunk_idx`, used
 *                                to read an existing key's row from whichever chunk inserted it.
 * @param[in]     chunk_idx       Index of the chunk being accumulated.
 * @param[in]     num_cols        Number of input columns (same schema across chunks).
 * @param[in]     num_rows        Number of rows in the current chunk.
 * @param[in]     tile_rows       Number of rows for each processing tile (positive multiple of
 *                                128).
 * @param[in,out] slots           Device-wide open-addressed hash table shared across all chunks.
 * @param[in]     capacity        Number of slots / aggregate-state locations.
 * @param[in,out] agg_states      Contiguous aggregate-state storage, one state per slot.
 * @param[in]     agg_state_size  Byte stride between aggregate states.
 * @param[in,out] cardinality     Number of distinct groups inserted across all chunks.
 */
extern "C" __global__ void global_groupby_accumulate_kernel(__grid_constant__ const ColumnLayout
                                                              current_cols,
                                                            ColumnLayout const* chunk_layouts,
                                                            uint16_t chunk_idx,
                                                            SizeType num_cols,
                                                            SizeType num_rows,
                                                            SizeType tile_rows,
                                                            hash_map::Slot* slots,
                                                            SizeType capacity,
                                                            void* agg_states,
                                                            SizeType agg_state_size,
                                                            SizeType* cardinality)
{
  // Dynamic shared memory holds only the per-column tile buffers (hash table + states are global).
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;  // per-tile bulk-copy completion barrier
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }
  __syncthreads();

  // Reduces each thread's newly inserted group count into one cardinality update per block.
  using BlockReduce = cub::BlockReduce<SizeType, global_groupby_internal::block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  // Number of new groups this thread inserted into the hash table.
  SizeType thread_group_count = 0;
  auto* states                = static_cast<std::byte*>(agg_states);

  SizeType const num_tiles = divide_round_up(num_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);

    cuda::barrier<cuda::thread_scope_block>::arrival_token token =
      stage_tile(bar, tile_buffer, current_cols, num_cols, tile_start_row, tile_num_rows);
    bar.wait(std::move(token));

    for (SizeType local_row = threadIdx.x; local_row < tile_num_rows; local_row += blockDim.x) {
      SizeType const global_row = tile_start_row + local_row;
      uint32_t const hash       = row_hash(&current_cols, tile_buffer, local_row, global_row);
      uint16_t const hash16     = static_cast<uint16_t>(hash);
      // The hash table is shared across chunks, so each slot records the chunk its key came from.
      // That lets a later chunk recover this row when comparing keys on collision.
      hash_map::Slot new_slot{hash16, chunk_idx, global_row};
      SizeType slot_idx = static_cast<SizeType>(hash % capacity);

      // Probe the device-wide hash table. A thread either claims an empty slot for a new group,
      // finds the existing slot for the same key, or advances to the next slot on collision.
      while (true) {
        cuda::atomic_ref<hash_map::Slot, cuda::thread_scope_device> atomic_slot(slots[slot_idx]);
        hash_map::Slot expected = hash_map::empty_slot;
        if (atomic_slot.compare_exchange_strong(expected, new_slot, cuda::memory_order_relaxed)) {
          // CAS won: this row inserted a new key. The slot index also selects the group's aggregate
          // state, so update that state before moving on.
          ++thread_group_count;
          aggregate_update(states + static_cast<std::size_t>(slot_idx) * agg_state_size,
                           &current_cols,
                           tile_buffer,
                           local_row,
                           global_row);
          break;
        }
        // CAS lost because the slot was already occupied. compare_exchange_strong wrote the slot's
        // observed value into `expected`. If it represents the same key, update the aggregate
        // state owned by that slot; otherwise this is a collision and we keep probing. The stored
        // key may have been inserted by an earlier chunk, so its row is read through
        // `chunk_layouts[expected.chunk_idx]`.
        if (expected.hash_value == hash16 && row_equal(&current_cols,
                                                       tile_buffer,
                                                       local_row,
                                                       global_row,
                                                       &chunk_layouts[expected.chunk_idx],
                                                       expected.row_idx)) {
          aggregate_update(states + static_cast<std::size_t>(slot_idx) * agg_state_size,
                           &current_cols,
                           tile_buffer,
                           local_row,
                           global_row);
          break;
        }

        // Different key in this slot: continue linear probing until we find the key or an empty
        // slot.
        slot_idx = (slot_idx + 1) % capacity;
      }
    }
    __syncthreads();  // finish reading the tile buffer before the next tile reuses it
  }

  // Each block performs one global cardinality increment for the groups inserted by its threads.
  SizeType const block_total = BlockReduce(reduce_storage).Sum(thread_group_count);
  if (threadIdx.x == 0 && block_total > 0) { atomicAdd(cardinality, block_total); }
}

}  // namespace dbcompiler
