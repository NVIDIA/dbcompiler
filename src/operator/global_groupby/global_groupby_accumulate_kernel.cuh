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
extern "C" __device__ uint32_t row_equal(ColumnLayout const* lhs_cols,
                                         void const* shared_base,
                                         SizeType lhs_local_idx,
                                         SizeType lhs_global_idx,
                                         ColumnLayout const* rhs_cols,
                                         SizeType rhs_global_idx);
#if KV_TOGETHER
extern "C" __device__ uint64_t row_pack(ColumnLayout const* cols,
                                        void const* shared_base,
                                        SizeType local_idx,
                                        SizeType global_idx);
#endif
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx);

/**
 * @brief Accumulates one input chunk's rows into the device-wide global groupby hash table.
 *
 * Launched once per input chunk against the same `slots`/`slot_storage`, so the hash table
 * persists across chunks and an occupied slot may hold a key inserted from an earlier chunk.
 *
 * @param[in]     current_cols    Columns of the chunk currently being accumulated.
 * @param[in]     chunk_layouts   Per-chunk descriptors indexed by a slot's stored `chunk_idx`, used
 *                                to read an existing key's row from whichever chunk inserted it.
 * @param[in]     chunk_idx       Index of the chunk being accumulated.
 * @param[in]     num_rows        Number of rows in the current chunk.
 * @param[in]     tile_rows       Number of rows for each processing tile (positive multiple of
 *                                128).
 * @param[in,out] slots           Device-wide open-addressed hash table shared across all chunks.
 * @param[in]     capacity        Number of primary hash slots. The key/value-together layout
 *                                reserves one additional slot for the all-ones key.
 * @param[in,out] slot_storage    Per-slot storage containing aggregate states alone or packed keys
 *                                followed by aggregate states.
 * @param[in]     agg_state_size  Size in bytes of one aggregate state.
 * @param[in,out] cardinality     Number of distinct groups inserted across all chunks.
 */
extern "C" __global__ void global_groupby_accumulate_kernel(__grid_constant__ const ColumnLayout
                                                              current_cols,
                                                            ColumnLayout const* chunk_layouts,
                                                            uint16_t chunk_idx,
                                                            SizeType num_rows,
                                                            SizeType tile_rows,
                                                            hash_map::Slot* slots,
                                                            SizeType capacity,
                                                            void* slot_storage,
                                                            SizeType agg_state_size,
                                                            SizeType* cardinality)
{
  // Dynamic shared memory holds only per-column tiles; the hash table and slot storage are global.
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
  auto* slot_bytes            = static_cast<std::byte*>(slot_storage);

  SizeType const num_tiles = divide_round_up(num_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);

    cuda::barrier<cuda::thread_scope_block>::arrival_token token =
      stage_tile(bar, tile_buffer, current_cols, tile_start_row, tile_num_rows);
    bar.wait(std::move(token));

    for (SizeType local_row = threadIdx.x; local_row < tile_num_rows; local_row += blockDim.x) {
      SizeType const global_row = tile_start_row + local_row;
      uint32_t const hash       = row_hash(&current_cols, tile_buffer, local_row, global_row);
      SizeType slot_idx         = static_cast<SizeType>(hash % capacity);

      // The hash table is shared across chunks, so each slot records the chunk its key came from.
      // That lets a later chunk recover this row when comparing keys on collision.
#if KV_TOGETHER
      constexpr uint64_t packed_key_sentinel = 0xFFFF'FFFF'FFFF'FFFFull;
      uint64_t packed_key_for_slot;
      uint64_t const packed_key  = row_pack(&current_cols, tile_buffer, local_row, global_row);
      bool const is_sentinel_key = packed_key == packed_key_sentinel;
      if (__builtin_expect(is_sentinel_key, false)) {
        packed_key_for_slot = 0ull;
        slot_idx            = capacity;
      } else {
        packed_key_for_slot = packed_key;
      }
      hash_map::Slot new_slot{packed_key_for_slot};
#else
      uint16_t const hash_prefix = static_cast<uint16_t>(hash);
      hash_map::Slot new_slot{hash_prefix, chunk_idx, global_row};
#endif

      // Probe the device-wide hash table. A thread either claims an empty slot for a new group,
      // finds the existing slot for the same key, or advances to the next slot on collision.
      SizeType probe_count = 0;
      while (true) {
#if KV_TOGETHER
        std::size_t const slot_size =
          sizeof(hash_map::Slot) + align_up(agg_state_size, sizeof(hash_map::Slot));
        hash_map::Slot& slot_ref =
          *reinterpret_cast<hash_map::Slot*>(slot_bytes + slot_size * slot_idx);
        std::byte* state = slot_bytes + slot_size * slot_idx + sizeof(hash_map::Slot);
#else
        constexpr std::size_t slot_size = sizeof(hash_map::Slot);
        hash_map::Slot& slot_ref        = slots[slot_idx];
        std::byte* state = slot_bytes + static_cast<std::size_t>(slot_idx) * agg_state_size;
#endif
        cuda::atomic_ref<hash_map::Slot, cuda::thread_scope_device> atomic_slot(slot_ref);
        hash_map::Slot expected = hash_map::empty_slot;

        // Since the load and CAS are to the same memory location, we are guaranteed to observe
        // a monotonic transition from <empty> -> <full> across the strong load / CAS.
        hash_map::Slot observed_slot = atomic_slot.load(cuda::memory_order_relaxed);
        if (observed_slot.packed_key == expected.packed_key) {
          if (atomic_slot.compare_exchange_strong(expected, new_slot, cuda::memory_order_relaxed)) {
            // CAS won: this row inserted a new key. The slot index also selects the group's
            // aggregate state, so update that state before moving on.
            ++thread_group_count;
            aggregate_update(state, &current_cols, tile_buffer, local_row, global_row);
            break;
          }
        } else {
          expected = observed_slot;
        }

        // CAS lost because the slot was already occupied. compare_exchange_strong wrote the slot's
        // observed value into `expected`. If it represents the same key, update the aggregate
        // state owned by that slot; otherwise this is a collision and we keep probing. The stored
        // key may have been inserted by an earlier chunk, so its row is read through
        // `chunk_layouts[expected.chunk_idx]`.
#if KV_TOGETHER
        bool keys_equal;
        if (__builtin_expect(is_sentinel_key, false)) {
          keys_equal = true;
        } else {
          keys_equal = expected.packed_key == packed_key;
        }
#else
        bool keys_equal =
          expected.hash_value == hash_prefix && row_equal(&current_cols,
                                                          tile_buffer,
                                                          local_row,
                                                          global_row,
                                                          &chunk_layouts[expected.chunk_idx],
                                                          expected.row_idx);
#endif

        if (keys_equal) {
          aggregate_update(state, &current_cols, tile_buffer, local_row, global_row);
          break;
        }

        // Different key in this slot: probe in 32-byte sectors to reuse the memory transaction
        // that fetched the current slot. When slots evenly divide a sector, visit every slot in
        // the current sector before moving to the next one. Otherwise, use one slot per sector,
        // which degenerates to ordinary linear probing.
        //
        // Within a sector, XOR with the least-significant set bit of the one-based probe count
        // generates a Gray-code walk. For four slots, the relative indices are 0, 1, 3, 2, so
        // every slot is visited exactly once. At the sector boundary, advance by a full sector;
        // the host aligns the table capacity to `slots_per_sector`, making wraparound preserve
        // the position within the sector.
        constexpr std::size_t sector_bytes = 32;
        // TODO: if this is slow, can be done via lookup table.
        SizeType const slots_per_sector =
          sector_bytes % slot_size == 0 ? static_cast<SizeType>(sector_bytes / slot_size) : 1u;
        SizeType const next_probe_count = probe_count + 1;
        if (probe_count % slots_per_sector == slots_per_sector - 1) {
          slot_idx = (slot_idx + slots_per_sector) % capacity;
        } else {
          SizeType const gray_code_step = next_probe_count & -next_probe_count;
          slot_idx ^= gray_code_step;
        }
        probe_count = next_probe_count;
      }
    }
    __syncthreads();  // finish reading the tile buffer before the next tile reuses it
  }

  // Each block performs one global cardinality increment for the groups inserted by its threads.
  SizeType const block_total = BlockReduce(reduce_storage).Sum(thread_group_count);
  if (threadIdx.x == 0 && block_total > 0) { atomicAdd(cardinality, block_total); }
}

}  // namespace dbcompiler
