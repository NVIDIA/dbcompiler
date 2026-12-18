/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../tma_preload.cuh"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <cuda/atomic>
#include <cuda/barrier>

#include <cstddef>
#include <cstdint>
#include <utility>

#ifndef DBCOMPILER_PREAGG_WITH_FILTER
#error "DBCOMPILER_PREAGG_WITH_FILTER must be defined before including this file"
#endif

#ifndef DBCOMPILER_PREAGG_KEYS_ONLY
#error "DBCOMPILER_PREAGG_KEYS_ONLY must be defined before including this file"
#endif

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

#if DBCOMPILER_PREAGG_WITH_FILTER
extern "C" __device__ uint32_t filter_predicate(ColumnLayout const* cols,
                                                void const* shared_base,
                                                SizeType local_idx,
                                                SizeType global_idx);
#endif

#if DBCOMPILER_PREAGG_KEYS_ONLY
// Key-only grouping has a zero-byte aggregate state, so no state is allocated and state is always
// passed as nullptr.
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             SizeType input_global_idx,
                                             void const* state,
                                             void* const* output_cols,
                                             SizeType output_row_idx,
                                             uint16_t chunk_idx);
#endif

namespace {

// Shared-memory hash-table slot used only while mapping rows within one CUDA block.
struct alignas(8) SharedSlot {
  uint16_t hash_value;
  // Local preaggregation group index assigned in this block
  uint16_t group_idx;
  // Representative row used to compare keys when another row probes the slot.
  SizeType row_idx;
};

inline constexpr SharedSlot empty_shared_slot{0xFFFFu, 0xFFFFu, 0xFFFFFFFFu};
constexpr uint8_t invalid_mapping_index = 0xFFu;

static_assert(sizeof(SharedSlot) == 8, "SharedSlot must be 8 bytes for atomic CAS");
static_assert(alignof(SharedSlot) == 8, "SharedSlot must be 8-byte aligned");

}  // namespace

/**
 * @brief Maps each row to a block-local preaggregation group.
 *
 * The block-local hash table (slots and rep_rows) persists across all of the block's tiles. The
 * mapping and aggregate kernels share an identical grid and tile walk, so block `blockIdx.x` sees
 * the same rows in both phases and the block-local group ids written here stay valid in the
 * aggregate kernel. Key-only grouping writes keys directly from the representatives before
 * the block exits. The caller discards that output if any block spills.
 *
 * @param[in]  cols                   Input table columns descriptor.
 * @param[in]  num_rows               Number of input rows.
 * @param[in]  tile_rows              Rows per processing tile (positive multiple of 128).
 * @param[in]  tile_buffer_bytes      Shared-memory bytes reserved for the staged tile (may be 0).
 * @param[out] output_cols            Key-only output columns.
 * @param[out] output_count           Key-only output row counter shared by all blocks.
 * @param[out] mapping_index          Per-row block-local group index. The filtered kernel writes
 *                                    `invalid_mapping_index` for rows that fail the predicate.
 * @param[out] block_cardinality      Number of local groups found by each block when no block
 *                                    spills.
 * @param[out] rep_rows_global        Representative input rows for each block-local group. Block
 *                                    `blockIdx.x` starts at
 *                                    `rep_rows_global + blockIdx.x * cardinality_threshold`.
 * @param[in]  cardinality_threshold  Maximum number of local groups per block before spilling.
 * @param[in]  shared_capacity        Number of slots in the shared-memory hash map.
 * @param[out] spilled_flag           Set to nonzero if any block exceeds `cardinality_threshold`.
 */
extern "C" __global__ void preagg_mapping_kernel(__grid_constant__ const ColumnLayout cols,
                                                 SizeType num_rows,
                                                 SizeType tile_rows,
                                                 SizeType tile_buffer_bytes,
#if DBCOMPILER_PREAGG_KEYS_ONLY
                                                 void* const* output_cols,
                                                 SizeType* output_count,
#else
                                                 uint8_t* mapping_index,
                                                 SizeType* block_cardinality,
                                                 SizeType* rep_rows_global,
#endif
                                                 SizeType cardinality_threshold,
                                                 SizeType shared_capacity,
                                                 SizeType* spilled_flag)
{
  // Dynamic shared memory layout: [tile_buffer | slots | rep_rows]. The 16B-aligned tile buffer
  // comes first; the block-local hash table follows and persists across all of the block's tiles.
  extern __shared__ __align__(16) char shared_mem[];
  auto* tile_buffer = reinterpret_cast<std::byte*>(shared_mem);
  auto* slots       = reinterpret_cast<SharedSlot*>(shared_mem + tile_buffer_bytes);
  auto* rep_rows =
    reinterpret_cast<SizeType*>(shared_mem + tile_buffer_bytes +
                                static_cast<std::size_t>(shared_capacity) * sizeof(SharedSlot));

  __shared__ SizeType cardinality;
  __shared__ SizeType spill_storage;

  // Within a tile the flag only tells other threads to stop work. The tile barrier makes the
  // decision uniform before the next bulk copy or extraction, so relaxed accesses suffice.
  // Use exchange when reporting a spill because Racecheck 2026.1 flags concurrent relaxed stores.
  cuda::atomic_ref<SizeType, cuda::thread_scope_block> block_spilled(spill_storage);

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;  // per-tile bulk-copy completion barrier
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
    // Order the generic-proxy barrier init before the async-proxy cp.async.bulk that consumes it.
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }

  for (SizeType slot_idx = threadIdx.x; slot_idx < shared_capacity; slot_idx += blockDim.x) {
    slots[slot_idx] = empty_shared_slot;
  }
  if (threadIdx.x == 0) {
    cardinality = 0;
    block_spilled.store(0u, cuda::memory_order_relaxed);
  }
  __syncthreads();

  SizeType const num_tiles = divide_round_up(num_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    // The bulk-copy barrier needs every thread, so the whole block must stop staging together.
    if (block_spilled.load(cuda::memory_order_relaxed)) { break; }

    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);

    // Stage this tile's mapping-column slices into shared, then wait for the bulk copies to land.
    cuda::barrier<cuda::thread_scope_block>::arrival_token token =
      stage_tile(bar, tile_buffer, cols, tile_start_row, tile_num_rows);
    bar.wait(std::move(token));

    for (SizeType local_row = threadIdx.x; local_row < tile_num_rows; local_row += blockDim.x) {
      if (block_spilled.load(cuda::memory_order_relaxed)) { break; }
      SizeType const global_row = tile_start_row + local_row;
#if DBCOMPILER_PREAGG_WITH_FILTER
      if (!filter_predicate(&cols, tile_buffer, local_row, global_row)) {
#if !DBCOMPILER_PREAGG_KEYS_ONLY
        mapping_index[global_row] = invalid_mapping_index;
#endif
        continue;
      }
#endif

      uint32_t const hash   = row_hash(&cols, tile_buffer, local_row, global_row);
      uint16_t const hash16 = static_cast<uint16_t>(hash);
      SizeType slot_idx     = static_cast<SizeType>(hash % shared_capacity);

      // Probe the block-local hash table. A thread either claims an empty slot for a new group,
      // finds an existing slot for the same key, or advances to the next slot on collision.
      SizeType probe_count = 0;
      while (true) {
        cuda::atomic_ref<SharedSlot, cuda::thread_scope_block> atomic_slot(slots[slot_idx]);
        SharedSlot expected = empty_shared_slot;
        // group_idx starts as the empty sentinel because the CAS winner still has to allocate the
        // group. Matching threads wait until the winner publishes the final group_idx below.
        SharedSlot const new_slot{hash16, 0xFFFFu, global_row};

        if (atomic_slot.compare_exchange_strong(expected, new_slot, cuda::memory_order_relaxed)) {
          // CAS won: this row inserted a new key into the shared hash table. Reserve the next
          // block-local group id for the key represented by global_row.
          SizeType const group_idx = atomicAdd(&cardinality, 1u);
          if (group_idx >= cardinality_threshold) {
            block_spilled.exchange(1u, cuda::memory_order_relaxed);
          } else {
            // rep_rows stores the first row seen for each local group so the aggregate kernel can
            // later emit the group's key values. mapping_index lets that kernel update the right
            // local aggregate state without repeating this hash-table lookup.
            rep_rows[group_idx] = global_row;
#if !DBCOMPILER_PREAGG_KEYS_ONLY
            mapping_index[global_row] = static_cast<uint8_t>(group_idx);
#endif
          }
#if !DBCOMPILER_PREAGG_KEYS_ONLY
          // Publish even the overflow value so matching threads can stop waiting.
          cuda::atomic_ref<uint16_t, cuda::thread_scope_block> group_ref(slots[slot_idx].group_idx);
          group_ref.store(static_cast<uint16_t>(group_idx), cuda::memory_order_release);
#endif
          break;
        }

        // CAS lost because the slot was already occupied. compare_exchange_strong wrote the slot's
        // observed value into `expected`. If it represents the same key, reuse the block-local
        // group assigned by the winner; otherwise this is a collision and we keep probing.
        if (expected.hash_value == hash16 &&
            row_equal(&cols, tile_buffer, local_row, global_row, &cols, expected.row_idx)) {
#if !DBCOMPILER_PREAGG_KEYS_ONLY
          cuda::atomic_ref<uint16_t, cuda::thread_scope_block> group_ref(slots[slot_idx].group_idx);
          uint16_t group_idx = group_ref.load(cuda::memory_order_acquire);
          // Wait on this slot until the CAS winner has allocated and published group_idx.
          while (group_idx == 0xFFFFu) {
            group_idx = group_ref.load(cuda::memory_order_acquire);
          }
          if (group_idx >= cardinality_threshold) { break; }
          // Record the group chosen by the mapping phase so the aggregate phase can index directly
          // into its local aggregate state.
          mapping_index[global_row] = static_cast<uint8_t>(group_idx);
#endif
          break;
        }

        // Different key in this slot: continue linear probing until we find the key or an empty
        // slot.
        slot_idx = (slot_idx + 1) % shared_capacity;

        // After probing every slot without finding an empty or matching one, the block holds more
        // distinct keys than the shared table can store. Record the spill and stop: without this
        // bound a thread searching for an absent key in a full table would loop forever.
        if (++probe_count == shared_capacity) {
          block_spilled.exchange(1u, cuda::memory_order_relaxed);
          break;
        }
      }
    }
    __syncthreads();  // Publish any spill and finish reading the tile buffer.
  }

  if (block_spilled.load(cuda::memory_order_relaxed)) {
    if (threadIdx.x == 0) { atomicExch(spilled_flag, 1u); }
    return;
  }

  SizeType const local_cardinality = cardinality;
#if DBCOMPILER_PREAGG_KEYS_ONLY
  if (local_cardinality == 0) { return; }
  __shared__ SizeType block_offset;
  if (threadIdx.x == 0) { block_offset = atomicAdd(output_count, local_cardinality); }
  __syncthreads();
  for (SizeType group_idx = threadIdx.x; group_idx < local_cardinality; group_idx += blockDim.x) {
    aggregate_extract(
      &cols, rep_rows[group_idx], nullptr, output_cols, block_offset + group_idx, 0);
  }
#else
  if (threadIdx.x == 0) { block_cardinality[blockIdx.x] = local_cardinality; }

  SizeType* block_rep_rows =
    rep_rows_global + static_cast<std::size_t>(blockIdx.x) * cardinality_threshold;
  for (SizeType group_idx = threadIdx.x; group_idx < local_cardinality; group_idx += blockDim.x) {
    block_rep_rows[group_idx] = rep_rows[group_idx];
  }
#endif
}

}  // namespace dbcompiler
