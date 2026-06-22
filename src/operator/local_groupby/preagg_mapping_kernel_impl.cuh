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

#pragma once

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <cuda/atomic>

#include <cstddef>
#include <cstdint>

#ifndef DBCOMPILER_PREAGG_WITH_FILTER
#error "DBCOMPILER_PREAGG_WITH_FILTER must be defined before including this file"
#endif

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

#if DBCOMPILER_PREAGG_WITH_FILTER
extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx);
#endif

namespace {

// Shared-memory hash-table slot used only while mapping rows within one CUDA block.
struct alignas(8) SharedSlot {
  uint16_t hash_value;
  // Local preaggregation group index assigned in this block
  uint16_t group_idx;
  // Representative row for that hash-table entry, used to compare keys when another row probing the
  // the slot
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
 * @param[in]  input_columns          Input table columns.
 * @param[in]  num_rows               Number of input rows.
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
                                                 uint8_t* mapping_index,
                                                 SizeType* block_cardinality,
                                                 SizeType* rep_rows_global,
                                                 SizeType cardinality_threshold,
                                                 SizeType shared_capacity,
                                                 SizeType* spilled_flag)
{
  extern __shared__ char shared_mem[];
  __shared__ SizeType cardinality;
  __shared__ SizeType spilled;

  auto* slots    = reinterpret_cast<SharedSlot*>(shared_mem);
  auto* rep_rows = reinterpret_cast<SizeType*>(shared_mem + shared_capacity * sizeof(SharedSlot));

  for (SizeType slot_idx = threadIdx.x; slot_idx < shared_capacity; slot_idx += blockDim.x) {
    slots[slot_idx] = empty_shared_slot;
  }
  if (threadIdx.x == 0) {
    cardinality = 0;
    spilled     = 0;
  }
  __syncthreads();

  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    if (spilled) { break; }
#if DBCOMPILER_PREAGG_WITH_FILTER
    if (!filter_predicate(&cols, nullptr, row_idx, row_idx)) {
      mapping_index[row_idx] = invalid_mapping_index;
      continue;
    }
#endif

    uint32_t const hash   = row_hash(&cols, nullptr, row_idx, row_idx);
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
      SharedSlot const new_slot{hash16, 0xFFFFu, row_idx};

      if (atomic_slot.compare_exchange_strong(expected, new_slot, cuda::memory_order_relaxed)) {
        // CAS won: this row inserted a new key into the shared hash table. Reserve the next
        // block-local group id for the key represented by row_idx.
        SizeType const group_idx = atomicAdd(&cardinality, 1u);
        if (group_idx >= cardinality_threshold) {
          // Publish even the overflow value so any matching threads spinning on this slot can
          // observe the spill condition and stop waiting.
          spilled = 1;
          cuda::atomic_ref<uint16_t, cuda::thread_scope_block> group_ref(slots[slot_idx].group_idx);
          group_ref.store(static_cast<uint16_t>(group_idx), cuda::memory_order_release);
          break;
        }

        // rep_rows stores the first row seen for each local group so the aggregate kernel can
        // later emit the group's key values. mapping_index lets that kernel update the right
        // local aggregate state without repeating this hash-table lookup.
        rep_rows[group_idx]    = row_idx;
        mapping_index[row_idx] = static_cast<uint8_t>(group_idx);

        cuda::atomic_ref<uint16_t, cuda::thread_scope_block> group_ref(slots[slot_idx].group_idx);
        // Release-publish group_idx after rep_rows and mapping_index are initialized for the new
        // group.
        group_ref.store(static_cast<uint16_t>(group_idx), cuda::memory_order_release);
        break;
      }

      // CAS lost because the slot was already occupied. compare_exchange_strong wrote the slot's
      // observed value into `expected`. If it represents the same key, reuse the block-local
      // group assigned by the winner; otherwise this is a collision and we keep probing.
      if (expected.hash_value == hash16 &&
          row_equal(&cols, nullptr, row_idx, row_idx, &cols, expected.row_idx)) {
        cuda::atomic_ref<uint16_t, cuda::thread_scope_block> group_ref(slots[slot_idx].group_idx);
        uint16_t group_idx = group_ref.load(cuda::memory_order_acquire);
        // Wait on this slot until the CAS winner has allocated and published group_idx.
        while (group_idx == 0xFFFFu) {
          group_idx = group_ref.load(cuda::memory_order_acquire);
        }
        if (group_idx >= cardinality_threshold) { break; }
        // Record the group chosen by the mapping phase so the aggregate phase can index directly
        // into its local aggregate state.
        mapping_index[row_idx] = static_cast<uint8_t>(group_idx);
        break;
      }

      // Different key in this slot: continue linear probing until we find the key or an empty slot.
      slot_idx = (slot_idx + 1) % shared_capacity;

      // After probing every slot without finding an empty or matching one, the block holds more
      // distinct keys than the shared table can store. Record the spill and stop: the spill check
      // at the top of the loop runs only once per row, so without this bound a thread searching
      // for an absent key in a full table would loop forever.
      if (++probe_count == shared_capacity) {
        spilled = 1;
        break;
      }
    }
  }
  __syncthreads();

  if (spilled) {
    if (threadIdx.x == 0) { atomicExch(spilled_flag, 1u); }
    return;
  }

  SizeType const local_cardinality = cardinality;
  if (threadIdx.x == 0) { block_cardinality[blockIdx.x] = local_cardinality; }

  SizeType* block_rep_rows =
    rep_rows_global + static_cast<std::size_t>(blockIdx.x) * cardinality_threshold;
  for (SizeType group_idx = threadIdx.x; group_idx < local_cardinality; group_idx += blockDim.x) {
    block_rep_rows[group_idx] = rep_rows[group_idx];
  }
}

}  // namespace dbcompiler
