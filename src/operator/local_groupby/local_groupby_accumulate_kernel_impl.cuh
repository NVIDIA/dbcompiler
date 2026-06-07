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

#include "local_groupby_config.hpp"

#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/atomic>

#include <cstddef>
#include <cstdint>

#ifndef DBCOMPILER_LOCAL_GROUPBY_WITH_FILTER
#error "DBCOMPILER_LOCAL_GROUPBY_WITH_FILTER must be defined before including this file"
#endif

namespace dbcompiler {

extern "C" __device__ uint32_t row_hash(void const* const* columns, SizeType row_idx);
extern "C" __device__ bool row_equal(void const* const* lhs_columns,
                                     SizeType lhs_row_idx,
                                     void const* const* rhs_columns,
                                     SizeType rhs_row_idx);
extern "C" __device__ void aggregate_update(void* state,
                                            void const* const* columns,
                                            SizeType row_idx);

#if DBCOMPILER_LOCAL_GROUPBY_WITH_FILTER
extern "C" __device__ bool filter_predicate(void const* const* columns, SizeType row_idx);
#endif

/**
 * @brief Accumulates input rows into the local groupby hash table.
 *
 * @param[in]     input_columns    Input table columns.
 * @param[in]     num_rows         Number of input rows.
 * @param[in,out] slots            Device-wide open-addressed hash table. Each occupied slot has
 *                                 one corresponding aggregate state at the same index.
 * @param[in]     capacity         Number of slots in `slots` and aggregate-state locations.
 * @param[in,out] agg_states       Contiguous aggregate-state storage, one state per hash-table
 *                                 slot.
 * @param[in]     agg_state_size   Byte stride between aggregate states.
 * @param[in,out] cardinality      Number of distinct groups inserted by this kernel.
 */
extern "C" __global__ void local_groupby_accumulate_kernel(void const* const* input_columns,
                                                           SizeType num_rows,
                                                           hash_map::Slot* slots,
                                                           SizeType capacity,
                                                           void* agg_states,
                                                           SizeType agg_state_size,
                                                           SizeType* cardinality)
{
  // Reduces each thread's newly inserted group count into one cardinality update per block.
  using BlockReduce = cub::BlockReduce<SizeType, local_groupby_internal::block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  // Number of new groups this thread inserted into the hash table.
  SizeType thread_group_count = 0;
  auto* states                = static_cast<std::byte*>(agg_states);

  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
#if DBCOMPILER_LOCAL_GROUPBY_WITH_FILTER
    if (!filter_predicate(input_columns, row_idx)) { continue; }
#endif

    uint32_t const hash   = row_hash(input_columns, row_idx);
    uint16_t const hash16 = static_cast<uint16_t>(hash);
    // Local groupby accumulates one input chunk at a time, so chunk_idx is unused and left zero.
    hash_map::Slot new_slot{hash16, 0, row_idx};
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
        aggregate_update(
          states + static_cast<std::size_t>(slot_idx) * agg_state_size, input_columns, row_idx);
        break;
      }

      // CAS lost because the slot was already occupied. compare_exchange_strong wrote the slot's
      // observed value into `expected`. If it represents the same key, update the aggregate
      // state owned by that slot; otherwise this is a collision and we keep probing.
      if (expected.hash_value == hash16 &&
          row_equal(input_columns, row_idx, input_columns, expected.row_idx)) {
        aggregate_update(
          states + static_cast<std::size_t>(slot_idx) * agg_state_size, input_columns, row_idx);
        break;
      }

      // Different key in this slot: continue linear probing until we find the key or an empty slot.
      slot_idx = (slot_idx + 1) % capacity;
    }
  }

  // Each block performs one global cardinality increment for the groups inserted by its threads.
  SizeType const block_total = BlockReduce(reduce_storage).Sum(thread_group_count);
  if (threadIdx.x == 0 && block_total > 0) { atomicAdd(cardinality, block_total); }
}

}  // namespace dbcompiler
