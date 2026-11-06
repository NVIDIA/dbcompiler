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

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cuda/atomic>

#include <cstdint>

namespace dbcompiler {

// The build-side hasher.
extern "C" __device__ uint32_t row_hash_build(ColumnLayout const* cols,
                                              void const* shared_base,
                                              SizeType local_idx,
                                              SizeType global_idx);

/**
 * @brief Inserts one build chunk's rows into the shared open-addressed hash table as a multimap.
 *
 * Launched once per build chunk against the same `slots`, tagged with the chunk's `chunk_idx`, so
 * the table persists across chunks. Every build row claims its own slot: there is no equality check
 * and no deduplication, so duplicate keys each get a slot (a multimap).
 *
 * @param[in]     cols          Column layout of the chunk being inserted.
 * @param[in]     num_rows      Number of rows in the chunk.
 * @param[in,out] slots         Device-wide hash table shared across all chunks.
 * @param[in]     capacity      Number of slots in `slots`.
 * @param[in]     chunk_idx     Index recorded in every slot this launch inserts, so a probe can
 *                              locate the key's row in the originating build chunk.
 * @param[in,out] bloom_filter  Optional build-side Bloom filter word array; when non-null, every
 *                              row's key hash is inserted so probes can reject non-matching rows.
 * @param[in]     bloom_num_words Number of 32-bit words in `bloom_filter` (the index modulus).
 * @param[out]    bloom_hashes Optional output array for this chunk's hashes. When non-null, stores
 *                            one hash per row for later Bloom construction.
 */
extern "C" __global__ void join_build_kernel(__grid_constant__ const ColumnLayout cols,
                                             SizeType num_rows,
                                             hash_map::Slot* slots,
                                             SizeType capacity,
                                             uint16_t chunk_idx,
                                             uint32_t* bloom_filter,
                                             SizeType bloom_num_words,
                                             uint32_t* bloom_hashes)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    uint32_t const hash = row_hash_build(&cols, nullptr, row_idx, row_idx);
    if (bloom_hashes != nullptr) { bloom_hashes[row_idx] = hash; }
    if (bloom_filter != nullptr) { bloom_filter_insert(bloom_filter, bloom_num_words, hash); }
    uint16_t const hash16 = static_cast<uint16_t>(hash);
    hash_map::Slot new_slot{hash16, chunk_idx, row_idx};
    SizeType slot_idx = static_cast<SizeType>(hash % capacity);

    // Claim the first empty slot via CAS, probing past any occupied slot. No key comparison: a
    // multimap stores every row, so a CAS loss simply means another row owns that slot and we keep
    // probing.
    while (true) {
      cuda::atomic_ref<hash_map::Slot, cuda::thread_scope_device> atomic_slot(slots[slot_idx]);
      hash_map::Slot expected = hash_map::empty_slot;
      if (atomic_slot.compare_exchange_strong(expected, new_slot, cuda::memory_order_relaxed)) {
        break;
      }
      slot_idx = (slot_idx + 1) % capacity;
    }
  }
}

}  // namespace dbcompiler
