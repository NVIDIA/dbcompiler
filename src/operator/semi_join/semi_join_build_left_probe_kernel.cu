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

#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cstdint>

namespace dbcompiler {

// The probe-side hasher (here probe == logical right) for keys.
extern "C" __device__ uint32_t row_hash_probe(void const* const* columns, SizeType row_idx);
// Key equality AND any residual predicate, in logical (left, right) order. A row is included in the
// output if and only if this function returns true.
extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         SizeType left_row_idx,
                                         void const* const* right_columns,
                                         SizeType right_row_idx);

/**
 * @brief Probe one right chunk for left semi join with the hash table built on the left table.
 *
 * For each probe (right) row, walks the entire probe chain (does NOT break) and, for every matching
 * build (left) row, sets its byte in the shared mask. A later emit pass compacts the mask.
 *
 * @param[in]     probe_columns       Interleaved column pointers for the probe (right) chunk.
 * @param[in]     num_probe_rows      Number of probe rows.
 * @param[in]     slots               Finalized hash table built over the left table.
 * @param[in]     capacity            Number of slots.
 * @param[in]     build_chunk_columns `build_chunk_columns[i]` is the i-th build chunk's column
 * pointers, indexed by a slot's chunk_idx.
 * @param[in,out] chunk_mask_ptrs     Mask base pointers for all build chunks, indexed by a slot's
 *                                    chunk_idx. `chunk_mask_ptrs[c][r]` is build chunk c row r.
 * @param[in]     bloom_filter        Optional build-side Bloom filter word array.
 * @param[in]     bloom_num_words     Number of 32-bit words in `bloom_filter`.
 */
extern "C" __global__ void semi_join_build_left_probe_kernel(
  void const* const* probe_columns,
  SizeType num_probe_rows,
  hash_map::Slot const* slots,
  SizeType capacity,
  void const* const* const* build_chunk_columns,
  uint8_t* const* chunk_mask_ptrs,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_probe_rows;
       row_idx += gridDim.x * blockDim.x) {
    uint32_t const hash = row_hash_probe(probe_columns, row_idx);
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
        void const* const* build_columns = build_chunk_columns[slot.chunk_idx];
        // build = logical left. row_predicate(left = build, right = probe).
        if (row_predicate(build_columns, slot.row_idx, probe_columns, row_idx)) {
          chunk_mask_ptrs[slot.chunk_idx][slot.row_idx] = 1;
        }
      }
      slot_idx = (slot_idx + 1) % capacity;
    }
  }
}

}  // namespace dbcompiler
