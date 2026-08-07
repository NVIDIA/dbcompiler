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

#include <cstdint>

namespace dbcompiler {

// The probe-side hasher (here probe == logical right) for keys.
extern "C" __device__ uint32_t row_hash_probe(ColumnLayout const* cols,
                                              void const* shared_base,
                                              SizeType local_idx,
                                              SizeType global_idx);
// Key equality AND any residual predicate, in logical (left, right) order. A row is included in the
// output if and only if this function returns nonzero.
extern "C" __device__ uint32_t row_predicate(ColumnLayout const* left_cols,
                                             void const* left_shared,
                                             SizeType left_local_idx,
                                             SizeType left_global_idx,
                                             ColumnLayout const* right_cols,
                                             SizeType right_row_idx);

/**
 * @brief Probe one right chunk for left semi join with the hash table built on the left table.
 *
 * For each probe (right) row, walks the entire probe chain (does NOT break) and, for every matching
 * build (left) row, sets its byte in the shared mask. A later emit pass compacts the mask.
 *
 * @param[in]     probe_cols          Column layout of the probe (right) chunk.
 * @param[in]     num_probe_rows      Number of probe rows.
 * @param[in]     slots               Finalized hash table built over the left table.
 * @param[in]     capacity            Number of slots.
 * @param[in]     build_chunk_layouts `build_chunk_layouts[i]` is the i-th build chunk's column
 *                                    layout, indexed by a slot's chunk_idx.
 * @param[in,out] chunk_mask_ptrs     Mask base pointers for all build chunks, indexed by a slot's
 *                                    chunk_idx. `chunk_mask_ptrs[c][r]` is build chunk c row r.
 * @param[in]     bloom_filter        Optional build-side Bloom filter word array.
 * @param[in]     bloom_num_words     Number of 32-bit words in `bloom_filter`.
 */
extern "C" __global__ void semi_join_build_left_probe_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  SizeType num_probe_rows,
  hash_map::Slot const* slots,
  SizeType capacity,
  ColumnLayout const* build_chunk_layouts,
  uint8_t* const* chunk_mask_ptrs,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_probe_rows;
       row_idx += gridDim.x * blockDim.x) {
    uint32_t const hash = row_hash_probe(&probe_cols, nullptr, row_idx, row_idx);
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
        ColumnLayout const* build_cols = &build_chunk_layouts[slot.chunk_idx];
        // build = logical left. row_predicate(left = build, right = probe).
        if (row_predicate(build_cols, nullptr, slot.row_idx, slot.row_idx, &probe_cols, row_idx)) {
          chunk_mask_ptrs[slot.chunk_idx][slot.row_idx] = 1;
        }
      }
      slot_idx = (slot_idx + 1) % capacity;
    }
  }
}

}  // namespace dbcompiler
