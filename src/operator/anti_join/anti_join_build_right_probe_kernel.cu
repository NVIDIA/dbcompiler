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

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cub/block/block_scan.cuh>

#include <cstdint>

namespace dbcompiler {

// The probe-side hasher (here probe == logical left) for keys.
extern "C" __device__ uint32_t row_hash_probe(ColumnLayout const* cols,
                                              void const* shared_base,
                                              SizeType local_idx,
                                              SizeType global_idx);
// Key equality AND any residual predicate, in logical (left, right) order. A row is a match if and
// only if this function returns nonzero for some build row.
extern "C" __device__ uint32_t row_predicate(ColumnLayout const* left_cols,
                                             void const* left_shared,
                                             SizeType left_local_idx,
                                             SizeType left_global_idx,
                                             ColumnLayout const* right_cols,
                                             SizeType right_row_idx);

/**
 * @brief Probe one left chunk for left ANTI join with the hash table built on the right table.
 *
 * For each probe (left) row, walks the table and breaks on the first build (right) row whose
 * `row_predicate` returns true. A probe row is emitted if and only if it has NO such match -- the
 * complement of left semi join -- compacted into `out_indices` via a BlockScan + one atomicAdd per
 * block. Output has at most `num_probe_rows` entries since each non-matching probe row is emitted
 * once.
 *
 * Two things differ from the semi build-right kernel:
 *   1. The emitted predicate is `!matched`, guarded by the bounds check: out-of-range lanes have
 *      `matched == false`, so `!matched` alone would scatter garbage indices.
 *   2. A negative Bloom answer is a *guaranteed* non-match, so the row skips the (pointless) walk
 *      but is still emitted -- the opposite disposition from semi join, which drops it.
 *
 * @param[in]     probe_cols          Column layout of the probe (left) chunk.
 * @param[in]     num_probe_rows      Number of probe rows.
 * @param[in]     slots               Finalized hash table built over the right table.
 * @param[in]     capacity            Number of slots.
 * @param[in]     build_chunk_layouts Column layouts for all build chunks, indexed by a slot's
 *                                    chunk_idx.
 * @param[out]    out_indices         Compacted unmatched probe row indices.
 * @param[in,out] out_count           Number of unmatched probe rows; must start at 0.
 * @param[in]     bloom_filter        Optional build-side Bloom filter word array.
 * @param[in]     bloom_num_words     Number of 32-bit words in `bloom_filter`.
 */
extern "C" __global__ void anti_join_build_right_probe_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  SizeType num_probe_rows,
  hash_map::Slot const* slots,
  SizeType capacity,
  ColumnLayout const* build_chunk_layouts,
  SizeType* out_indices,
  SizeType* out_count,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words)
{
  using BlockScan = cub::BlockScan<SizeType, join_internal::block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ SizeType block_offset;

  // `base_idx` advances uniformly across the block, so every thread makes the same number of
  // collective BlockScan calls regardless of how its own probe walk diverged.
  for (SizeType base_idx = blockIdx.x * blockDim.x; base_idx < num_probe_rows;
       base_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_idx + threadIdx.x;

    bool matched = false;
    if (row_idx < num_probe_rows) {
      uint32_t const hash = row_hash_probe(&probe_cols, nullptr, row_idx, row_idx);
      // A negative Bloom answer means this probe key cannot be in the build, i.e. a guaranteed
      // non-match: skip the walk but leave `matched` false so the row is emitted below.
      if (bloom_filter == nullptr || bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
        uint16_t const hash16 = static_cast<uint16_t>(hash);
        SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
        while (true) {
          hash_map::Slot const slot = slots[slot_idx];
          if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }  // empty slot: miss
          if (slot.hash_value == hash16) {
            ColumnLayout const* build_cols = &build_chunk_layouts[slot.chunk_idx];
            if (row_predicate(&probe_cols, nullptr, row_idx, row_idx, build_cols, slot.row_idx)) {
              matched = true;
              break;  // one match disqualifies this probe row from the anti output
            }
          }
          slot_idx = (slot_idx + 1) % capacity;
        }
      }
    }

    // Left anti join: emit the probe row iff it had no match and within bounds.
    bool const selected = (row_idx < num_probe_rows) && !matched;

    SizeType thread_prefix;
    SizeType block_aggregate;
    BlockScan(scan_storage)
      .ExclusiveSum(static_cast<SizeType>(selected), thread_prefix, block_aggregate);

    if (threadIdx.x == 0) { block_offset = atomicAdd(out_count, block_aggregate); }
    __syncthreads();

    if (selected) { out_indices[block_offset + thread_prefix] = row_idx; }
    __syncthreads();
  }
}

}  // namespace dbcompiler
