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

#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cub/block/block_scan.cuh>

#include <cstdint>

namespace dbcompiler {

// The probe-side hasher (here probe == logical left) for keys.
extern "C" __device__ uint32_t row_hash_probe(void const* const* columns, SizeType row_idx);
// Key equality AND any residual predicate, in logical (left, right) order. A row is included in the
// output if and only if this function returns true.
extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         SizeType left_row_idx,
                                         void const* const* right_columns,
                                         SizeType right_row_idx);

/**
 * @brief Probe one left chunk against a right table with unique keys.
 *
 * The build side is one concatenated table (built with chunk_idx 0). For each probe (left) row the
 * kernel walks the table and breaks on the first matching build (right) row -- unique build keys
 * guarantee at most one match -- recording the pair `(probe_row, build_row)` into two parallel
 * output arrays compacted by a BlockScan + one atomicAdd per block. Unmatched probe rows are
 * dropped. Output has at most `num_probe_rows` rows.
 *
 * @param[in]     probe_columns     Interleaved column pointers for the probe (left) chunk.
 * @param[in]     num_probe_rows    Number of probe rows.
 * @param[in]     slots             Finalized hash table built over the concatenated right table.
 * @param[in]     capacity          Number of slots.
 * @param[in]     build_columns     Interleaved column pointers for the concatenated build table.
 * @param[out]    out_probe_indices Probe row index of each emitted pair (sized num_probe_rows).
 * @param[out]    out_build_indices Build row index of each emitted pair (sized num_probe_rows).
 * @param[in,out] out_count         Number of emitted pairs; must start at 0.
 * @param[in]     bloom_filter      Optional build-side Bloom filter word array.
 * @param[in]     bloom_num_words   Number of 32-bit words in `bloom_filter`.
 */
extern "C" __global__ void distinct_key_inner_join_probe_kernel(void const* const* probe_columns,
                                                                SizeType num_probe_rows,
                                                                hash_map::Slot const* slots,
                                                                SizeType capacity,
                                                                void const* const* build_columns,
                                                                SizeType* out_probe_indices,
                                                                SizeType* out_build_indices,
                                                                SizeType* out_count,
                                                                uint32_t const* bloom_filter,
                                                                SizeType bloom_num_words)
{
  using BlockScan = cub::BlockScan<SizeType, join_internal::block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ SizeType block_offset;

  for (SizeType base_idx = blockIdx.x * blockDim.x; base_idx < num_probe_rows;
       base_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_idx + threadIdx.x;

    bool matched               = false;
    SizeType matched_build_row = 0;
    if (row_idx < num_probe_rows) {
      uint32_t const hash = row_hash_probe(probe_columns, row_idx);
      // A negative Bloom answer means this probe key cannot be in the build, so skip the walk.
      if (bloom_filter == nullptr || bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
        uint16_t const hash16 = static_cast<uint16_t>(hash);
        SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
        while (true) {
          hash_map::Slot const slot = slots[slot_idx];
          if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }  // empty slot: miss
          if (slot.hash_value == hash16 &&
              row_predicate(probe_columns, row_idx, build_columns, slot.row_idx)) {
            matched           = true;
            matched_build_row = slot.row_idx;
            break;  // unique build keys: at most one match
          }
          slot_idx = (slot_idx + 1) % capacity;
        }
      }
    }

    SizeType thread_prefix;
    SizeType block_aggregate;
    BlockScan(scan_storage)
      .ExclusiveSum(static_cast<SizeType>(matched), thread_prefix, block_aggregate);

    if (threadIdx.x == 0) { block_offset = atomicAdd(out_count, block_aggregate); }
    __syncthreads();

    if (matched) {
      SizeType const output_idx     = block_offset + thread_prefix;
      out_probe_indices[output_idx] = row_idx;
      out_build_indices[output_idx] = matched_build_row;
    }
    __syncthreads();
  }
}

}  // namespace dbcompiler
