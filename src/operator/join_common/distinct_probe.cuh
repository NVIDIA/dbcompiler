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
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cstdint>

namespace dbcompiler {

extern "C" __device__ uint32_t row_hash_probe(ColumnLayout const* cols,
                                              void const* shared_base,
                                              SizeType local_idx,
                                              SizeType global_idx);
extern "C" __device__ uint32_t row_predicate(ColumnLayout const* probe_cols,
                                             void const* probe_shared,
                                             SizeType probe_local_idx,
                                             SizeType probe_global_idx,
                                             ColumnLayout const* build_cols,
                                             SizeType build_row_idx);

namespace join_common {

struct DistinctProbeResult {
  bool matched;
  SizeType build_row_idx;
};

/**
 * @brief Finds the one matching build row for a probe row whose build keys are unique.
 */
__device__ __forceinline__ DistinctProbeResult
find_distinct_build_row(ColumnLayout const* probe_cols,
                        void const* shared_base,
                        SizeType local_idx,
                        SizeType global_idx,
                        hash_map::Slot const* slots,
                        SizeType capacity,
                        ColumnLayout const* build_cols,
                        uint32_t const* bloom_filter,
                        SizeType bloom_num_words,
                        SizeType missing_build_row)
{
  uint32_t const hash = row_hash_probe(probe_cols, shared_base, local_idx, global_idx);
  if (bloom_filter != nullptr && !bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
    return {false, missing_build_row};
  }

  uint16_t const hash16 = static_cast<uint16_t>(hash);
  SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
  while (true) {
    hash_map::Slot const slot = slots[slot_idx];
    if (slot.row_idx == hash_map::empty_slot.row_idx) { return {false, missing_build_row}; }
    if (slot.hash_value == hash16 &&
        row_predicate(probe_cols, shared_base, local_idx, global_idx, build_cols, slot.row_idx)) {
      return {true, slot.row_idx};
    }
    ++slot_idx;
    if (slot_idx == capacity) { slot_idx = 0; }
  }
}

}  // namespace join_common
}  // namespace dbcompiler
