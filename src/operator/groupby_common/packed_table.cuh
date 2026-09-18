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

#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace dbcompiler::global_groupby_internal {

inline constexpr uint64_t packed_key_sentinel    = 0xFFFF'FFFF'FFFF'FFFFull;
inline constexpr std::size_t packed_state_offset = sizeof(hash_map::Slot);
inline constexpr std::size_t sector_bytes        = 32;

[[nodiscard]] DBCOMPILER_HOST_DEVICE constexpr std::size_t packed_slot_size(SizeType state_size)
{
  return packed_state_offset +
         align_up(static_cast<std::size_t>(state_size), alignof(hash_map::Slot));
}

[[nodiscard]] DBCOMPILER_HOST_DEVICE constexpr SizeType slots_per_sector(std::size_t slot_size)
{
  assert(slot_size > 0);
  return sector_bytes % slot_size == 0 ? static_cast<SizeType>(sector_bytes / slot_size) : 1u;
}

/**
 * @brief Returns the next open-addressing slot after one failed key comparison.
 *
 * Within one 32-byte sector, a Gray-code walk visits every slot before advancing by one sector.
 *
 * @pre `capacity` is positive and aligned to `slots_per_sector(slot_size)`.
 */
[[nodiscard]] DBCOMPILER_HOST_DEVICE constexpr SizeType next_slot_index(SizeType slot_idx,
                                                                        SizeType probe_count,
                                                                        SizeType capacity,
                                                                        std::size_t slot_size)
{
  SizeType const sector_slots = slots_per_sector(slot_size);
  assert(capacity > 0);
  assert(capacity % sector_slots == 0);
  SizeType const next_probe_count = probe_count + 1;
  if (probe_count % sector_slots == sector_slots - 1) {
    return (slot_idx + sector_slots) % capacity;
  }
  SizeType const gray_code_step = next_probe_count & -next_probe_count;
  return slot_idx ^ gray_code_step;
}

}  // namespace dbcompiler::global_groupby_internal
