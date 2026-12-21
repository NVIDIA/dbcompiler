/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace dbcompiler::global_groupby_internal {

inline constexpr uint64_t packed_key_sentinel = 0xFFFF'FFFF'FFFF'FFFFull;
inline constexpr std::size_t sector_bytes     = 32;

/**
 * @brief Returns the offset of the aggregate state within a packed slot.
 *
 * A packed slot is the 8-byte packed key followed by the state. The state starts right after the
 * key unless it must be aligned to 16 bytes, in which case 8 unused bytes separate the two.
 *
 * @param[in] state_alignment Alignment in bytes that the state requires, either 8 or 16.
 */
[[nodiscard]] DBCOMPILER_HOST_DEVICE constexpr std::size_t packed_state_offset(
  SizeType state_alignment)
{ return align_up(sizeof(hash_map::Slot), static_cast<std::size_t>(state_alignment)); }

/**
 * @brief Returns the size in bytes of one packed slot, which is also the stride between slots.
 *
 * The size is a multiple of `state_alignment`, so every state of a table that starts on that
 * alignment is aligned too.
 *
 * @param[in] state_size      Size in bytes of the aggregate state. Zero for a key-only table.
 * @param[in] state_alignment Alignment in bytes that the state requires, either 8 or 16.
 */
[[nodiscard]] DBCOMPILER_HOST_DEVICE constexpr std::size_t packed_slot_size(
  SizeType state_size, SizeType state_alignment)
{
  return packed_state_offset(state_alignment) +
         align_up(static_cast<std::size_t>(state_size), static_cast<std::size_t>(state_alignment));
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
