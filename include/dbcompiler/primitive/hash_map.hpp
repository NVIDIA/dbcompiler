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

#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <type_traits>

// The open-addressed, linear-probing hash table shared by the groupby and join operators.

namespace dbcompiler::hash_map {

/**
 * @brief One slot of the open-addressed hash table.
 *
 * Stores a `(chunk_idx, row_idx)` reference back into the build columns rather than a copy of the
 * key, plus the low 16 bits of the key's hash for a cheap pre-filter on collision. An all-ones
 * slot (`empty_slot`) marks an unoccupied entry, so the whole table can be initialized with a
 * single `cudaMemset(0xFF)`.
 */
struct alignas(8) Slot {
  union {
    struct {
      uint16_t hash_value;
      uint16_t chunk_idx;
      SizeType row_idx;
    };
    uint64_t packed_key;
  };

  constexpr Slot() {}
  constexpr Slot(uint16_t h, uint16_t c, SizeType r) : hash_value(h), chunk_idx(c), row_idx(r) {}
  constexpr Slot(uint64_t p) : packed_key(p) {}
};

inline constexpr Slot empty_slot{0xFFFFu, 0xFFFFu, 0xFFFFFFFFu};

static_assert(sizeof(Slot) == 8, "Slot must be 8 bytes for atomic CAS");
static_assert(alignof(Slot) == 8, "Slot must be 8-byte aligned for atomic CAS");
static_assert(std::is_trivially_copyable_v<Slot>, "Slot must be trivially copyable");

/**
 * @brief Allocates the open-addressed hash table and initializes every slot to `empty_slot`.
 *
 * @param capacity  Number of slots to allocate.
 * @param stream    Stream used for the allocation and memset.
 * @param mr        Device memory resource used for the allocation.
 *
 * @return The slot array with all slots set to empty.
 */
std::unique_ptr<rmm::device_uvector<Slot>> alloc_init_hash_map(SizeType capacity,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr);

}  // namespace dbcompiler::hash_map
