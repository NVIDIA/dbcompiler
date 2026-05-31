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

#include <cstdint>
#include <type_traits>

// Note that this header is intentionally lightweight, because it is included in the LTOIR kernel
// translation units.

namespace dbcompiler::groupby {

struct alignas(8) Slot {
  uint16_t hash_value;
  uint16_t chunk_idx;
  SizeType row_idx;
};

inline constexpr Slot empty_slot{0xFFFFu, 0xFFFFu, 0xFFFFFFFFu};

static_assert(sizeof(Slot) == 8, "Slot must be 8 bytes for atomic CAS");
static_assert(alignof(Slot) == 8, "Slot must be 8-byte aligned for atomic CAS");
static_assert(std::is_trivially_copyable_v<Slot>, "Slot must be trivially copyable");

}  // namespace dbcompiler::groupby
