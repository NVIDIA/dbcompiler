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

// Bit-packed residual unpackers and whole-column FOR decoders, shared by GPU kernels, NVRTC
// fragments, and host kernels.

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/utilities/helper.hpp>

namespace dbcompiler {

/// Unpacks the residual at `idx` from a 32-bit-codec packed stream (LSB-first, `bit_width` bits
/// per value). `packed_base` may point at shared (preload) or global (column start) memory.
DBCOMPILER_HOST_DEVICE inline unsigned int unpack_bitpacked_residual_i32(void const* packed_base,
                                                                         unsigned int bit_width,
                                                                         unsigned int idx)
{
  if (bit_width == 0) { return 0u; }
  unsigned int const* words          = static_cast<unsigned int const*>(packed_base);
  unsigned long long const bit_start = static_cast<unsigned long long>(idx) * bit_width;
  unsigned long long const word_idx  = bit_start >> 5;
  unsigned int const bit_in_word     = static_cast<unsigned int>(bit_start & 31ull);
  // A <=32-bit delta starting at any bit spans at most two words.
  unsigned long long const combined = static_cast<unsigned long long>(words[word_idx]) |
                                      (static_cast<unsigned long long>(words[word_idx + 1]) << 32);
  unsigned int const mask           = (bit_width >= 32) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
  return static_cast<unsigned int>(combined >> bit_in_word) & mask;
}

/// Unpacks the residual at `idx` from a 64-bit-codec packed stream. A <=64-bit residual at any bit
/// spans at most three 32-bit words; they are stitched with 64-bit arithmetic (no `__int128`): the
/// low two words cover all but the top `bit_in_word` bits, which come from the third word.
DBCOMPILER_HOST_DEVICE inline unsigned long long unpack_bitpacked_residual_i64(
  void const* packed_base, unsigned int bit_width, unsigned int idx)
{
  if (bit_width == 0) { return 0ull; }
  unsigned int const* words          = static_cast<unsigned int const*>(packed_base);
  unsigned long long const bit_start = static_cast<unsigned long long>(idx) * bit_width;
  unsigned long long const word_idx  = bit_start >> 5;
  unsigned int const bit_in_word     = static_cast<unsigned int>(bit_start & 31ull);
  unsigned long long const low_pair  = static_cast<unsigned long long>(words[word_idx]) |
                                       (static_cast<unsigned long long>(words[word_idx + 1]) << 32);
  unsigned long long result          = low_pair >> bit_in_word;
  unsigned int const carried_bits    = 64u - bit_in_word;  // valid bits from the low pair (33..64)
  // Pull the remaining high bits from the third word. carried_bits == 64 only when bit_in_word ==
  // 0, in which case bit_width <= 64 == carried_bits, so this branch (and the <<64) is never taken.
  if (bit_width > carried_bits) {
    result |= static_cast<unsigned long long>(words[word_idx + 2]) << carried_bits;
  }
  unsigned long long const mask = (bit_width >= 64) ? ~0ull : ((1ull << bit_width) - 1ull);
  return result & mask;
}

/// Decodes the full 32-bit FOR-bitpacked value `min + delta` at `idx`.
DBCOMPILER_HOST_DEVICE inline int decode_for_bitpack_i32(void const* packed_base,
                                                         long long min_val,
                                                         unsigned int bit_width,
                                                         unsigned int idx)
{
  unsigned int const delta = unpack_bitpacked_residual_i32(packed_base, bit_width, idx);
  return static_cast<int>(static_cast<unsigned int>(static_cast<int>(min_val)) + delta);
}

/// Decodes the full 64-bit FOR-bitpacked value `min + delta` at `idx`.
DBCOMPILER_HOST_DEVICE inline long long decode_for_bitpack_i64(void const* packed_base,
                                                               long long min_val,
                                                               unsigned int bit_width,
                                                               unsigned int idx)
{
  unsigned long long const delta = unpack_bitpacked_residual_i64(packed_base, bit_width, idx);
  return static_cast<long long>(static_cast<unsigned long long>(min_val) + delta);
}

// --- Slot-indexed decoders --------------------------------------------------------------------
//
// Callers resolve slot indices on the host and pass the payload base explicitly: `packed_base` is
// the slot's global pointer (`slot_ptr`) or its staged shared slice (`preload_slot_ptr`), and the
// whole-column `(min_val, bit_width)` always comes from the slot's codec metadata.

/// Decodes the 32-bit FOR-bitpacked value at `idx` from `packed_base`, using slot `slot_idx`'s
/// codec metadata.
DBCOMPILER_HOST_DEVICE inline int decode_for_bitpack_slot_i32(ColumnLayout const* cols,
                                                              void const* packed_base,
                                                              unsigned int slot_idx,
                                                              unsigned int idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[slot_idx];
  return decode_for_bitpack_i32(
    packed_base, metadata.packed.min_val, metadata.packed.bit_width, idx);
}

/// Decodes the 64-bit FOR-bitpacked value at `idx` from `packed_base`, using slot `slot_idx`'s
/// codec metadata.
DBCOMPILER_HOST_DEVICE inline long long decode_for_bitpack_slot_i64(ColumnLayout const* cols,
                                                                    void const* packed_base,
                                                                    unsigned int slot_idx,
                                                                    unsigned int idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[slot_idx];
  return decode_for_bitpack_i64(
    packed_base, metadata.packed.min_val, metadata.packed.bit_width, idx);
}

}  // namespace dbcompiler
