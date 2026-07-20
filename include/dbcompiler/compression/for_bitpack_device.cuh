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

// Device-side whole-column FOR + bit-packing helpers, shared verbatim by the precompiled reduce
// kernel and the JIT (NVRTC) query fragments. Only built-in integer types are used (no `__int128`,
// which NVRTC rejects without an extra flag) so the header stays a valid NVRTC include. The blob
// layout mirrors `compression/for_bitpack.hpp`; keep both in sync.

#include <dbcompiler/nvrtc/table.cuh>

namespace dbcompiler {

/// Unpacks the raw delta at `idx` from a 32-bit-codec packed stream (LSB-first, `bit_width` bits
/// per value). `packed_base` may point at shared (preload) or global (column start) memory.
__device__ inline unsigned int for_bitpack_unpack_delta_i32(void const* packed_base,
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

/// Unpacks the raw delta at `idx` from a 64-bit-codec packed stream. A <=64-bit delta at any bit
/// spans at most three 32-bit words; they are stitched with 64-bit arithmetic (no `__int128`): the
/// low two words cover all but the top `bit_in_word` bits, which come from the third word.
__device__ inline unsigned long long for_bitpack_unpack_delta_i64(void const* packed_base,
                                                                  unsigned int bit_width,
                                                                  unsigned int idx)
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
__device__ inline int decode_for_bitpack_i32(void const* packed_base,
                                             long long min_val,
                                             unsigned int bit_width,
                                             unsigned int idx)
{
  unsigned int const delta = for_bitpack_unpack_delta_i32(packed_base, bit_width, idx);
  return static_cast<int>(static_cast<unsigned int>(static_cast<int>(min_val)) + delta);
}

/// Decodes the full 64-bit FOR-bitpacked value `min + delta` at `idx`.
__device__ inline long long decode_for_bitpack_i64(void const* packed_base,
                                                   long long min_val,
                                                   unsigned int bit_width,
                                                   unsigned int idx)
{
  unsigned long long const delta = for_bitpack_unpack_delta_i64(packed_base, bit_width, idx);
  return static_cast<long long>(static_cast<unsigned long long>(min_val) + delta);
}

/// Decodes a FOR-bitpacked value of type `T` at `local_idx` from column `col`'s staged shared
/// slice, using the whole-column `(min, bit_width)` from the codec descriptor. The unspecialized
/// primary traps; only `int` / `long long` are supported.
template <typename T>
__device__ inline T decode_for_bitpack_staged_data(ColumnLayout const* /*cols*/,
                                                   void const* /*shared_base*/,
                                                   unsigned int /*col*/,
                                                   unsigned int /*local_idx*/)
{
  __trap();
  return T{};
}

template <>
__device__ inline int decode_for_bitpack_staged_data<int>(ColumnLayout const* cols,
                                                          void const* shared_base,
                                                          unsigned int col,
                                                          unsigned int local_idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[4 * col];
  return decode_for_bitpack_i32(preload_column_data(cols, shared_base, col),
                                metadata.packed.min_val,
                                metadata.packed.bit_width,
                                local_idx);
}

template <>
__device__ inline long long decode_for_bitpack_staged_data<long long>(ColumnLayout const* cols,
                                                                      void const* shared_base,
                                                                      unsigned int col,
                                                                      unsigned int local_idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[4 * col];
  return decode_for_bitpack_i64(preload_column_data(cols, shared_base, col),
                                metadata.packed.min_val,
                                metadata.packed.bit_width,
                                local_idx);
}

/// Decodes a FOR-bitpacked value of type `T` at `global_idx` from column `col`'s global base
/// (`buffer_ptr`'s data slot `4*col`, which points straight at the packed words -- the blob is
/// payload only), for non-staged columns. Primary traps.
template <typename T>
__device__ inline T decode_for_bitpack_global_data(ColumnLayout const* /*cols*/,
                                                   unsigned int /*col*/,
                                                   unsigned int /*global_idx*/)
{
  __trap();
  return T{};
}

template <>
__device__ inline int decode_for_bitpack_global_data<int>(ColumnLayout const* cols,
                                                          unsigned int col,
                                                          unsigned int global_idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[4 * col];
  return decode_for_bitpack_i32(
    cols->buffer_ptr[4 * col], metadata.packed.min_val, metadata.packed.bit_width, global_idx);
}

template <>
__device__ inline long long decode_for_bitpack_global_data<long long>(ColumnLayout const* cols,
                                                                      unsigned int col,
                                                                      unsigned int global_idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[4 * col];
  return decode_for_bitpack_i64(
    cols->buffer_ptr[4 * col], metadata.packed.min_val, metadata.packed.bit_width, global_idx);
}

/// Decodes the FOR-bitpacked position-list entry for column `col` at logical row `idx`, returning
/// it as an unsigned position-list index.
__device__ inline unsigned int decode_for_bitpack_global_pos_list(ColumnLayout const* cols,
                                                                  unsigned int col,
                                                                  unsigned int idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[4 * col + 2];
  return static_cast<unsigned int>(decode_for_bitpack_i32(
    cols->buffer_ptr[4 * col + 2], metadata.packed.min_val, metadata.packed.bit_width, idx));
}

/// Decodes the FOR-bitpacked position-list entry for column `col` at tile-local row `local_idx`
/// from the column's staged position-list slice, returning it as an unsigned position-list index.
__device__ inline unsigned int decode_for_bitpack_staged_pos_list(ColumnLayout const* cols,
                                                                  void const* shared_base,
                                                                  unsigned int col,
                                                                  unsigned int local_idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[4 * col + 2];
  return static_cast<unsigned int>(
    decode_for_bitpack_i32(preload_column_pos_list(cols, shared_base, col),
                           metadata.packed.min_val,
                           metadata.packed.bit_width,
                           local_idx));
}

}  // namespace dbcompiler
