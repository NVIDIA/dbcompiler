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

#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/nvrtc/table.cuh>

namespace dbcompiler {

/**
 * @brief Compares two rows' string column entries for equality.
 *
 * Loads each row's 8-byte StringView word into a register. Short strings (length <=
 * short_string_inline_max_len) are compared in-register using a mask that ignores the padding bytes
 * beyond the logical string length. Long strings are resolved through the varlen buffer and
 * compared in 4-byte words over the zero-padded tail.
 *
 * @param[in] lhs_columns Left column pointer array
 * @param[in] lhs_col_idx Left column index
 * @param[in] lhs_row_idx Left row index
 * @param[in] rhs_columns Right column pointer array
 * @param[in] rhs_col_idx Right column index
 * @param[in] rhs_row_idx Right row index
 *
 * @return true if the two strings are byte-equal
 */
__device__ inline bool string_column_equal(void const* const* lhs_columns,
                                           unsigned int lhs_col_idx,
                                           unsigned int lhs_row_idx,
                                           void const* const* rhs_columns,
                                           unsigned int rhs_col_idx,
                                           unsigned int rhs_row_idx)
{
  auto const* lhs_views =
    static_cast<unsigned long long const*>(column_data(lhs_columns, lhs_col_idx));
  auto const* rhs_views =
    static_cast<unsigned long long const*>(column_data(rhs_columns, rhs_col_idx));
  unsigned long long const lhs_word = lhs_views[lhs_row_idx];
  unsigned long long const rhs_word = rhs_views[rhs_row_idx];
  unsigned short const length       = string_length(lhs_word);
  if (length != string_length(rhs_word)) { return false; }

  if (length <= short_string_inline_max_len) {
    // The mask covers the 2-byte length field plus `length` inline character bytes, i.e. the low
    // (16 + 8 * length) bits of the word on little-endian. At the inline maximum that is all 64
    // bits, so guard the shift to avoid undefined behavior.
    unsigned int const meaningful_bits = 16u + 8u * static_cast<unsigned int>(length);
    unsigned long long const mask =
      meaningful_bits >= 64u ? ~0ull : ((1ull << meaningful_bits) - 1ull);
    return (lhs_word & mask) == (rhs_word & mask);
  }

  // Long strings are 4-byte aligned and zero-padded, so compare in 4-byte words.
  auto const* lhs_words = reinterpret_cast<unsigned int const*>(
    column_varlen(lhs_columns, lhs_col_idx) + string_offset(lhs_word));
  auto const* rhs_words = reinterpret_cast<unsigned int const*>(
    column_varlen(rhs_columns, rhs_col_idx) + string_offset(rhs_word));
  unsigned int const num_words = (static_cast<unsigned int>(length) + 3) / 4;
  for (unsigned int word_idx = 0; word_idx < num_words; ++word_idx) {
    if (lhs_words[word_idx] != rhs_words[word_idx]) { return false; }
  }
  return true;
}

/**
 * @brief Three-way lexicographic comparison of two StringView words.
 *
 * When both strings are long (length > short_string_inline_max_len), compares in 4-byte words from
 * the varlen buffer using `__byte_perm` to byte-swap for correct lexicographic order on
 * little-endian. Otherwise compares byte by byte from the inline representation. The varlen
 * pointers are only dereferenced for long strings, so they may be nullptr for columns whose
 * strings are all inline.
 *
 * @param[in] lhs_word   Left 8-byte StringView word
 * @param[in] lhs_varlen Left varlen buffer base
 * @param[in] rhs_word   Right 8-byte StringView word
 * @param[in] rhs_varlen Right varlen buffer base
 *
 * @return -1 if lhs < rhs, 0 if equal, 1 if lhs > rhs
 */
__device__ inline int string_view_compare(unsigned long long lhs_word,
                                          char const* lhs_varlen,
                                          unsigned long long rhs_word,
                                          char const* rhs_varlen)
{
  unsigned short const lhs_length = string_length(lhs_word);
  unsigned short const rhs_length = string_length(rhs_word);
  unsigned short const min_length = lhs_length < rhs_length ? lhs_length : rhs_length;

  if (lhs_length > short_string_inline_max_len && rhs_length > short_string_inline_max_len) {
    // Both long: compare in 4-byte words from the 4-byte-aligned varlen buffers.
    auto const* lhs_words =
      reinterpret_cast<unsigned int const*>(lhs_varlen + string_offset(lhs_word));
    auto const* rhs_words =
      reinterpret_cast<unsigned int const*>(rhs_varlen + string_offset(rhs_word));
    unsigned int const full_words = static_cast<unsigned int>(min_length) / 4;
    for (unsigned int word_idx = 0; word_idx < full_words; ++word_idx) {
      unsigned int const lhs_chunk = lhs_words[word_idx];
      unsigned int const rhs_chunk = rhs_words[word_idx];
      if (lhs_chunk != rhs_chunk) {
        // Byte-swap so the most significant byte compares first (little-endian).
        unsigned int const lhs_swapped = __byte_perm(lhs_chunk, 0, 0x0123);
        unsigned int const rhs_swapped = __byte_perm(rhs_chunk, 0, 0x0123);
        return lhs_swapped < rhs_swapped ? -1 : 1;
      }
    }
    // Remaining bytes after the last full word.
    auto const* lhs_bytes = reinterpret_cast<unsigned char const*>(lhs_words);
    auto const* rhs_bytes = reinterpret_cast<unsigned char const*>(rhs_words);
    for (unsigned int byte_idx = full_words * 4; byte_idx < min_length; ++byte_idx) {
      if (lhs_bytes[byte_idx] != rhs_bytes[byte_idx]) {
        return lhs_bytes[byte_idx] < rhs_bytes[byte_idx] ? -1 : 1;
      }
    }
  } else {
    // At least one short string (length <= short_string_inline_max_len): compare byte by byte.
    // min_length is at most short_string_inline_max_len, so this loop is trivial.
    for (unsigned short byte_idx = 0; byte_idx < min_length; ++byte_idx) {
      unsigned char lhs_byte;
      unsigned char rhs_byte;
      if (lhs_length <= short_string_inline_max_len) {
        lhs_byte = static_cast<unsigned char>((lhs_word >> (16 + 8 * byte_idx)) & 0xFF);
      } else {
        lhs_byte = static_cast<unsigned char>(lhs_varlen[string_offset(lhs_word) + byte_idx]);
      }
      if (rhs_length <= short_string_inline_max_len) {
        rhs_byte = static_cast<unsigned char>((rhs_word >> (16 + 8 * byte_idx)) & 0xFF);
      } else {
        rhs_byte = static_cast<unsigned char>(rhs_varlen[string_offset(rhs_word) + byte_idx]);
      }
      if (lhs_byte != rhs_byte) { return lhs_byte < rhs_byte ? -1 : 1; }
    }
  }
  return lhs_length < rhs_length ? -1 : (lhs_length > rhs_length ? 1 : 0);
}

/**
 * @brief Three-way lexicographic comparison of string column entries.
 *
 * Loads each row's StringView word from the interleaved column pointer arrays and delegates to
 * `string_view_compare`.
 *
 * @param[in] lhs_columns Left column pointer array
 * @param[in] lhs_col_idx Left column index
 * @param[in] lhs_row_idx Left row index
 * @param[in] rhs_columns Right column pointer array
 * @param[in] rhs_col_idx Right column index
 * @param[in] rhs_row_idx Right row index
 *
 * @return -1 if lhs < rhs, 0 if equal, 1 if lhs > rhs
 */
__device__ inline int string_column_compare(void const* const* lhs_columns,
                                            unsigned int lhs_col_idx,
                                            unsigned int lhs_row_idx,
                                            void const* const* rhs_columns,
                                            unsigned int rhs_col_idx,
                                            unsigned int rhs_row_idx)
{
  auto const* lhs_views =
    static_cast<unsigned long long const*>(column_data(lhs_columns, lhs_col_idx));
  auto const* rhs_views =
    static_cast<unsigned long long const*>(column_data(rhs_columns, rhs_col_idx));
  return string_view_compare(lhs_views[lhs_row_idx],
                             column_varlen(lhs_columns, lhs_col_idx),
                             rhs_views[rhs_row_idx],
                             column_varlen(rhs_columns, rhs_col_idx));
}

/**
 * @brief ColumnLayout overload of string_column_equal.
 */
__device__ inline bool string_column_equal(ColumnLayout const* lhs_cols,
                                           unsigned int lhs_col_idx,
                                           unsigned int lhs_row_idx,
                                           ColumnLayout const* rhs_cols,
                                           unsigned int rhs_col_idx,
                                           unsigned int rhs_row_idx)
{
  return string_column_equal(
    lhs_cols->buffer_ptr, lhs_col_idx, lhs_row_idx, rhs_cols->buffer_ptr, rhs_col_idx, rhs_row_idx);
}

/**
 * @brief ColumnLayout overload of string_column_compare.
 */
__device__ inline int string_column_compare(ColumnLayout const* lhs_cols,
                                            unsigned int lhs_col_idx,
                                            unsigned int lhs_row_idx,
                                            ColumnLayout const* rhs_cols,
                                            unsigned int rhs_col_idx,
                                            unsigned int rhs_row_idx)
{
  return string_column_compare(
    lhs_cols->buffer_ptr, lhs_col_idx, lhs_row_idx, rhs_cols->buffer_ptr, rhs_col_idx, rhs_row_idx);
}

}  // namespace dbcompiler
