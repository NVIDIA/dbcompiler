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

namespace dbcompiler {

// xxHash32 constants.
inline constexpr unsigned int xxhash32_prime1 = 0x9E3779B1u;
inline constexpr unsigned int xxhash32_prime2 = 0x85EBCA77u;
inline constexpr unsigned int xxhash32_prime3 = 0xC2B2AE3Du;
inline constexpr unsigned int xxhash32_prime4 = 0x27D4EB2Fu;
inline constexpr unsigned int xxhash32_prime5 = 0x165667B1u;

/**
 * @brief Rotates a 32-bit value left by the given count.
 */
__device__ inline unsigned int xxhash32_rotl(unsigned int value, unsigned int count)
{ return (value << count) | (value >> (32 - count)); }

/**
 * @brief Applies the xxHash32 final avalanche mix to improve bit distribution.
 */
__device__ inline unsigned int xxhash32_avalanche(unsigned int hash)
{
  hash ^= hash >> 15;
  hash *= xxhash32_prime2;
  hash ^= hash >> 13;
  hash *= xxhash32_prime3;
  hash ^= hash >> 16;
  return hash;
}

/**
 * @brief Computes xxHash32 of a 32-bit value.
 *
 * @param[in] value The 32-bit value to hash
 * @param[in] seed  The hash seed
 * @return The 32-bit hash
 */
__device__ inline unsigned int xxhash32(unsigned int value, unsigned int seed)
{
  unsigned int acc = seed + xxhash32_prime5 + 4u;
  acc += value * xxhash32_prime3;
  acc = xxhash32_rotl(acc, 17) * xxhash32_prime4;
  return xxhash32_avalanche(acc);
}

/**
 * @brief Computes xxHash32 of a 64-bit value.
 *
 * Processes the value as two 32-bit halves (low then high).
 *
 * @param[in] value The 64-bit value to hash
 * @param[in] seed  The hash seed
 * @return The 32-bit hash
 */
__device__ inline unsigned int xxhash32(unsigned long long value, unsigned int seed)
{
  unsigned int acc = seed + xxhash32_prime5 + 8u;
  acc += static_cast<unsigned int>(value) * xxhash32_prime3;
  acc = xxhash32_rotl(acc, 17) * xxhash32_prime4;
  acc += static_cast<unsigned int>(value >> 32) * xxhash32_prime3;
  acc = xxhash32_rotl(acc, 17) * xxhash32_prime4;
  return xxhash32_avalanche(acc);
}

/**
 * @brief Resolves the character pointer for a string column value.
 *
 * Short strings (length <= short_string_inline_max_len) live inline in the upper 48 bits of the
 * word, so the returned pointer aliases the caller's `string_word`. Longer strings live in the
 * varlen buffer at the offset encoded in the word.
 *
 * @param[in] string_word Reference to the 8-byte StringView word (its address is used for inline
 *                        short strings, so it must outlive the returned pointer)
 * @param[in] varlen      Pointer to the column's varlen buffer
 * @return Pointer to the first character byte
 */
__device__ inline char const* string_chars(unsigned long long const& string_word,
                                           char const* varlen)
{
  if (string_length(string_word) <= short_string_inline_max_len) {
    return reinterpret_cast<char const*>(&string_word) + 2;
  }
  return varlen + string_offset(string_word);
}

/**
 * @brief Computes xxHash32 of a string column value.
 *
 * For short strings the character bytes are read inline from the fixed-width word. For long strings
 * the characters are read from the varlen buffer at the offset encoded in the word.
 *
 * @param[in] string_word The 8-byte StringView word (length in low 16 bits, data or offset above)
 * @param[in] varlen       Pointer to the column's varlen buffer
 * @param[in] seed         The hash seed
 * @return The 32-bit hash
 */
__device__ inline unsigned int xxhash32_string(unsigned long long string_word,
                                               char const* varlen,
                                               unsigned int seed)
{
  unsigned short const length = string_length(string_word);
  char const* data            = string_chars(string_word, varlen);

  unsigned int acc;
  unsigned int byte_pos = 0;

  // Multi-lane processing for inputs >= 16 bytes. These are always in the varlen buffer (length >
  // short_string_inline_max_len), so 4-byte aligned reads are safe.
  if (length >= 16) {
    unsigned int v1 = seed + xxhash32_prime1 + xxhash32_prime2;
    unsigned int v2 = seed + xxhash32_prime2;
    unsigned int v3 = seed;
    unsigned int v4 = seed - xxhash32_prime1;
    while (byte_pos + 16 <= length) {
      auto const* words = reinterpret_cast<unsigned int const*>(data + byte_pos);
      v1 += words[0] * xxhash32_prime2;
      v1 = xxhash32_rotl(v1, 13) * xxhash32_prime1;
      v2 += words[1] * xxhash32_prime2;
      v2 = xxhash32_rotl(v2, 13) * xxhash32_prime1;
      v3 += words[2] * xxhash32_prime2;
      v3 = xxhash32_rotl(v3, 13) * xxhash32_prime1;
      v4 += words[3] * xxhash32_prime2;
      v4 = xxhash32_rotl(v4, 13) * xxhash32_prime1;
      byte_pos += 16;
    }
    acc =
      xxhash32_rotl(v1, 1) + xxhash32_rotl(v2, 7) + xxhash32_rotl(v3, 12) + xxhash32_rotl(v4, 18);
  } else {
    acc = seed + xxhash32_prime5;
  }

  acc += static_cast<unsigned int>(length);

  // Remaining 4-byte chunks.
  while (byte_pos + 4 <= length) {
    unsigned int word;
    if (length > short_string_inline_max_len) {
      // Varlen buffer: 4-byte aligned.
      word = *reinterpret_cast<unsigned int const*>(data + byte_pos);
    } else {
      // Inline data: read bytes to avoid misaligned access.
      word = static_cast<unsigned int>(static_cast<unsigned char>(data[byte_pos])) |
             (static_cast<unsigned int>(static_cast<unsigned char>(data[byte_pos + 1])) << 8) |
             (static_cast<unsigned int>(static_cast<unsigned char>(data[byte_pos + 2])) << 16) |
             (static_cast<unsigned int>(static_cast<unsigned char>(data[byte_pos + 3])) << 24);
    }
    acc += word * xxhash32_prime3;
    acc = xxhash32_rotl(acc, 17) * xxhash32_prime4;
    byte_pos += 4;
  }

  // Remaining bytes.
  while (byte_pos < length) {
    acc += static_cast<unsigned int>(static_cast<unsigned char>(data[byte_pos])) * xxhash32_prime5;
    acc = xxhash32_rotl(acc, 11) * xxhash32_prime1;
    ++byte_pos;
  }

  return xxhash32_avalanche(acc);
}

/**
 * @brief Computes the FNV-1a hash of a string column value.
 *
 * For short strings the character bytes are read inline from the fixed-width word. For long strings
 * the characters are read from the varlen buffer at the offset encoded in the word.
 *
 * @param[in] string_word The 8-byte StringView word (length in low 16 bits, data or offset above)
 * @param[in] varlen       Pointer to the column's varlen buffer
 * @param[in] seed         The running hash to fold the characters into (use 2166136261u to start)
 * @return The 32-bit hash
 */
__device__ inline unsigned int fnv1a_string(unsigned long long string_word,
                                            char const* varlen,
                                            unsigned int seed)
{
  unsigned short const length = string_length(string_word);
  char const* data            = string_chars(string_word, varlen);
  unsigned int hash           = seed;
  for (unsigned int byte_idx = 0; byte_idx < length; ++byte_idx) {
    hash ^= static_cast<unsigned char>(data[byte_idx]);
    hash *= 16777619u;
  }
  return hash;
}

}  // namespace dbcompiler
