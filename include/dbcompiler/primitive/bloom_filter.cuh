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

#include <cstdint>

// A two-probe (k=2) Bloom filter over a uint32_t word array, used by the join probe kernels to
// reject probe rows that cannot match any build key before walking the hash table. The filter
// reuses the hash the join already computes, so it is correct exactly when the build and probe
// hashers agree on equal keys, the same invariant the hash table relies on.
//
// The word count is arbitrary (not restricted to a power of two). The tradeoff is that we need
// module operator instead of a bitmask, in exchange for a tighter, smaller filter. This choice is
// made because fitting the bloom filter into the L2 cache is more important than the slightly
// higher compute overhead.

namespace dbcompiler {

/**
 * @brief Derives two Bloom filter bit positions from a single 32-bit hash.
 *
 * Uses the original hash as h1 and a Fibonacci-hashed variant as h2 to index into a
 * `num_words`-word uint32_t array, giving two independent (word, bit) probes from one hash.
 *
 * @param[in]  hash       The input hash value.
 * @param[in]  num_words  Number of 32-bit words in the filter (must be > 0).
 * @param[out] word1      Word index for the first probe.
 * @param[out] bit1       Bit position within `word1`.
 * @param[out] word2      Word index for the second probe.
 * @param[out] bit2       Bit position within `word2`.
 */
__device__ inline void bloom_filter_positions(uint32_t hash,
                                              uint32_t num_words,
                                              uint32_t& word1,
                                              uint32_t& bit1,
                                              uint32_t& word2,
                                              uint32_t& bit2)
{
  uint32_t const h1 = hash;
  uint32_t const h2 = hash * 0x9E3779B1u;
  word1             = (h1 >> 5) % num_words;
  bit1              = h1 & 31u;
  word2             = (h2 >> 5) % num_words;
  bit2              = h2 & 31u;
}

/**
 * @brief Inserts a hash value into the Bloom filter by setting its two bits.
 *
 * Concurrent build threads can insert into the shared filter safely.
 *
 * @param[in,out] bloom_filter Pointer to the uint32_t word array.
 * @param[in]     num_words    Number of 32-bit words in the filter (must be > 0).
 * @param[in]     hash         The hash value to insert.
 */
__device__ inline void bloom_filter_insert(uint32_t* bloom_filter,
                                           uint32_t num_words,
                                           uint32_t hash)
{
  uint32_t word1, bit1, word2, bit2;
  bloom_filter_positions(hash, num_words, word1, bit1, word2, bit2);
  atomicOr(&bloom_filter[word1], 1u << bit1);
  atomicOr(&bloom_filter[word2], 1u << bit2);
}

/**
 * @brief Tests whether a hash value is present in the Bloom filter.
 *
 * @param[in] bloom_filter Pointer to the uint32_t word array.
 * @param[in] num_words    Number of 32-bit words in the filter (must be > 0).
 * @param[in] hash         The hash value to test.
 * @return `true` if possibly present (both bits set), `false` if definitely absent.
 */
__device__ inline bool bloom_filter_query(uint32_t const* bloom_filter,
                                          uint32_t num_words,
                                          uint32_t hash)
{
  uint32_t word1, bit1, word2, bit2;
  bloom_filter_positions(hash, num_words, word1, bit1, word2, bit2);
  return (bloom_filter[word1] & (1u << bit1)) && (bloom_filter[word2] & (1u << bit2));
}

}  // namespace dbcompiler
