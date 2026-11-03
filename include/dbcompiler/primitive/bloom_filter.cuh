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

// A word-blocked Bloom filter over a uint32_t word array, used by the join probe kernels to
// reject probe rows that cannot match any build key before walking the hash table. The filter
// reuses the hash the join already computes, so it is correct exactly when the build and probe
// hashers agree on equal keys, the same invariant the hash table relies on.
//
// Four bit positions share one word, so insertion needs one atomic OR and lookup reads one word.
// Positions may coincide. The word count is arbitrary (not restricted to a power of two).
// Word selection uses modulo rather than a bitmask.

namespace dbcompiler {

/**
 * @brief Returns the mask of up to four bits selected within a Bloom filter word.
 *
 * @param[in] hash The input hash value.
 * @return A nonzero mask. Repeated bit positions contribute only one set bit.
 */
__device__ inline uint32_t bloom_filter_mask(uint32_t hash)
{
  // Remix the hash so selecting a word does not also fix the bit positions within that word.
  hash ^= hash >> 16;
  hash *= 0x7feb352du;
  hash ^= hash >> 15;
  hash *= 0x846ca68bu;
  hash ^= hash >> 16;
  return (1u << (hash & 31u)) | (1u << ((hash >> 5) & 31u)) | (1u << ((hash >> 10) & 31u)) |
         (1u << ((hash >> 15) & 31u));
}

/**
 * @brief Inserts a hash value into the Bloom filter by setting up to four bits in one word.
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
  uint32_t const word_idx = (hash >> 5) % num_words;
  atomicOr(&bloom_filter[word_idx], bloom_filter_mask(hash));
}

/**
 * @brief Tests whether a hash value is present in the Bloom filter.
 *
 * @param[in] bloom_filter Pointer to the uint32_t word array.
 * @param[in] num_words    Number of 32-bit words in the filter (must be > 0).
 * @param[in] hash         The hash value to test.
 * @return `true` if possibly present (all selected bits set), `false` if definitely absent.
 */
__device__ inline bool bloom_filter_query(uint32_t const* bloom_filter,
                                          uint32_t num_words,
                                          uint32_t hash)
{
  uint32_t const word_idx = (hash >> 5) % num_words;
  uint32_t const mask     = bloom_filter_mask(hash);
  return (bloom_filter[word_idx] & mask) == mask;
}

}  // namespace dbcompiler
