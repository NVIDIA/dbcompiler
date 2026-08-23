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

#include <dbcompiler/table/column.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

namespace dbcompiler {

/**
 * @brief Converts an offset/chars representation on GPU to a dbcompiler string ColumnContents.
 *
 * Takes a device pointer to an array of N+1 offsets (where offset[i+1] - offset[i] is the
 * length of string i) and a device pointer to concatenated string bytes. Uses a two-pass GPU
 * kernel to compute the total varlen size, allocate an aligned varlen buffer, and build the
 * StringView words.
 *
 * Explicitly instantiated for OffsetType = int32_t and int64_t, matching cuDF's regular and
 * large-string offset representations.
 *
 * @tparam OffsetType The integer type of the offsets array (int32_t or int64_t)
 *
 * @param[in] d_offsets Device pointer to offsets array (N+1 entries)
 * @param[in] d_chars   Device pointer to concatenated string characters
 * @param[in] num_rows  Number of strings (N)
 * @param[in] stream    CUDA stream for kernel launches and allocations
 * @param[in] mr        Device memory resource for allocations
 * @return ColumnContents with data (StringView words) and varlen (long string payload)
 */
template <typename OffsetType>
ColumnContents convert_offsets_to_string_column(OffsetType const* d_offsets,
                                                char const* d_chars,
                                                SizeType num_rows,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr);

/**
 * @brief Result of converting dbcompiler StringViews to an offset/chars representation.
 */
struct OffsetCharsBuffers {
  std::unique_ptr<rmm::device_buffer> offsets;  ///< OffsetType[num_rows + 1] on device.
  std::unique_ptr<rmm::device_buffer> chars;    ///< Concatenated string bytes on device.
  std::size_t total_chars = 0;                  ///< Total character bytes.
};

/**
 * @brief Compacts the long-string bytes referenced by materialized StringView words.
 *
 * Copies only out-of-line bytes reachable from `string_views` into a fresh buffer and rewrites
 * their offsets in place. Inline strings remain unchanged. This turns views that borrow a source
 * varlen buffer into a self-contained data/varlen pair without copying unreachable source bytes.
 *
 * @param[in,out] string_views Device array of `num_rows` StringView words.
 * @param[in] num_rows Number of StringView words.
 * @param[in] source_varlen Varlen buffer referenced by long strings, or nullptr when none exists.
 * @param[in] validity Optional byte-per-row validity mask. Null rows are zeroed and copy no bytes.
 * @param[in] stream CUDA stream used for kernels and allocations.
 * @param[in] mr Device memory resource for the result and scratch storage.
 * @return Owning compacted varlen buffer, or nullptr when no long-string bytes are referenced.
 */
[[nodiscard]] std::unique_ptr<rmm::device_buffer> compact_string_varlen(
  void* string_views,
  SizeType num_rows,
  void const* source_varlen,
  void const* validity,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Plans one compaction of the varlen bytes referenced by a row range.
 *
 * @param[in] source_views Device array of StringView words to compact.
 * @param[in] indices      Device array mapping each of the `num_rows` output rows to its word in
 *                         `source_views`, or nullptr when row `i` reads `source_views[i]`
 *                         directly.
 * @param[in] num_rows     Number of output rows in the planned region.
 * @param[in] validity     Byte-per-row mask indexed by output row (row `i`, not `indices[i]`), or
 *                         nullptr for all-valid. Null rows contribute no bytes.
 * @param[in,out] total_size Device counter the region's total is added to with one atomic add;
 *                           zero it beforehand.
 * @param[in] stream       CUDA stream the plan kernel runs on.
 * @param[in] mr           Device memory resource for the returned block offsets.
 *
 * @return Per-block base offsets to pass to `scatter_compact_varlen` with the same views,
 * indices, and validity.
 */
[[nodiscard]] rmm::device_uvector<unsigned long long> plan_compact_varlen(
  void const* source_views,
  SizeType const* indices,
  SizeType num_rows,
  void const* validity,
  unsigned long long* total_size,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Executes a planned compaction by writing the output StringView words and the varlen bytes
 * they reference.
 *
 * Each output row's StringView word is always written: zero for null rows, the source word
 * verbatim for empty and inline strings, and a rewritten (length, `varlen_base` + region offset)
 * word for a long string, whose bytes are copied to that offset in `output_varlen`.
 *
 * @param[in] source_views  StringView words the plan used. May alias `output_views` for an in-place
 *                          rewrite.
 * @param[in] indices       Row-to-word mapping the plan used, or nullptr for direct indexing.
 * @param[out] output_views Device array one StringView word per output row is written to.
 * @param[in] num_rows      Number of output rows the plan used.
 * @param[in] validity      Output-row-indexed mask the plan used, or nullptr for all-valid.
 * @param[in] source_varlen Varlen buffer the source words' long-string offsets reference.
 * @param[out] output_varlen Buffer receiving the compacted bytes starting at `varlen_base`. May be
 *                           nullptr when the planned total is zero.
 * @param[in] varlen_base   Byte offset of this region within `output_varlen`. Must be 4-byte
 *                          aligned because payload bytes move as 4-byte words.
 * @param[in] block_offsets Plan result for these rows.
 * @param[in] stream        CUDA stream the scatter kernel runs on.
 */
void scatter_compact_varlen(void const* source_views,
                            SizeType const* indices,
                            void* output_views,
                            SizeType num_rows,
                            void const* validity,
                            void const* source_varlen,
                            void* output_varlen,
                            std::size_t varlen_base,
                            rmm::device_uvector<unsigned long long> const& block_offsets,
                            rmm::cuda_stream_view stream);

/**
 * @brief Converts dbcompiler StringViews on GPU to an offset/chars representation.
 *
 * Reads StringView words (8 bytes per row) and the associated varlen buffer, then produces an
 * array of N+1 cumulative offsets and a concatenated chars buffer. Uses a two-pass GPU approach:
 * lengths -> exclusive-scan -> scatter.
 *
 * Explicitly instantiated for OffsetType = int32_t and int64_t. cuDF conversion uses int32_t;
 * NVCOMP-Parquet dictionary pages use int64_t so their character stream is not limited to 2 GiB.
 *
 * @tparam OffsetType The integer type of the output offsets array (int32_t or int64_t)
 *
 * @param[in] d_views   Device pointer to StringView words (N entries)
 * @param[in] d_varlen  Device pointer to the long-string varlen buffer (may be nullptr)
 * @param[in] num_rows  Number of strings (N)
 * @param[in] stream    CUDA stream for kernel launches and allocations
 * @param[in] mr        Device memory resource for allocations
 * @return Offsets buffer, chars buffer, and total character count
 */
template <typename OffsetType>
OffsetCharsBuffers convert_string_column_to_offsets(unsigned long long const* d_views,
                                                    char const* d_varlen,
                                                    SizeType num_rows,
                                                    rmm::cuda_stream_view stream,
                                                    rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
