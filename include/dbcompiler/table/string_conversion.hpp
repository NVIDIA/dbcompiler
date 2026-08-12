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
