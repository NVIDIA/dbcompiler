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

// Device-side whole-column RLE decode helpers, shared by the precompiled run-oriented probe kernel
// (and usable from JIT/NVRTC fragments). Only built-in integer types are used so the header stays
// a valid NVRTC include. The blob layout mirrors `compression/rle.hpp`; the header size and launch
// geometry constants live there, while the header field offsets below are the single source of
// truth for parsing the header.
//
// The accessor functions (`rle_run_value` / `rle_run_offset`) are the future-compression seam:
// today each section is a bare array indexed directly, but a later scheme only has to change the
// body of the matching accessor and the corresponding encoder section, leaving the blob tagged
// `Compression::RLE`, the header free of any codec tag, and the probe kernel branch-free.

namespace dbcompiler {

/// Byte offset of the uint32 `num_runs` field within the header.
constexpr unsigned int rle_num_runs_offset = 0;

/// Byte offset of the uint32 byte-offset of the `run_values` section.
constexpr unsigned int rle_run_values_offset_offset = 4;

/// Byte offset of the uint32 byte-offset of the `run_offsets` section.
constexpr unsigned int rle_run_offsets_offset = 8;

/// Reads a uint32 header field at `field_offset` bytes from the blob base.
__device__ inline unsigned int rle_header_u32(void const* blob, unsigned int field_offset)
{
  return *reinterpret_cast<unsigned int const*>(static_cast<unsigned char const*>(blob) +
                                                field_offset);
}

/// Number of runs in the column.
__device__ inline unsigned int rle_num_runs(void const* blob)
{ return rle_header_u32(blob, rle_num_runs_offset); }

/// Value of run `run_idx` (future-compression seam; today a bare int64 load).
__device__ inline long long rle_run_value(void const* blob, unsigned int run_idx)
{
  return reinterpret_cast<long long const*>(
    static_cast<unsigned char const*>(blob) +
    rle_header_u32(blob, rle_run_values_offset_offset))[run_idx];
}

/// Absolute first row of run `run_idx`. The `run_offsets` section is the exclusive prefix sum of
/// the run lengths with a trailing sentinel `run_offsets[num_runs] == num_rows`, so `run_idx`'s
/// rows span `[rle_run_offset(blob, run_idx), rle_run_offset(blob, run_idx + 1))`. Returned as
/// `unsigned int` to match the encoder's `SizeType` store.
__device__ inline unsigned int rle_run_offset(void const* blob, unsigned int run_idx)
{
  return reinterpret_cast<unsigned int const*>(
    static_cast<unsigned char const*>(blob) +
    rle_header_u32(blob, rle_run_offsets_offset))[run_idx];
}

}  // namespace dbcompiler
