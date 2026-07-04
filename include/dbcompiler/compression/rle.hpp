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

#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace dbcompiler {

// Whole-column run-length-encoding (RLE) payload layout (little-endian). The blob holds only the
// payload; the header field (num_runs) lives on the host in the `Buffer`'s `CodecHeader`. Both
// sections start at fixed offsets derived from num_runs alone:
//
//   run_values  : int64[num_runs]        -- one value per run, at byte offset 0.
//   run_offsets : SizeType[num_runs + 1] -- each run's absolute first row (an exclusive prefix sum
//                 of the run lengths), with a trailing sentinel equal to num_rows, right after
//                 run_values plus a 16 B tail pad so a run-oriented kernel's over-read stays in
//                 bounds.

/**
 * @brief Byte offset of the `run_offsets` section within a stripped RLE payload.
 *
 * `run_values` (int64[num_runs]) sits at offset 0, so `run_offsets` follows it. This is the single
 * source of truth for the stripped layout, shared by the encoder, the probe operator, and the
 * materialize path so the `num_runs * sizeof(int64)` offset is not duplicated.
 */
constexpr std::size_t rle_run_offsets_offset(unsigned int num_runs)
{ return static_cast<std::size_t>(num_runs) * sizeof(int64_t); }

/// Base pointers into a stripped RLE payload's two sections, derived from `num_runs`.
struct RleSectionPointers {
  long long const* run_values;  ///< int64[num_runs], one value per run.
  SizeType const* run_offsets;  ///< SizeType[num_runs + 1], each run's absolute first row.
};

/// Resolves both section base pointers of a stripped RLE payload from its base and `num_runs`.
inline RleSectionPointers rle_section_pointers(void const* blob, unsigned int num_runs)
{
  auto const* base = static_cast<unsigned char const*>(blob);
  return {reinterpret_cast<long long const*>(base),
          reinterpret_cast<SizeType const*>(base + rle_run_offsets_offset(num_runs))};
}

// Launch geometry shared by the run-oriented probe kernel (where one warp consumes
// `rle_runs_per_warp` runs, one per lane per item). `rle_runs_per_warp` must equal
// `rle_warp_size * rle_items_per_thread`.
constexpr int rle_warp_size          = 32;
constexpr int rle_items_per_thread   = 4;
constexpr SizeType rle_runs_per_warp = rle_warp_size * rle_items_per_thread;

// Probe launch geometry, shared by the precompiled run-oriented probe kernel (compiled to LTO IR,
// where the per-warp WarpScan temp storage is laid out one slot per warp) and the operator that
// launches it through cuLaunchKernel. The block is a whole number of warps.
constexpr int rle_probe_warps_per_block = 4;
constexpr int rle_probe_block_size      = rle_warp_size * rle_probe_warps_per_block;

/**
 * @brief Encodes a device-resident fixed-width column into a whole-column RLE payload on the
 * device.
 *
 * The blob uses the payload-only `Compression::RLE` layout documented at the top of this header.
 * All work runs on `stream`; only `num_runs` is read back to the host to size the blob (and
 * returned in the `CodecHeader`). `T` is `int64_t` (covers INT64).
 *
 * @param[in] d_values  Device pointer to `num_rows` values of type `T`.
 * @param[in] num_rows  Number of values; must be positive.
 * @param[in] stream    CUDA stream for all work.
 * @param[in] mr        Device memory resource for the blob and scratch.
 *
 * @return An owning `Compression::RLE` buffer holding the payload-only blob, with its
 *         `CodecHeader{num_runs}` attached.
 *
 * @throw NotImplementedError if the data is so run-poor that the RLE blob would not be smaller than
 *        the dense layout (a dense fallback is not implemented yet).
 */
template <typename T>
Buffer encode_rle(T const* d_values,
                  SizeType num_rows,
                  rmm::cuda_stream_view stream,
                  rmm::device_async_resource_ref mr);

/**
 * @brief Randomly decodes a stripped whole-column RLE payload at a set of row indices.
 *
 * Gathers only the requested rows rather than expanding the whole column: for each `row_indices[i]`
 * it binary-searches the `run_offsets` to find the containing run and writes the run's value to
 * `output[i]`.
 *
 * @param[in] blob        Payload-only RLE blob base (run_values at offset 0, run_offsets after).
 * @param[in] num_runs    Number of runs (from the host-cached `CodecHeader`).
 * @param[in] row_indices Device pointer to `count` row indices into the decoded column.
 * @param[in] count       Number of rows to gather; returns an empty buffer when 0.
 * @param[in] stream      CUDA stream for all work.
 * @param[in] mr          Device memory resource for the gathered output buffer.
 *
 * @return Owning device buffer holding `count` dense values of type `T`, one per `row_indices`.
 */
template <typename T>
std::unique_ptr<rmm::device_buffer> gather_decode_rle(void const* blob,
                                                      unsigned int num_runs,
                                                      SizeType const* row_indices,
                                                      SizeType count,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
