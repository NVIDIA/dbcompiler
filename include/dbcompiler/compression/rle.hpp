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

#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>

namespace dbcompiler {

// Self-describing whole-column run-length-encoding (RLE) blob layout (little-endian). A run is a
// maximal stretch of equal values; the column is stored as the per-run value and the per-run
// absolute start-row offset, so a run-oriented probe kernel recovers each run's row span directly
// -- `[run_offsets[r], run_offsets[r + 1])` -- without a prefix scan or per-warp anchors at probe
// time.
//
//   Header (16 B): uint32 num_runs followed by the uint32 byte offsets of the two sections
//   (run_values, run_offsets). 16 B keeps the run_values section that follows 8 B aligned.
//   run_values  : int64[num_runs]        -- one value per run.
//   run_offsets : SizeType[num_runs + 1] -- each run's absolute first row (an exclusive prefix sum
//                 of the run lengths), with a trailing sentinel equal to num_rows.
//
// The header field byte offsets and the device-side decode helpers live in the NVRTC-includable
// `compression/rle_device.cuh`; this header owns the host encoder API and the launch geometry.

/// Header size in bytes; the run_values section begins immediately after it (8 B aligned).
constexpr std::size_t rle_header_bytes = 16;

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
 * @brief Encodes a device-resident fixed-width column into a whole-column RLE blob on the device.
 *
 * The blob uses the self-describing `Compression::RLE` layout documented at the top of this header.
 * All work runs on `stream`; only `num_runs` is read back to the host to size the blob. `T` is
 * `int64_t` (covers INT64).
 *
 * @param[in] d_values  Device pointer to `num_rows` values of type `T`.
 * @param[in] num_rows  Number of values; must be positive.
 * @param[in] stream    CUDA stream for all work.
 * @param[in] mr        Device memory resource for the blob and scratch.
 *
 * @return Owning device buffer holding the self-describing blob.
 *
 * @throw NotImplementedError if the data is so run-poor that the RLE blob would not be smaller than
 *        the dense layout (a dense fallback is not implemented yet).
 */
template <typename T>
std::unique_ptr<rmm::device_buffer> encode_rle(T const* d_values,
                                               SizeType num_rows,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr);

/**
 * @brief Randomly decodes a whole-column RLE blob at a set of row indices.
 *
 * Gathers only the requested rows rather than expanding the whole column: for each `row_indices[i]`
 * it binary-searches the monotonically increasing `run_offsets` to find the containing run and
 * writes that run's value to `output[i]`, with no per-run length scan. This makes it cheap to
 * materialize an RLE-encoded carried column for just the rows a selective join keeps. All work runs
 * on `stream`; `T` is `int64_t` (covers INT64).
 *
 * @param[in] blob        Device pointer to a self-describing RLE blob produced by `encode_rle`.
 * @param[in] row_indices Device pointer to `count` row indices into the decoded column.
 * @param[in] count       Number of rows to gather; returns an empty buffer when 0.
 * @param[in] stream      CUDA stream for all work.
 * @param[in] mr          Device memory resource for the gathered output buffer.
 *
 * @return Owning device buffer holding `count` dense values of type `T`, one per `row_indices`.
 */
template <typename T>
std::unique_ptr<rmm::device_buffer> gather_decode_rle(void const* blob,
                                                      SizeType const* row_indices,
                                                      SizeType count,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
