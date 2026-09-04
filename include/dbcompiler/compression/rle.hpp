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

#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace dbcompiler {

// Whole-column run-length encoding: a three-node codec tree, so each stream is its own buffer and
// can carry an encoding of its own.
//
//   node 0  interior  -- no payload; `num_runs` in its `EncodedSlot::metadata`.
//   node 1  run_values: int64[num_runs]        -- one value per run.
//   node 2  run_ends  : SizeType[num_runs + 1] -- the run boundaries: entry `i` is run `i`'s first
//           row and run `i-1`'s exclusive end (an exclusive prefix sum of the run lengths), and
//           entry `num_runs` is the row count, which bounds the last run during lookup.
//
// Each payload buffer carries a 16 B tail pad so a run-oriented kernel's vectorized over-read stays
// in bounds, the property the two sections had when they shared one allocation.

// Pre-order offsets of the RLE tree's nodes. A node's `ColumnLayout` slot is the column's first
// data slot plus its offset, so these are also the slot offsets the run-oriented probe kernel
// addresses. `run_ends` sits at 2 only because `run_values` is a single node; a cascade under
// run_values would move it, which is why the peel checks rather than assumes.
constexpr unsigned int rle_node_offset       = 0;
constexpr unsigned int rle_run_values_offset = 1;
constexpr unsigned int rle_run_ends_offset   = 2;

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

// Minimum share of physical rows a random-access consumer must name before directly expanding all
// RLE rows is preferred over searching run boundaries for each named row.
constexpr SizeType rle_direct_decode_row_share_percent = 40;

/**
 * @brief Encodes a device-resident fixed-width column into a whole-column RLE tree on the device.
 *
 * Produces the three-node shape documented at the top of this header: run values and run
 * boundaries as separate streams, each in its own buffer, so either can later be encoded on its
 * own. Both leaves come out plain. All work runs on `stream`; only `num_runs` is read back to the
 * host to size the payloads. `T` is `int64_t` (covers INT64).
 *
 * @param[in] d_values  Device pointer to `num_rows` values of type `T`.
 * @param[in] num_rows  Number of values; must be positive.
 * @param[in] stream    CUDA stream for all work.
 * @param[in] mr        Device memory resource for the payloads and scratch.
 *
 * @return An owning `rle(plain,plain)` sequence: the interior node carrying
 *         `CompressionMetadata{.rle = {num_runs, num_rows}}` and an empty buffer, then the two
 *         payloads.
 *
 * @throw NotImplementedError if the data is so run-poor that the encoded streams would not be
 *        smaller than the dense layout (a dense fallback is not implemented yet).
 */
template <typename T>
EncodedSequence encode_rle(T const* d_values,
                           SizeType num_rows,
                           rmm::cuda_stream_view stream,
                           rmm::device_async_resource_ref mr);

/**
 * @brief Maps row indices to the run each falls in, over an RLE tree's run-boundary stream.
 *
 * Binary-searches `run_ends` for each `row_indices[i]` and writes the containing run's index,
 * yielding a position list into the run-values stream (so the dense gather can be deferred).
 *
 * @param[in] run_ends    The run-boundary payload: `SizeType[num_runs + 1]`.
 * @param[in] num_runs    Number of runs (from the interior node's `CompressionMetadata`).
 * @param[in] row_indices Device pointer to `count` row indices into the decoded column, or null to
 *                        map row `i` to itself, which is what a column with no position list needs.
 * @param[in] count       Number of rows to map; returns an empty vector when 0.
 * @param[in] stream      CUDA stream for all work.
 * @param[in] mr          Device memory resource for the output vector.
 *
 * @return Owning device vector holding `count` run indices, one per `row_indices`.
 */
rmm::device_uvector<SizeType> gather_rle_run_indices(SizeType const* run_ends,
                                                     unsigned int num_runs,
                                                     SizeType const* row_indices,
                                                     SizeType count,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr);

/**
 * @brief Decodes plain RLE streams into one dense value per row.
 *
 * Repeats `run_values[i]` over rows `[run_ends[i], run_ends[i + 1])`. Both input streams must be
 * plain.
 *
 * @param[in] run_ends   Run boundaries: `SizeType[num_runs + 1]`.
 * @param[in] run_values One value per run: `T[num_runs]`.
 * @param[in] num_runs   Number of runs.
 * @param[in] num_rows   Number of decoded rows.
 * @param[in] stream     CUDA stream for all work.
 * @param[in] mr         Device memory resource for the output.
 *
 * @return Owning buffer holding `num_rows` values of type `T`.
 */
template <typename T>
[[nodiscard]] Buffer decode_rle(SizeType const* run_ends,
                                T const* run_values,
                                SizeType num_runs,
                                SizeType num_rows,
                                rmm::cuda_stream_view stream,
                                rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
