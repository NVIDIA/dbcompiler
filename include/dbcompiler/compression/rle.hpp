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
// maximal stretch of equal values; the column is stored as the per-run value, the per-run length,
// and a sparse set of per-warp start-row anchors that let a run-oriented probe kernel recover the
// absolute first row of each run without a full prefix scan at probe time.
//
//   Header (16 B): uint32 num_runs followed by the uint32 byte offsets of the three sections
//   (run_values, run_lengths, warp_start_row). 16 B keeps the run_values section that follows 8 B
//   aligned.
//   run_values   : int64[num_runs]            -- one value per run.
//   run_lengths  : SizeType[num_runs]         -- one length per run.
//   warp_start_row: SizeType[num_warps + 1]   -- exclusive-scan anchor at every runs_per_warp-th
//                   run (so warp_start_row[w] is the absolute first row of run w*runs_per_warp),
//                   with a trailing sentinel equal to num_rows.
//
// The header field byte offsets and the device-side decode helpers live in the NVRTC-includable
// `compression/rle_device.cuh`; this header owns the host encoder API and the launch geometry.

/// Header size in bytes; the run_values section begins immediately after it (8 B aligned).
constexpr std::size_t rle_header_bytes = 16;

// Launch geometry shared by the encoder (which samples warp_start_row every `rle_runs_per_warp`
// runs) and the run-oriented probe kernel (where one warp consumes `rle_runs_per_warp` runs, one
// per lane per item). `rle_runs_per_warp` must equal `rle_warp_size * rle_items_per_thread`.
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
 * All work runs on `stream`; only `num_runs` is read back to the host to size the blob. `T` is
 * `int64_t` (covers INT64). The encoder run-length-encodes the column, samples a per-warp
 * start-row anchor every `rle_runs_per_warp` runs, and assembles the self-describing blob.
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

}  // namespace dbcompiler
