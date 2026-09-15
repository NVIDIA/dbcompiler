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
#include <rmm/resource_ref.hpp>

#include <cstdint>

namespace dbcompiler::join_common {

/**
 * @brief Exclusive prefix sum over a generic join's 64-bit per-block output counts.
 *
 * For each block `b`, writes `block_output_offsets[b] =
 * sum(block_output_counts[0..b-1])`, and places the grand total in the trailing entry
 * `block_output_offsets[num_blocks]`.
 *
 * The caller must provide `num_blocks + 1` output entries.
 *
 * @param[in]  block_output_counts  Device array of `num_blocks` per-block output counts.
 * @param[in]  num_blocks           Number of counts.
 * @param[out] block_output_offsets Device array of `num_blocks + 1` entries.
 * @param[in]  stream               CUDA stream used for the scan.
 * @param[in]  mr                   Device memory resource for temporary storage.
 */
void launch_block_offsets_scan(uint64_t const* block_output_counts,
                               SizeType num_blocks,
                               uint64_t* block_output_offsets,
                               rmm::cuda_stream_view stream,
                               rmm::device_async_resource_ref mr);

}  // namespace dbcompiler::join_common
