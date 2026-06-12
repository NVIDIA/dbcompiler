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

namespace dbcompiler::inner_join {

/**
 * @brief Exclusive prefix sum over the generic inner join's per-block match counts.
 *
 * For each block `b` writes the exclusive prefix `block_output_offsets[b] =
 * sum(block_match_counts[0..b-1])`, and places the grand total in the trailing entry
 * `block_output_offsets[num_blocks]`.
 *
 * Unlike the count and emit kernels, this scan invokes no caller-supplied JIT fragment
 * (`row_hash_probe` / `row_predicate`), so it is precompiled into the `dbcompiler` library and
 * launched directly rather than linked through the JIT module.
 *
 * @param[in]  block_match_counts   Device array of size `num_blocks` of per-block match counts.
 * @param[in]  num_blocks           Number of counts (the probe count/emit grid size).
 * @param[out] block_output_offsets Device array of size `num_blocks + 1`: entries `[0, num_blocks)`
 *                                  receive the exclusive prefix sum.
 * @param[in]  stream               CUDA stream the scan is launched on.
 * @param[in]  mr                   Device memory resource for CUB's temporary storage (async).
 */
void launch_block_offsets_scan(SizeType const* block_match_counts,
                               SizeType num_blocks,
                               SizeType* block_output_offsets,
                               rmm::cuda_stream_view stream,
                               rmm::device_async_resource_ref mr);

}  // namespace dbcompiler::inner_join
