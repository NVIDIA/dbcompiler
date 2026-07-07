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

namespace dbcompiler {
namespace filter_internal {

constexpr int block_size      = 128;
constexpr int warp_size       = 32;
constexpr int warps_per_block = block_size / warp_size;
constexpr int max_grid_size   = 80000;
constexpr int shared_output_buffer_size =
  block_size * 10;  // TODO: Tune this according to the architecture.
constexpr int shared_output_buffer_size_per_warp = shared_output_buffer_size / warps_per_block;

static_assert(block_size % warp_size == 0, "block_size must be divisible by warp_size");
static_assert(shared_output_buffer_size >= block_size,
              "shared output buffer must hold at least one iteration");
static_assert(shared_output_buffer_size % warps_per_block == 0,
              "shared output buffer must split evenly across warps");
static_assert(shared_output_buffer_size_per_warp >= warp_size,
              "per-warp shared output buffer must hold one full warp iteration");

}  // namespace filter_internal
}  // namespace dbcompiler
