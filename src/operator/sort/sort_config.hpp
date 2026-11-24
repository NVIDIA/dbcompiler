/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace dbcompiler {
namespace sort_internal {

constexpr int block_size      = 128;
constexpr int warp_size       = 32;
constexpr int warps_per_block = block_size / warp_size;

static_assert(block_size % warp_size == 0, "block_size must be divisible by warp_size");

}  // namespace sort_internal
}  // namespace dbcompiler
