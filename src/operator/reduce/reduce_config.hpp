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

namespace dbcompiler {
namespace reduce_internal {

constexpr SizeType block_size        = 128;
constexpr SizeType max_grid_size     = 10000;
constexpr SizeType num_agg_locations = 32;
constexpr SizeType max_shared_bytes  = 16 * 1024;  // 16 KB safety cap for 32 * agg_state_size

static_assert(block_size % num_agg_locations == 0,
              "block_size must be divisible by num_agg_locations");
static_assert((num_agg_locations & (num_agg_locations - 1)) == 0,
              "num_agg_locations must be a power of two for the tree reduction");

}  // namespace reduce_internal
}  // namespace dbcompiler
