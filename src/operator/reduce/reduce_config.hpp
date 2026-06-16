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

#include <cstddef>

namespace dbcompiler {
namespace reduce_internal {

constexpr SizeType block_size    = 128;
constexpr SizeType max_grid_size = 10000;
// The compressed preload path grid-strides over TMA tiles, so it can usefully launch far more
// blocks than the plain path's row stride; a higher cap keeps every SM fed when tiles are small. It
// also folds more rows per tile, so a wider block extracts more per-tile parallelism than the plain
// path's 128.
constexpr SizeType max_preload_grid_size = 80000;
// Compile-time `__launch_bounds__` ceiling; the per-query block_size may only narrow below it.
constexpr SizeType block_size_ceiling = 256;
constexpr SizeType num_agg_locations  = 32;
// The preload path gives each thread its own shared aggregate slot (per-row update is a plain add
// -- no atomics, no contention), tree-reduced at block end. The per-thread shared region is
// `block_size * agg_state_size`, so the state is capped at this many bytes (covers a scalar SUM).
constexpr SizeType max_private_state_bytes = 16;
constexpr SizeType max_shared_bytes        = 16 * 1024;  // 16 KB safety cap for 32 * agg_state_size

// The TMA-preload sub-tile size is a per-query runtime value (`default_preload_tile_rows` in the
// public reduce.hpp, overridable via the ReduceOperator constructor) rather than a compile-time
// constant, so it is plumbed through launch_preload and passed to the preload kernel as the
// `tile_rows` argument. The ReduceOperator constructor enforces the multiple-of-128 alignment.

static_assert(block_size % num_agg_locations == 0,
              "block_size must be divisible by num_agg_locations");
static_assert((num_agg_locations & (num_agg_locations - 1)) == 0,
              "num_agg_locations must be a power of two for the tree reduction");

/// Rounds `value` up to the next multiple of `alignment`. Usable from host and device (the
/// constexpr is promoted to `__host__ __device__` by nvcc under --expt-relaxed-constexpr).
constexpr std::size_t align_up(std::size_t value, std::size_t alignment)
{ return (value + alignment - 1) / alignment * alignment; }

}  // namespace reduce_internal
}  // namespace dbcompiler
