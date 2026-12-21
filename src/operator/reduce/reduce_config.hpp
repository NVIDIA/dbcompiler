/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>

namespace dbcompiler {
namespace reduce_internal {

// The reduce kernel assigns thread blocks to TMA tiles, so a higher cap keeps every SM fed when
// tiles are small.
constexpr SizeType max_preload_grid_size = 80000;
// Each thread owns its own shared aggregate slot (per-row update is a plain add -- no atomics),
// tree-reduced at block end. The per-thread shared region is `block_size * agg_state_size`, so the
// state is capped at this many bytes (covers a scalar SUM or a small multi-aggregate state).
constexpr SizeType max_private_state_bytes = 128;

}  // namespace reduce_internal
}  // namespace dbcompiler
