/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

namespace dbcompiler::local_groupby_internal {

constexpr SizeType block_size        = 128;
constexpr SizeType max_grid_size     = 10000;
constexpr SizeType min_agg_locations = 32;
// `preagg_min_rows_per_thread` guarantees the output size is much smaller than the input size.
constexpr SizeType preagg_min_rows_per_thread          = 100;
constexpr double varlen_compaction_row_ratio_threshold = 0.3;

/// Computes how many independent state copies per group a block activates to spread atomic updates
/// across at least `min_agg_locations` slots while staying within `max_agg_locations` and
/// `thread_count`.
DBCOMPILER_HOST_DEVICE constexpr SizeType compute_agg_multiplication_factor(
  SizeType cardinality, SizeType max_agg_locations, SizeType thread_count)
{
  if (cardinality == 0) { return 1; }
  SizeType factor = divide_round_up(min_agg_locations, cardinality);
  if (factor > max_agg_locations / cardinality) { factor = max_agg_locations / cardinality; }
  if (factor > thread_count) { factor = thread_count; }
  if (factor < 1) { factor = 1; }
  return factor;
}

}  // namespace dbcompiler::local_groupby_internal
