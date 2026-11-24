/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>

namespace dbcompiler::local_groupby_internal {

constexpr SizeType block_size    = 128;
constexpr SizeType max_grid_size = 10000;
// `preagg_min_rows_per_thread` guarantees the output size is much smaller than the input size.
constexpr SizeType preagg_min_rows_per_thread          = 100;
constexpr double varlen_compaction_row_ratio_threshold = 0.3;

}  // namespace dbcompiler::local_groupby_internal
