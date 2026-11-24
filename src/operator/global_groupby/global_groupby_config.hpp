/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>

namespace dbcompiler::global_groupby_internal {

inline constexpr SizeType block_size    = 128;
inline constexpr SizeType max_grid_size = 10000;

}  // namespace dbcompiler::global_groupby_internal
