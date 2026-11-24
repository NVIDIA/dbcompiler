/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>

// Launch tuning constants shared by every join kernel (build + the three probe variants) and the
// operators that launch them.

namespace dbcompiler::join_internal {

inline constexpr SizeType block_size    = 128;
inline constexpr SizeType max_grid_size = 10000;

}  // namespace dbcompiler::join_internal
