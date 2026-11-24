/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>

#include <cuda/stream_ref>

#include <cstdint>

namespace dbcompiler {

// Seed buf_in with [0, 1, ..., num_rows - 1, sentinel, ...]. Any value >= num_rows works
// as a sentinel; using num_rows itself keeps it within SizeType regardless of type width.
//
void launch_init_indices(SizeType* indices,
                         SizeType num_rows,
                         SizeType pad_n_rows,
                         SizeType sentinel,
                         cuda::stream_ref stream);

}  // namespace dbcompiler
