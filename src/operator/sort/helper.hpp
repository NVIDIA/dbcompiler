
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

#include <rmm/cuda_stream_view.hpp>

#include <cstdint>

namespace dbcompiler {

// Seed buf_in with [0, 1, ..., num_rows - 1, sentinel, ...]. Any value >= num_rows works
// as a sentinel; using num_rows itself keeps it within SizeType regardless of type width.
//
void launch_init_indices(SizeType* indices,
                         SizeType num_rows,
                         SizeType pad_n_rows,
                         SizeType sentinel,
                         rmm::cuda_stream_view stream);

}  // namespace dbcompiler
