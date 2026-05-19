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

/**
 * @brief Fills `out` with int32 values uniformly distributed in [0, `max_value`).
 *
 * Deterministic for a given (`num_rows`, `max_value`, `seed`) triple, so the same call
 * always produces the same sequence. Uses a simple per-row FNV1A-based PRNG: fast and good
 * enough for synthetic benchmark inputs, but not suitable for statistical analysis.
 *
 * @param[out] out       Device pointer to write `num_rows` int32 values into.
 * @param[in]  num_rows  Number of values to generate; a value of 0 is a no-op.
 * @param[in]  max_value Exclusive upper bound; must be > 0.
 * @param[in]  seed      PRNG seed; same seed yields the same sequence.
 * @param[in]  stream    CUDA stream on which the generator kernel is launched.
 */
void generate_uniform_int32(
  int32_t* out, SizeType num_rows, int32_t max_value, uint64_t seed, rmm::cuda_stream_view stream);

}  // namespace dbcompiler
