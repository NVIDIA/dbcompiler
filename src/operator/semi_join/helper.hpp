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

namespace dbcompiler::semi_join {

/**
 * @brief Compacts a byte mask into the indices of its set entries.
 *
 * Writes `row_idx` to `out_indices` for every `row_idx < num_rows` with `mask[row_idx] != 0`, and
 * stores the count in `out_count` (which the caller must pre-initialize to 0). A no-op when
 * `num_rows` is 0 or `mask` is null (leaving `out_count` untouched, i.e. 0). Output order is
 * unspecified.
 *
 * @param[in]  mask        Device byte mask of length `num_rows` (1 = selected), or null for none.
 * @param[in]  num_rows    Number of mask entries.
 * @param[out] out_indices Device buffer sized at least `num_rows` to receive selected indices.
 * @param[out] out_count   Device counter, pre-initialized to 0, receiving the number selected.
 * @param[in]  stream      CUDA stream the kernel is launched on.
 */
void launch_compact_mask(uint8_t const* mask,
                         SizeType num_rows,
                         SizeType* out_indices,
                         SizeType* out_count,
                         rmm::cuda_stream_view stream);

}  // namespace dbcompiler::semi_join
