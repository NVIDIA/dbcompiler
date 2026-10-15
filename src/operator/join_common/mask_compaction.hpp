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

namespace dbcompiler::join_common {

/**
 * @brief Selection polarity for `launch_compact_mask`.
 *
 * `match` selects the set entries (`mask[row] != 0`); `no_match` selects the clear entries
 * (`mask[row] == 0`). Left semi join compacts the matched build rows (`match`); left anti join
 * compacts the unmatched ones (`no_match`).
 */
enum class MaskPolarity { match, no_match };

/**
 * @brief Compacts a byte mask into the indices of the entries selected by `polarity`.
 *
 * Writes `row_idx` to `out_indices` for every `row_idx < num_rows` selected by `polarity` (`match`:
 * `mask[row_idx] != 0`; `no_match`: `mask[row_idx] == 0`), and stores the count in `out_count`
 * (which the caller must pre-initialize to 0). A no-op when `num_rows` is 0 or `mask` is null.
 * Output order is unspecified.
 *
 * @param[in]  mask        Device byte mask of length `num_rows` (1 = matched).
 * @param[in]  num_rows    Number of mask entries.
 * @param[out] out_indices Device buffer sized at least `num_rows` to receive selected indices.
 * @param[out] out_count   Device counter, pre-initialized to 0, receiving the number selected.
 * @param[in]  polarity    Whether to select matched (`match`) or unmatched (`no_match`) entries.
 * @param[in]  stream      CUDA stream the kernel is launched on.
 */
void launch_compact_mask(uint8_t const* mask,
                         SizeType num_rows,
                         SizeType* out_indices,
                         SizeType* out_count,
                         MaskPolarity polarity,
                         rmm::cuda_stream_view stream);

/// OR byte masks for the same row range, select by polarity, and add row_offset to output indices.
/// masks is a device array of num_masks device pointers, each with num_rows bytes. Null entries
/// represent all zeros. out_indices has capacity for num_rows entries; out_count starts at zero.
void launch_compact_merged_masks(uint8_t const* const* masks,
                                 SizeType num_masks,
                                 SizeType num_rows,
                                 SizeType row_offset,
                                 SizeType* out_indices,
                                 SizeType* out_count,
                                 MaskPolarity polarity,
                                 rmm::cuda_stream_view stream);

}  // namespace dbcompiler::join_common
