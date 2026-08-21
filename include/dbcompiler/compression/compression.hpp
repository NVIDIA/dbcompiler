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

namespace dbcompiler {

/**
 * @brief Metadata variant for a plain or FOR-bitpacked node.
 *
 * FOR-bitpacking uses both value fields; an unencoded node uses only `bit_width` (set to
 * `8 * elem_size` by the layout builder) so the TMA preload path can size its staging. Kept as the
 * first `CompressionMetadata` member so `min_val`/`bit_width` land at the offsets the device
 * decoders and LLVM mirror address.
 */
struct FixedWidthMetadata {
  long long min_val             = 0;  ///< FOR_BITPACK: whole-column reference (sign-extended).
  unsigned int bit_width        = 0;  ///< FOR_BITPACK / uncompressed: bits per row.
  unsigned int reserved = 0;  ///< Reserved for metadata alignment. Must be zero.
};

struct LinearMetadata {
  long long intercept           = 0;  ///< b in `b + slope * row`; the smallest residual.
  unsigned int bit_width        = 0;  ///< Bits per packed residual; 0 for an exactly linear column.
  unsigned int reserved = 0;  ///< Reserved for metadata alignment. Must be zero.
  long long slope               = 0;  ///< a in `a * row + b`; 0 degenerates to whole-column FOR.
};

/**
 * @brief Metadata variant for a DELTA_BITPACK node.
 *
 * The payload holds only the packed deltas, so the first element lives here. The layout the fields
 * describe is in `compression/delta_bitpack.hpp`.
 */
struct DeltaBitpackMetadata {
  unsigned long long base_value_bits = 0;  ///< Bit pattern of element 0 in the element's type.
  unsigned int bit_width             = 0;  ///< Bits per packed delta; 0 when every delta is zero.
  unsigned int reserved = 0;  ///< Reserved for metadata alignment. Must be zero.
  unsigned int num_values            = 0;  ///< Elements encoded; may exceed the row count.
};

/// @brief Metadata variant for a run-length-encoded node.
struct RleMetadata {
  unsigned int num_runs = 0;  ///< Number of runs in the payload.
};

union CompressionMetadata {
  FixedWidthMetadata packed{};            ///< Plain / FOR-bitpacked.
  DeltaBitpackMetadata delta_bitpack;     ///< Adjacent-delta bit-packed.
  RleMetadata rle;                        ///< Run-length encoded.
  LinearMetadata linear;                  ///< Referenced against a line; the widest variant.
};

}  // namespace dbcompiler
