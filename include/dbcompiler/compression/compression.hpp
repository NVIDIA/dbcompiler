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
 * FOR-bitpacking uses both fields; an unencoded node uses only `bit_width` (set to
 * `8 * elem_size` by the layout builder) so the TMA preload path can size its staging. Kept as the
 * first `CompressionMetadata` member so `min_val`/`bit_width` land at the offsets the device
 * decoders and LLVM mirror address.
 */
struct FixedWidthMetadata {
  long long min_val      = 0;  ///< FOR_BITPACK: whole-column reference (sign-extended into int64).
  unsigned int bit_width = 0;  ///< FOR_BITPACK / uncompressed: bits per row.
};

/// @brief Metadata variant for a run-length-encoded node.
struct RleMetadata {
  unsigned int num_runs = 0;  ///< Number of runs in the payload.
};

/**
 * @brief One codec-tree node's parameters, shared by host and device.
 *
 * Held on the host in the node's `EncodedSlot` and copied per slot into the device `ColumnLayout`.
 * A union of per-codec variants selected by the node's `CodecKind`: plain and FOR-bitpacked nodes
 * use `packed`, run-length-encoded ones use `rle`. Nothing tags which member is live, because the
 * spec already says.
 */
union CompressionMetadata {
  FixedWidthMetadata packed{};  ///< Plain / FOR-bitpacked.
  RleMetadata rle;              ///< Run-length encoded.
};

}  // namespace dbcompiler
