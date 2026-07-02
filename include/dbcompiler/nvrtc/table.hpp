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

// Table layout descriptors shared by host code, nvcc-compiled kernels, and NVRTC query
// fragments.

namespace dbcompiler {

/// Upper bound on the number of input columns supported by a single launch.
/// Launch sites that pass ColumnLayout by value assert their input stays within this cap.
constexpr unsigned column_layout_max_columns = 32;

/// Sentinel `shared_offset` for a column that is not preloaded into a shared tile; fragments read
/// such a column from its global base (`buffer_ptr`) instead.
constexpr unsigned int column_layout_not_preloaded = 0xFFFFFFFFu;

/// Whole-column compression metadata. `bit_width` is uniformly the bits per row and `min_val` is
/// used for the FOR-bitpack codec (0 for uncompressed columns).
struct CompressionMetadata {
  long long min_val;
  unsigned int bit_width;
};

/// Column layout passed to kernels and NVRTC fragments. All three arrays use the interleaved 4-slot
/// layout (data, varlen, position list, validity).
/// `buffer_ptr` is each buffer's global pointer; a compressed data buffer is payload only (its
/// codec header lives on the host), so the pointer already addresses the payload directly.
/// `shared_offset` is the byte offset of a preloaded buffer's slice from a shared-memory base (or
/// `column_layout_not_preloaded`).
/// `comp_metadata` is each buffer's compression metadata.
/// NOTE: If this is changed, the corresponding LLVM struct type in `src/llvm/column_access.cpp`
/// must also be updated.
struct ColumnLayout {
  void const* buffer_ptr[4 * column_layout_max_columns];
  unsigned int shared_offset[4 * column_layout_max_columns];
  CompressionMetadata comp_metadata[4 * column_layout_max_columns];
};

}  // namespace dbcompiler
