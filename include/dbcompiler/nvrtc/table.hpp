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

/// Sentinel `shared_offset` for a buffer that is not preloaded into a shared memory tile; fragments
/// read such a buffer from the global memory instead.
constexpr unsigned int column_layout_not_preloaded = 0xFFFFFFFFu;

/// MSB flag on `shared_offset` marking a slot that aliases an earlier slot's staged buffer (e.g.
/// columns sharing one position list): the low 31 bits hold the owning slice's offset, and
/// stage_tile must not issue a second copy. The not-preloaded sentinel above also carries this
/// bit, so "issue a copy for this slot" is exactly "flag bit clear". Real offsets are bounded by
/// the shared-memory tile size, far below this bit, and readers must mask it off before adding
/// the offset to the shared base.
constexpr unsigned int column_layout_alias_flag = 0x80000000u;

/// Whole-column compression metadata. `bit_width` is uniformly the bits per row and `min_val` is
/// used for the FOR-bitpack codec (0 for uncompressed columns).
/// NOTE: `bit_width` must be set for uncompressed buffers to enable TMA preloading.
struct CompressionMetadata {
  long long min_val;
  unsigned int bit_width;
};

/// Column layout passed to kernels and NVRTC fragments. All three arrays use the interleaved 4-slot
/// layout (data, varlen, position list, validity).
/// NOTE: If this is changed, the corresponding LLVM struct type in `src/llvm/column_access.cpp`
/// must also be updated.
struct ColumnLayout {
  // Each buffer's global pointer.
  // A compressed data buffer is payload only without any metadata.
  void const* buffer_ptr[4 * column_layout_max_columns];
  // The low 31 bits is the byte offset of a preloaded buffer's slice from a shared-memory base (or
  // `column_layout_not_preloaded`). The most significant bit (`column_layout_alias_flag`) marks
  // slots that share an earlier slot's staged buffer.
  unsigned int shared_offset[4 * column_layout_max_columns];
  // Each buffer's compression metadata.
  CompressionMetadata comp_metadata[4 * column_layout_max_columns];
};

}  // namespace dbcompiler
