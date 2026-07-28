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

#include <dbcompiler/compression/compression.hpp>

namespace dbcompiler {

/// Upper bound on the number of `ColumnLayout` slots a single launch can address. Launch sites
/// that pass ColumnLayout by value assert their input stays within this cap. A column costs only
/// the slots it needs, so this bounds the table's total buffer count rather than its column count:
/// an all-plain, non-nullable input fits 128 columns where the old fixed four-slot stride fit 32.
/// Raising it is the only knob for a table that does not fit, at 28 bytes of kernel parameter
/// space per slot against the 4 KB limit.
constexpr unsigned int column_layout_max_slots = 128;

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

/// Column layout passed to kernels and NVRTC fragments. The three parallel arrays are indexed by
/// slot, one slot per buffer, and a column contributes only the slots it needs.
///
/// A table's slots are handed out in column order, and within a column in the canonical order the
/// layout builder fills them: the value's slots, then varlen (STRING only), then the position list
/// (only when rows indirect through one), then validity (only when the type is nullable). Slot
/// existence is a property of the schema, never of runtime state: a nullable column with no
/// materialized mask keeps its slot and stores a null pointer in it.
///
/// INVARIANT: a value's slots are consecutive and ordered by its codec tree's depth-first pre-order
/// numbering, so a node's slot is `data_base + preorder_offset` and nothing stores per-node slot
/// indices. Today every value is a single plain node, so a value occupies exactly one slot.
///
/// `make_slot_map` (`include/dbcompiler/codegen/slot_map.hpp`) is the single source of truth for
/// that assignment: the layout builder, both code generation backends, and operator launch code all
/// derive slot indices from it, so none of them can disagree about where a buffer lives.
///
/// NOTE: If this is changed, the corresponding LLVM struct type in `src/llvm/column_access.cpp`
/// must also be updated. `layout_contract_test.cpp` pins the two together.
struct ColumnLayout {
  // Each buffer's global pointer.
  // A compressed data buffer is payload only without any metadata.
  void const* buffer_ptr[column_layout_max_slots];
  // The low 31 bits is the byte offset of a preloaded buffer's slice from a shared-memory base (or
  // `column_layout_not_preloaded`). The most significant bit (`column_layout_alias_flag`) marks
  // slots that share an earlier slot's staged buffer.
  unsigned int shared_offset[column_layout_max_slots];
  // Each buffer's compression metadata.
  CompressionMetadata comp_metadata[column_layout_max_slots];
  // Slots in use; entries at or beyond it hold no buffer. Kernels that walk every buffer (tile
  // staging) iterate this rather than deriving a slot count from the column count.
  unsigned int num_slots;
};

}  // namespace dbcompiler
