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

// Table layout descriptors and their slot accessors, shared by host code, GPU kernels, NVRTC query
// fragments, and host kernels.

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/utilities/helper.hpp>

namespace dbcompiler {

/// Upper bound on the number of layout slots a single launch can address. Launch sites that pass a
/// layout by value assert their table stays within this cap, so the kernel does not use too much
/// constant memory. A column costs only the slots it needs, so this bounds the table's total buffer
/// count rather than its column count: an all-plain, non-nullable input fits 128 columns, since
/// each column needs only a single slot.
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
/// numbering. `make_slot_map` (`include/dbcompiler/codegen/slot_map.hpp`) is the single source of
/// truth for that assignment: the layout builder, both code generation backends, and operator
/// launch code all derive slot indices from it, so none of them can disagree about where a buffer
/// lives.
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

// --- Slot-indexed accessors -------------------------------------------------------------------
//
// `ColumnLayout` is addressed by slot index, never by column index: a column contributes only the
// slots it needs, so there is no stride to multiply by. The host resolves which slot holds a
// column's data, varlen, position list, or validity through `make_slot_map` and splices the
// resolved index into the emitted source.

/// Returns the global pointer held in layout slot `slot_idx`.
DBCOMPILER_HOST_DEVICE inline void const* slot_ptr(ColumnLayout const* cols, unsigned int slot_idx)
{ return cols->buffer_ptr[slot_idx]; }

/// Returns the base of slot `slot_idx`'s staged slice within the preloaded shared tile.
DBCOMPILER_HOST_DEVICE inline void const* preload_slot_ptr(ColumnLayout const* cols,
                                                           void const* shared_base,
                                                           unsigned int slot_idx)
{
  return static_cast<unsigned char const*>(shared_base) +
         (cols->shared_offset[slot_idx] & ~column_layout_alias_flag);
}

/// Whether slot `slot_idx`'s buffer was staged into the preloaded shared tile. The not-preloaded
/// sentinel carries the alias flag, so an aliased staged slot still reads as staged.
DBCOMPILER_HOST_DEVICE inline bool slot_is_preloaded(ColumnLayout const* cols,
                                                     unsigned int slot_idx)
{ return cols->shared_offset[slot_idx] != column_layout_not_preloaded; }

}  // namespace dbcompiler
