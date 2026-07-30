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

#include <dbcompiler/nvrtc/table.hpp>

namespace dbcompiler {

// --- Slot-indexed accessors -------------------------------------------------------------------
//
// `ColumnLayout` is addressed by slot index, never by column index: a column contributes only the
// slots it needs, so there is no stride to multiply by. The host resolves which slot holds a
// column's data, varlen, position list, or validity through `make_slot_map` and splices the
// resolved index into the emitted source.

/// Returns the global pointer held in layout slot `slot_idx`.
__device__ inline void const* slot_ptr(ColumnLayout const* cols, unsigned int slot_idx)
{ return cols->buffer_ptr[slot_idx]; }

/// Returns the base of slot `slot_idx`'s staged slice within the preloaded shared tile.
__device__ inline void const* preload_slot_ptr(ColumnLayout const* cols,
                                               void const* shared_base,
                                               unsigned int slot_idx)
{
  return static_cast<unsigned char const*>(shared_base) +
         (cols->shared_offset[slot_idx] & ~column_layout_alias_flag);
}

/// Whether slot `slot_idx`'s buffer was staged into the preloaded shared tile. The not-preloaded
/// sentinel carries the alias flag, so an aliased staged slot still reads as staged.
__device__ inline bool slot_is_preloaded(ColumnLayout const* cols, unsigned int slot_idx)
{ return cols->shared_offset[slot_idx] != column_layout_not_preloaded; }

}  // namespace dbcompiler
