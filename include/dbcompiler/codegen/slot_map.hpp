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

#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/types.hpp>

#include <vector>

namespace dbcompiler {

/// Marks a buffer a column does not have, so no slot is assigned for it.
inline constexpr unsigned int no_slot = 0xFFFFFFFFu;

/**
 * @brief Where one column's buffers land in the `ColumnLayout` arrays.
 *
 * A column contributes only the slots it actually needs: a varlen slot only for a STRING column, a
 * position-list slot only when its rows indirect through one, and a validity slot only when its
 * type is nullable. Absent buffers are `no_slot`.
 *
 * `data` is the only variable-sized slot range at the moment, so we have `num_data_slots`.
 * `varlen`, `pos_list`, and `validity` are currently zero or one slot. If these streams later
 * support an encoding with multiple slots, we will need to keep track of the number of slots for
 * those streams as well.
 */
struct ColumnSlots {
  unsigned int data           = no_slot;  ///< First slot of the value; `no_slot` never in practice.
  unsigned int num_data_slots = 0;        ///< Nodes in the value's codec tree, one slot each.
  unsigned int varlen         = no_slot;  ///< Variable-length byte heap, STRING columns only.
  unsigned int pos_list       = no_slot;  ///< Position list, when rows indirect through one.
  unsigned int validity       = no_slot;  ///< Validity mask, when the column's type is nullable.
};

/// A table's slot assignment: one entry per column, plus the total the layout must hold.
struct SlotMap {
  std::vector<ColumnSlots> columns;
  unsigned int num_slots = 0;
};

/**
 * @brief Assigns `ColumnLayout` slots to a table's columns.
 *
 * Slots are handed out in column order, and within a column in the canonical order the layout
 * builder fills them: the value's slots, then varlen, then position list, then validity. This
 * function is the single source of truth for that assignment -- the layout builder, both code
 * generation backends, and operator launch code all derive slot indices from it, so none of them
 * can disagree about where a buffer lives.
 *
 * Slot existence is a property of the schema, never of runtime state. In particular the validity
 * slot is keyed on `DataType::nullable()` and not on whether a mask has been materialized: a
 * nullable column with no mask keeps its slot and stores a null pointer in it. Keying on runtime
 * presence instead would let a mask appearing mid-pipeline shift every later column's slots out
 * from under an already-compiled kernel.
 *
 * @throw LogicError if the assignment does not fit the layout's slot capacity.
 *
 * @param[in] descriptors One descriptor per column, in column order.
 *
 * @return The per-column assignment and the total slot count.
 */
[[nodiscard]] SlotMap make_slot_map(std::vector<ColumnDescriptor> const& descriptors);

}  // namespace dbcompiler
