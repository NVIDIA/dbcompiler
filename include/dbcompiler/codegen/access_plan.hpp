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

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/types.hpp>

#include <optional>
#include <vector>

namespace dbcompiler {

/**
 * @brief How generated code reads one `ColumnLayout` slot at the operator's current row.
 *
 * Direct access: slot_idx = slots.data.
 * Position-list access: slot_idx = slots.pos_list, because the current row first reads an index
 * from the position list. The actual value buffer is identified separately by
 * `AccessPlan::data_slot`.
 */
struct SlotAccess {
  unsigned int slot_idx = 0;      ///< Index into the `ColumnLayout` arrays.
  bool preloaded        = false;  ///< Read from the staged shared slice at the tile-local row.
  CodecKind codec       = CodecKind::plain;  ///< Picks the decoder the read goes through.
};

/// Selects how a column's value at the current row is reached.
enum class AccessRoute {
  direct,           ///< The value lives in the data slot and is read there.
  gather_pos_list,  ///< Read an index from the position-list slot, then load `data_slot[index]`.
};

/**
 * @brief Resolved routing for reading one column's value at the operator's current row.
 *
 * This is the single routing decision shared by the LLVM IR backend (`DualIndexAccess`) and the
 * NVRTC source-text backend (`FragmentBuilder`), so the two cannot derive access differently for
 * the same column.
 */
struct AccessPlan {
  AccessRoute route = AccessRoute::direct;
  /// The slot addressed by the current row: the value for `direct`, the index into `data_slot`
  /// for `gather_pos_list`.
  SlotAccess row_slot;
  /// The column's data slot. Equals `row_slot.slot_idx` for `direct`; the gather base otherwise,
  /// where it is always read from global memory without decoding.
  unsigned int data_slot = 0;
  /// Slot holding the variable-length byte heap, or `no_slot` for a non-STRING column.
  unsigned int varlen_slot = no_slot;
  /// Slot holding the validity mask, or `no_slot` for a column whose type is not nullable.
  unsigned int validity_slot = no_slot;
};

/**
 * @brief Checks that descriptors are well formed, without asking whether they can be read.
 *
 * Well-formedness is a property of the descriptor itself, so it holds for every column of a table
 * whether or not anything reads it. Whether a backend can *emit* a read for a column is a separate
 * question, answered by `resolve_access` at the point of use: a table may legitimately contain a
 * column encoded in a way no fragment can decode, as long as no fragment reads it.
 *
 * @throw LogicError if a descriptor declares position-list encoding without a position list, or a
 *        preload index has no descriptor.
 *
 * @param[in] descriptors     One descriptor per column, in column order.
 * @param[in] preload_columns Indices of columns the operator stages into shared memory.
 */
void validate_column_descriptors(std::vector<ColumnDescriptor> const& descriptors,
                                 std::vector<SizeType> const& preload_columns);

/**
 * @brief Whether the backends can emit a read of a column in this shape.
 *
 * Supported shapes are a dense random-access value stream, or plain values reached through a
 * random-access position list.
 *
 * Answering without throwing is what lets plan lowering decide to decode a column instead of
 * refusing it, where it has somewhere to put the decode.
 *
 * @param[in] descriptor Description of the column. Need not be well formed.
 */
[[nodiscard]] bool is_directly_readable(ColumnDescriptor const& descriptor);

/**
 * @brief Resolves how one column is read at the operator's current row.
 *
 * A position-list-backed column maps its preload and codec state onto its position-list slot: the
 * indices are what the row addresses, and the values are gathered from the data slot behind them.
 * Any other column maps that state onto its data slot.
 *
 * The caller supplies the column's slot assignment rather than an index into its table, so this
 * cannot re-derive slot arithmetic of its own: `make_slot_map` stays the only place it lives.
 *
 * @throw LogicError if the descriptor declares position-list encoding without a position list, or
 *        needs a slot the assignment did not give it.
 * @throw NotImplementedError if `is_directly_readable` is false for the shape.
 *
 * @param[in] descriptor Description of the column.
 * @param[in] slots      The column's slot assignment, from `make_slot_map`.
 * @param[in] preloaded  Whether the operator stages this column into shared memory.
 *
 * @return The resolved access plan.
 */
[[nodiscard]] AccessPlan resolve_access(ColumnDescriptor const& descriptor,
                                        ColumnSlots const& slots,
                                        bool preloaded);

/**
 * @brief Resolves access plans for every column of a table.
 *
 * A column with no generated read gets `std::nullopt`. This lets unused columns keep unsupported
 * encodings while preserving column-index alignment.
 *
 * @param[in] descriptors     One descriptor per column, in column order.
 * @param[in] preload_columns Indices of columns the operator stages into shared memory.
 *
 * @return One optional plan per descriptor, in column order.
 */
[[nodiscard]] std::vector<std::optional<AccessPlan>> make_access_plans(
  std::vector<ColumnDescriptor> const& descriptors, std::vector<SizeType> const& preload_columns);

}  // namespace dbcompiler
