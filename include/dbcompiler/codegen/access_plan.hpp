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
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/types.hpp>

#include <vector>

namespace dbcompiler {

/**
 * @brief How generated code reads one `ColumnLayout` slot at the operator's current row.
 */
struct SlotAccess {
  unsigned int slot_idx = 0;      ///< Index into the `ColumnLayout` arrays.
  bool preloaded        = false;  ///< Read from the staged shared slice at the tile-local row.
  bool bitpacked        = false;  ///< FOR-bitpack decode on read.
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
 * @throw NotImplementedError for encodings no backend can emit yet: a compressed data buffer read
 *        through a position list, or a codec other than `FOR_BITPACK` on a buffer.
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
 * @param[in] descriptors     One descriptor per column, in column order.
 * @param[in] preload_columns Indices of columns the operator stages into shared memory.
 *
 * @return One plan per descriptor, in column order.
 */
[[nodiscard]] std::vector<AccessPlan> make_access_plans(
  std::vector<ColumnDescriptor> const& descriptors, std::vector<SizeType> const& preload_columns);

/**
 * @brief Builds access plans from the emitters' compact index-set form.
 *
 * A column in `pos_list_columns` maps its `preload_columns`/`bitpacked_columns` membership onto its
 * position-list slot; any other column maps it onto its data slot.
 *
 * The types are not decoration: slot assignment depends on them, because a STRING column also owns
 * a varlen slot and a nullable one also owns a validity slot, and every later column's slots shift
 * accordingly. The LLVM backend still takes the element type it *loads* from the
 * column-reference expression it is compiling; these types describe the table's shape.
 *
 * @note This is a temporary adapter for emitters that still receive index lists from their
 * operators instead of descriptors. It is removed once the plan layer supplies descriptors
 * directly.
 *
 * @param[in] column_types      Element type of each input column, in column order.
 * @param[in] preload_columns   Indices of input columns staged into shared memory.
 * @param[in] bitpacked_columns Indices of FOR-bitpack encoded input columns.
 * @param[in] pos_list_columns  Indices of input columns read through a position list.
 *
 * @return One plan per column type, in column order.
 */
[[nodiscard]] std::vector<AccessPlan> make_access_plans_from_index_sets(
  std::vector<DataType> const& column_types,
  std::vector<SizeType> const& preload_columns,
  std::vector<SizeType> const& bitpacked_columns,
  std::vector<SizeType> const& pos_list_columns);

}  // namespace dbcompiler
