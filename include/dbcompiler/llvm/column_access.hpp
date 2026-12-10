/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/codegen/access_plan.hpp>
#include <dbcompiler/types.hpp>

#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Value.h>

#include <optional>
#include <vector>

namespace dbcompiler {

class ColumnRefExpression;

/**
 * @brief The LLVM struct type mirroring `dbcompiler::ColumnLayout`.
 *
 * The emitters address the layout through this type, so it and the C++ definition must describe
 * the same bytes: a disagreement produces a kernel that reads the wrong offsets, which is a wrong
 * answer rather than a build error. `layout_contract_test` pins the two together, which is why
 * this is exported rather than kept internal to the emitter.
 *
 * @param[in] context LLVM context the type is interned in.
 *
 * @return The mirror type.
 */
[[nodiscard]] llvm::StructType* column_layout_struct_type(llvm::LLVMContext& context);

/**
 * @brief Emits LLVM IR to read the current row through the dual-index column layout.
 *
 * Staged columns use `local_idx` in the shared tile and other columns use `global_idx` in global
 * memory.
 *
 * The input row must not change while the generated code evaluates it. `emit_column_data()` may
 * return the value an earlier read of the same column already loaded, so generated code that
 * writes to an input column and then reads it again would get the value from before the write.
 */
class DualIndexAccess {
 public:
  /**
   * @param[in] cols SSA value for the `ColumnLayout const* cols` parameter (ptr).
   * @param[in] shared_base SSA value for the `void const* shared_base` parameter (ptr).
   * @param[in] local_idx SSA value for the tile-local row index (i32).
   * @param[in] global_idx SSA value for the absolute row index (i32).
   * @param[in] access_plans Per-column routing, indexed by column index.
   */
  DualIndexAccess(llvm::Value* cols,
                  llvm::Value* shared_base,
                  llvm::Value* local_idx,
                  llvm::Value* global_idx,
                  std::vector<std::optional<AccessPlan>> access_plans);

  /**
   * @brief Returns the column value at the current row as an SSA value in its LLVM storage type.
   *
   * For example, INT32 and DATE use i32, while INT64 and DECIMAL64 use i64.
   */
  [[nodiscard]] llvm::Value* emit_column_data(llvm::IRBuilder<>& builder,
                                              ColumnRefExpression const& column_ref_expr) const;

  /**
   * @brief Emits the i32 row index that addresses the column's plain data buffer.
   *
   * A direct plain column uses the current global row. A position-list-backed column loads and
   * decodes the current position-list entry.
   *
   * @throw NotImplementedError if a direct column's data buffer is compressed, because a row in its
   *        encoded stream does not address a plain data element.
   */
  [[nodiscard]] llvm::Value* emit_column_physical_row_index(
    llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const;

  /// Emits IR addressing a STRING column's varlen slot without loading the pointer stored there.
  /// String helpers can pass this address through their short-string path and load the varlen base
  /// only when a long string needs it. The StringView word itself still goes through
  /// `emit_column_data()` so position-list routing and staging are respected.
  ///
  /// @throw LogicError if the reference is not STRING, has no access plan, or its plan has no
  ///        varlen slot.
  [[nodiscard]] llvm::Value* emit_column_varlen_slot_ptr(
    llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const;

  /// Emits IR with type i1 of whether the current row is valid (not null) for column
  /// `column_ref_expr`. A column the access plan gave no validity slot -- which is exactly a
  /// column whose table type is not nullable -- has no mask to test and folds to the constant
  /// `true` without emitting any control flow. A position-list-backed column resolves the physical
  /// row index before reading its underlying validity mask.
  [[nodiscard]] llvm::Value* emit_column_validity(llvm::IRBuilder<>& builder,
                                                  ColumnRefExpression const& column_ref_expr) const;

 private:
  [[nodiscard]] AccessPlan const& column_plan(SizeType column_idx) const;

  /// Emits IR loading the element `slot` addresses at the current row: from its shared tile slice
  /// at `local_idx` when staged, from its global base at `global_idx` otherwise, and decoded in
  /// place when the slot's codec is FOR-bitpacked or LINEAR.
  ///
  /// @throw NotImplementedError if the slot's codec has no point decode (`rle`, `delta_bitpack`),
  ///        or if its element type is not one that codec encodes.
  [[nodiscard]] llvm::Value* emit_slot_value(llvm::IRBuilder<>& builder,
                                             SlotAccess const& slot,
                                             llvm::Type* elem_ty) const;

  [[nodiscard]] llvm::Value* load_column_data(llvm::IRBuilder<>& builder,
                                              ColumnRefExpression const& column_ref_expr) const;

  struct RowValue {
    SizeType column_idx;
    DataType type;
    llvm::Value* value;
  };

  mutable llvm::BasicBlock* row_values_block_ = nullptr;
  mutable std::vector<RowValue> row_values_;
  llvm::Value* cols_;
  llvm::Value* shared_base_;
  llvm::Value* local_idx_;
  llvm::Value* global_idx_;
  std::vector<std::optional<AccessPlan>> access_plans_;
};

}  // namespace dbcompiler
