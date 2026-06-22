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

#include <dbcompiler/types.hpp>

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Value.h>

#include <vector>

namespace dbcompiler {

class ColumnRefExpression;

/**
 * @brief Strategy that emits IR to read a column's value (and validity) at the operator's current
 * row, decoupling the ExpressionCompiler AST walk from the operator's column-addressing ABI.
 *
 * Two ABIs share the single AST walker:
 *   - SingleIndexAccess: the `(void const* const* columns, uint32_t row_idx)` ABI used by
 *     FilterOperator and the groupby fragments.
 *   - DualIndexAccess: the reduce kernel's dual-index `(ColumnLayout cols, void const* shared_base,
 *     uint32_t local_idx, uint32_t global_idx)` ABI, where staged columns are read from the shared
 *     tile at `local_idx` and the rest from global memory at `global_idx`.
 */
class ColumnAccess {
 public:
  virtual ~ColumnAccess() = default;

  /// Emits IR loading column `column_ref_expr`'s value at the current row. The returned SSA value's
  /// LLVM type matches the column DataType's storage (For example, i32 for INT32/DATE, i64 for
  /// INT64/DECIMAL64).
  [[nodiscard]] virtual llvm::Value* emit_column_data(
    llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const = 0;

  /// Emits IR with type i1 of whether the current row is valid (not null) for column
  /// `column_ref_expr`.
  [[nodiscard]] virtual llvm::Value* emit_column_validity(
    llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const = 0;
};

/**
 * @brief Single-index column access over the interleaved 4-slot column pointer array.
 *
 * Reads `columns[4 * col + 0]` indexed by `row_idx` for data, and `columns[4 * col + 3]` for the
 * validity mask (nullptr -> all rows valid). This is the ABI FilterOperator and the groupby
 * fragments use.
 */
class SingleIndexAccess : public ColumnAccess {
 public:
  /// @param[in] columns SSA value for the `void const* const* columns` parameter (ptr).
  /// @param[in] row_idx SSA value for the `uint32_t row_idx` parameter (i32).
  SingleIndexAccess(llvm::Value* columns, llvm::Value* row_idx);

  [[nodiscard]] llvm::Value* emit_column_data(
    llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const override;
  [[nodiscard]] llvm::Value* emit_column_validity(
    llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const override;

 private:
  llvm::Value* columns_;
  llvm::Value* row_idx_;
};

/**
 * @brief Dual-index column access for the reduce kernel's TMA-preload ABI.
 *
 * For a column in `preload_columns` the value is read from the shared tile buffer at
 * `shared_base + cols->shared_offset[4 * col]`, indexed by `local_idx`; every other column is read
 * from its global base `cols->buffer_ptr[4 * col]`, indexed by `global_idx`. The preloaded/global
 * decision is baked at codegen time, so `preload_columns` must match the set handed to
 * ReduceOperator.
 *
 * Does not support nullable columns.
 */
class DualIndexAccess : public ColumnAccess {
 public:
  /// @param[in] cols        SSA value for the `ColumnLayout const* cols` parameter (ptr).
  /// @param[in] shared_base SSA value for the `void const* shared_base` parameter (ptr).
  /// @param[in] local_idx   SSA value for the tile-local row index (i32).
  /// @param[in] global_idx  SSA value for the absolute row index (i32).
  /// @param[in] preload_columns Indices of input columns staged into shared memory.
  /// @param[in] bitpacked_columns Indices of input columns whose fixed-width data buffer is
  /// FOR-bitpack encoded.
  DualIndexAccess(llvm::Value* cols,
                  llvm::Value* shared_base,
                  llvm::Value* local_idx,
                  llvm::Value* global_idx,
                  std::vector<SizeType> preload_columns,
                  std::vector<SizeType> bitpacked_columns);

  [[nodiscard]] llvm::Value* emit_column_data(
    llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const override;
  [[nodiscard]] llvm::Value* emit_column_validity(
    llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const override;

 private:
  [[nodiscard]] bool is_preloaded(SizeType column_idx) const;
  [[nodiscard]] bool is_bitpacked(SizeType column_idx) const;

  llvm::Value* cols_;
  llvm::Value* shared_base_;
  llvm::Value* local_idx_;
  llvm::Value* global_idx_;
  std::vector<SizeType> preload_columns_;
  std::vector<SizeType> bitpacked_columns_;
};

}  // namespace dbcompiler
