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

#include <dbcompiler/plan/expression.hpp>

// IRBuilder.h pulls in the LLVM IR core types referenced in this class declaration
// (IRBuilder<>, LLVMContext, Value). Including it here keeps the API ergonomic at the
// cost of pulling LLVM headers into every translation unit that #includes this file --
// the same trade-off llvm_emitter.hpp already makes.
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Value.h>

namespace dbcompiler {

/**
 * @brief Compiles a dbcompiler Expression AST to LLVM IR via the ExpressionVisitor pattern.
 *
 * Emits IR into the current insertion point of the IRBuilder passed at construction.
 * Column accesses follow the project-wide 4-slot column buffer layout: for each column
 * index `c` the four pointer slots in `columns` are
 *   - 4c+0: data buffer pointer (element type depends on the column's DataType)
 *   - 4c+1: varlen buffer pointer
 *   - 4c+2: position list (not yet handled by the emitter)
 *   - 4c+3: validity mask pointer (nullptr -> all rows are valid)
 * This layout is shared by every operator that consumes column buffers, so the compiler
 * can be driven from any operator's predicate / expression entry point.
 *
 * v1 limitations:
 *  - ColumnRef data loads must be non-nullable and have INT32, INT64, DATE, or DECIMAL64 type.
 *  - IS NULL / IS NOT NULL is only supported on bare ColumnRef children.
 *
 * Stateful within a single AST walk -- one instance per emission:
 * @code
 *   ExpressionCompiler compiler{builder, columns, row_idx};
 *   auto* value = compiler.compile(root);
 * @endcode
 */
class ExpressionCompiler : public ExpressionVisitor {
 public:
  /**
   * @param[in] builder  IRBuilder positioned at the insertion point to emit into.
   * @param[in] columns  SSA value holding the operator's `columns` pointer parameter (ptr).
   * @param[in] row_idx  SSA value holding the operator's `row_idx` parameter (LLVM i32, uint32_t).
   */
  ExpressionCompiler(llvm::IRBuilder<>& builder, llvm::Value* columns, llvm::Value* row_idx);

  /**
   * @brief Walks `expr` and emits the corresponding IR. Returns the SSA value of the expression's
   * result.
   */
  [[nodiscard]] llvm::Value* compile(Expression const& expr);

 private:
  void visit(Literal const& node) override;
  void visit(ColumnRef const& node) override;
  void visit(BinaryExpression const& node) override;
  void visit(UnaryExpression const& node) override;

  llvm::IRBuilder<>& builder_;
  llvm::Value* columns_;
  llvm::Value* row_idx_;
  llvm::Value* result_ = nullptr;
};

}  // namespace dbcompiler
