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

#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/plan/expression.hpp>

// IRBuilder.h pulls in the LLVM IR core types referenced in this class declaration
// (IRBuilder<>, LLVMContext, Value). Including it here keeps the API ergonomic at the
// cost of pulling LLVM headers into every translation unit that #includes this file --
// the same trade-off as the LLVM codegen headers that expose bitcode entry points.
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Value.h>

namespace dbcompiler {

/**
 * @brief Compiles a dbcompiler Expression AST to LLVM IR via the ExpressionVisitor pattern.
 *
 * Emits IR during `compile()` into the current insertion point of the IRBuilder supplied to the
 * constructor. Column and validity loads are delegated to an injected ColumnAccess strategy, so the
 * same AST walk serves both the single-index `(columns, row_idx)` ABI (SingleIndexAccess, used by
 * FilterOperator and the groupby fragments) and the reduce kernel's dual-index ABI
 * (DualIndexAccess).
 *
 * Current limitations:
 *  - ColumnRefExpression data loads must be non-nullable and have INT32, INT64, DATE, or DECIMAL64
 * type.
 *  - IS NULL / IS NOT NULL is only supported on bare ColumnRefExpression children, and only for
 * access strategies that implement validity (SingleIndexAccess; DualIndexAccess defers it).
 *
 * Stateful within a single AST walk -- one instance per emission:
 * @code
 *   SingleIndexAccess access{columns, row_idx};
 *   ExpressionCompiler compiler{builder, access};
 *   auto* value = compiler.compile(root);
 * @endcode
 */
class ExpressionCompiler : public ExpressionVisitor {
 public:
  /**
   * @param[in] builder IRBuilder positioned at the insertion point to emit into.
   * @param[in] access  Column-access strategy that emits the per-column data / validity loads.
   *                    Must outlive this ExpressionCompiler.
   */
  ExpressionCompiler(llvm::IRBuilder<>& builder, ColumnAccess const& access);

  /**
   * @brief Walks `expr` and emits the corresponding IR. Returns the SSA value of the expression's
   * result.
   */
  [[nodiscard]] llvm::Value* compile(Expression const& expr);

 private:
  void visit(LiteralExpression const& node) override;
  void visit(ColumnRefExpression const& node) override;
  void visit(BinaryExpression const& node) override;
  void visit(UnaryExpression const& node) override;

  llvm::IRBuilder<>& builder_;
  ColumnAccess const& access_;
  llvm::Value* result_ = nullptr;
};

}  // namespace dbcompiler
