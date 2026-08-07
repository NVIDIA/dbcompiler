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

#include <string>

namespace dbcompiler {

/**
 * @brief Compiles a dbcompiler Expression AST to LLVM IR via the ExpressionVisitor pattern.
 *
 * Emits IR during `compile()` into the current insertion point of the IRBuilder supplied to the
 * constructor. Column and validity loads are delegated to an injected DualIndexAccess which
 * supports the `(cols, shared_base, local_idx, global_idx)` ABI, so the AST walk stays independent
 * of the column-addressing details.
 *
 * Stateful within a single AST walk -- one instance per emission:
 * @code
 *   DualIndexAccess access{cols, shared_base, local_idx, global_idx, access_info};
 *   ExpressionCompiler compiler{builder, access};
 *   auto* value = compiler.compile(root);
 * @endcode
 */
class ExpressionCompiler : public ExpressionVisitor {
 public:
  /**
   * @param[in] builder IRBuilder positioned at the insertion point to emit into.
   * @param[in] access  Emitter for the per-column data / validity loads. Must outlive this
   *                    ExpressionCompiler.
   */
  ExpressionCompiler(llvm::IRBuilder<>& builder, DualIndexAccess const& access);

  /**
   * @brief Constructs a compiler for a join residual that may read either logical input.
   *
   * Explicitly scoped column references route to `left_access` or `right_access`. Unscoped column
   * references are rejected because a join residual has no unambiguous default input.
   */
  ExpressionCompiler(llvm::IRBuilder<>& builder,
                     DualIndexAccess const& left_access,
                     DualIndexAccess const& right_access);

  /**
   * @brief Walks `expr` and emits the corresponding IR. Returns the SSA value of the expression's
   * result.
   */
  [[nodiscard]] llvm::Value* compile(Expression const& expr);

 private:
  struct StringOperand {
    llvm::Value* word                = nullptr;
    llvm::Value* varlen_slot_ptr     = nullptr;
    std::string const* literal_value = nullptr;
  };

  void visit(LiteralExpression const& node) override;
  void visit(ColumnRefExpression const& node) override;
  void visit(BinaryExpression const& node) override;
  void visit(CastExpression const& node) override;
  void visit(IfThenElseExpression const& node) override;
  void visit(UnaryExpression const& node) override;

  [[nodiscard]] DualIndexAccess const& resolve_access(ColumnRefExpression const& node) const;
  [[nodiscard]] StringOperand compile_string_operand(Expression const& expression);
  [[nodiscard]] llvm::Value* emit_string_equal(BinaryExpression const& node);
  [[nodiscard]] llvm::Value* emit_string_column_literal_equal(StringOperand const& column,
                                                              std::string const& literal);
  [[nodiscard]] llvm::Value* emit_string_contains(BinaryExpression const& node);
  [[nodiscard]] llvm::Value* emit_string_starts_with(BinaryExpression const& node);
  [[nodiscard]] llvm::Value* emit_string_ends_with(BinaryExpression const& node);

  llvm::IRBuilder<>& builder_;
  DualIndexAccess const* default_access_ = nullptr;
  DualIndexAccess const* left_access_    = nullptr;
  DualIndexAccess const* right_access_   = nullptr;
  llvm::Value* result_                   = nullptr;
};

}  // namespace dbcompiler
