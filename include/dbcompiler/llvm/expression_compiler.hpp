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

#include <cstdint>
#include <optional>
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
   * @brief Constructs a join-expression compiler with one column supplied as an existing SSA value.
   *
   * References matching `override_side` and `override_column_idx` use `override_value` instead of
   * loading from either input. This lets a run-oriented join expose its current probe key to a
   * residual while the physical key column remains RLE encoded.
   */
  ExpressionCompiler(llvm::IRBuilder<>& builder,
                     DualIndexAccess const& left_access,
                     DualIndexAccess const& right_access,
                     ExpressionInputSide override_side,
                     SizeType override_column_idx,
                     llvm::Value* override_value);

  /**
   * @brief Walks `expr` and emits the corresponding IR. Returns the SSA value of the expression's
   * result.
   */
  [[nodiscard]] llvm::Value* compile(Expression const& expr);

 private:
  struct ColumnValueOverride {
    ExpressionInputSide side;
    SizeType column_idx;
    llvm::Value* value;
  };

  /**
   * @brief How the bytes of a string value are arranged, which decides how generated code may read
   * them.
   *
   * This is known when the code is generated, because it follows from how the value was produced,
   * so the emitters pick a code path from it rather than testing anything at run time. It describes
   * the StringView `word` of a `StringOperand`. A literal has no layout: its bytes are constants in
   * the generated code.
   */
  enum class StringLayout {
    /**
     * The value is stored the way string columns store it. A string of more than six bytes keeps
     * its bytes in the varlen buffer, starting at a 4-byte aligned offset and padded with zeros up
     * to a whole number of 4-byte words. The string helpers assume exactly this: they compare and
     * hash long strings four bytes at a time and rely on the zero padding to make the last word
     * comparable without special handling. Column references have this layout, and so does any
     * value a gather produced.
     */
    canonical,
    /**
     * The value is a piece of a canonical string, described by an offset and a length into that
     * string's bytes. It may begin at any byte, not only at a word boundary, and the bytes after
     * its end are the rest of the source string rather than zero padding. Reading it four bytes at
     * a time therefore needs a shift to realign the bytes and a mask on the final word, which the
     * string helpers do not do yet. Until they do, only a computed projection may consume such a
     * value, by copying its bytes into storage of their own. One property makes that copy safe:
     * because the piece lies inside a canonical slot, aligned word loads from the word holding its
     * first byte through the word holding its last never leave that slot. Substrings whose length
     * may exceed six bytes have this layout.
     */
    view,
    /**
     * The value can never exceed six bytes, so the word holds all of it and the varlen buffer is
     * never read. Code that consumes it can leave out the long-string path entirely. Substrings
     * whose length is at most six have this layout.
     */
    inline_only,
  };

  /**
   * @brief A string value inside generated code.
   *
   * A literal is known at compile time and carries its bytes in `literal_value`. Otherwise the
   * value is a StringView `word` plus the address of the slot holding its varlen base pointer, and
   * `layout` says how the bytes behind that word may be read.
   */
  struct StringOperand {
    llvm::Value* word                = nullptr;
    llvm::Value* varlen_slot_ptr     = nullptr;
    std::string const* literal_value = nullptr;
    StringLayout layout              = StringLayout::canonical;
  };

  void visit(LiteralExpression const& node) override;
  void visit(ColumnRefExpression const& node) override;
  void visit(BinaryExpression const& node) override;
  void visit(CastExpression const& node) override;
  void visit(IfThenElseExpression const& node) override;
  void visit(UnaryExpression const& node) override;
  void visit(SubstringExpression const& node) override;

  [[nodiscard]] llvm::Value* overridden_column_value(ColumnRefExpression const& node) const;
  [[nodiscard]] DualIndexAccess const& resolve_access(ColumnRefExpression const& node) const;
  [[nodiscard]] StringOperand compile_string_operand(Expression const& expression);
  [[nodiscard]] StringOperand emit_substring(SubstringExpression const& node);
  [[nodiscard]] llvm::Value* emit_substring_inline_word(StringOperand const& source,
                                                        llvm::Value* source_length,
                                                        llvm::Value* result_length,
                                                        int32_t start_byte);
  static void reject_view_layout(StringOperand const& operand, char const* operation);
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
  std::optional<ColumnValueOverride> column_value_override_;
  llvm::Value* result_ = nullptr;
};

}  // namespace dbcompiler
