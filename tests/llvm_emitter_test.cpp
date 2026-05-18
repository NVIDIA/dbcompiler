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

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/llvm_emitter.hpp>

#include <gtest/gtest.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <iostream>
#include <memory>
#include <string>

namespace {

/// Emits the predicate IR for @p root and returns it as text.
std::string emit_text(dbcompiler::Expression const& root)
{
  llvm::LLVMContext context;
  dbcompiler::LlvmIrEmitter emitter;
  auto module = emitter.emit(root, context);
  std::string text;
  llvm::raw_string_ostream stream{text};
  module->print(stream, /*AAW=*/nullptr);
  return text;
}

/// Emits and runs llvm::verifyModule. Returns true when the module is well-formed.
/// LLVM's verifyModule has the unusual convention of returning true on FAILURE.
bool emit_and_verify(dbcompiler::Expression const& root)
{
  llvm::LLVMContext context;
  dbcompiler::LlvmIrEmitter emitter;
  auto module = emitter.emit(root, context);
  return !llvm::verifyModule(*module, &llvm::errs());
}

dbcompiler::BinaryExpression make_true_predicate()
{
  auto left  = std::make_shared<dbcompiler::Literal>(1);
  auto right = std::make_shared<dbcompiler::Literal>(1);
  return dbcompiler::BinaryExpression{dbcompiler::BinaryOperator::EQUAL, left, right};
}

// ===== Module-level shape (target triple, signature) =====

TEST(LlvmEmitterTest, EmitsNvptxTargetTripleAndDataLayout)
{
  auto predicate  = make_true_predicate();
  auto const text = emit_text(predicate);
  EXPECT_NE(text.find("target triple = \"nvptx64-nvidia-cuda\""), std::string::npos);
  EXPECT_NE(text.find("target datalayout"), std::string::npos);
}

TEST(LlvmEmitterTest, EmitsFilterPredicateSignature)
{
  auto predicate  = make_true_predicate();
  auto const text = emit_text(predicate);
  EXPECT_NE(text.find("@filter_predicate"), std::string::npos);
  // Under opaque pointers (LLVM 15+) the columns parameter prints as `ptr`, not `i8**`.
  EXPECT_NE(text.find("ptr %columns"), std::string::npos);
  EXPECT_NE(text.find("define i1"), std::string::npos);  // return type
}

// ===== Predicate root validation =====

TEST(LlvmEmitterTest, RejectsLiteralRoot)
{
  dbcompiler::Literal lit{0};
  EXPECT_THROW(emit_text(lit), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, RejectsColumnRefRoot)
{
  dbcompiler::ColumnRef col{0u, dbcompiler::DataType{dbcompiler::DataType::INT32}};
  EXPECT_THROW(emit_text(col), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, RejectsArithmeticRoot)
{
  auto left  = std::make_shared<dbcompiler::Literal>(10);
  auto right = std::make_shared<dbcompiler::Literal>(20);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::ADD, left, right};
  EXPECT_THROW(emit_text(op), dbcompiler::LogicError);
}

// ===== Constant-folded paths (IRBuilder's default ConstantFolder collapses these) =====

TEST(LlvmEmitterTest, ConstantComparisonFoldsToTrue)
{
  auto left  = std::make_shared<dbcompiler::Literal>(10);
  auto right = std::make_shared<dbcompiler::Literal>(20);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::LESS, left, right};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("ret i1 true"), std::string::npos);
}

// ===== Non-folded paths (column accesses depend on runtime args) =====

TEST(LlvmEmitterTest, ColumnComparisonEmitsGepLoadChain)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_100 = std::make_shared<dbcompiler::Literal>(100);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER, col0, lit_100};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  // The columns/row_idx args are not constants, so the access chain survives folding.
  EXPECT_NE(text.find("getelementptr"), std::string::npos);
  EXPECT_NE(text.find("load"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i32"), std::string::npos);
}

TEST(LlvmEmitterTest, BoolColumnRefRootStillRejectedUntilBoolLoadsAreImplemented)
{
  dbcompiler::ColumnRef bool_col{0u, dbcompiler::DataType{dbcompiler::DataType::BOOL}};
  EXPECT_THROW(emit_text(bool_col), dbcompiler::NotImplementedError);
}

TEST(LlvmEmitterTest, NonBoolColumnRefRootFailsPredicateValidation)
{
  dbcompiler::ColumnRef int64_col{0u, dbcompiler::DataType{dbcompiler::DataType::INT64}};
  EXPECT_THROW(emit_text(int64_col), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, ComparisonOnColumnEmitsSignedIcmp)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_100 = std::make_shared<dbcompiler::Literal>(100);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER, col0, lit_100};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("icmp sgt i32"), std::string::npos);
  // Result already i1 -- no extra coercion icmp needed.
  EXPECT_EQ(text.find("to_bool"), std::string::npos);
}

TEST(LlvmEmitterTest, EachComparisonOpEmitsCorrectPredicate)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  struct Case {
    dbcompiler::BinaryOperator op;
    char const* expected_substr;
  };
  // Signed comparison predicates only; v1 treats INT32 as signed.
  Case const cases[] = {
    {dbcompiler::BinaryOperator::GREATER, "icmp sgt i32"},
    {dbcompiler::BinaryOperator::LESS, "icmp slt i32"},
    {dbcompiler::BinaryOperator::GREATER_EQUAL, "icmp sge i32"},
    {dbcompiler::BinaryOperator::LESS_EQUAL, "icmp sle i32"},
    {dbcompiler::BinaryOperator::EQUAL, "icmp eq i32"},
    {dbcompiler::BinaryOperator::NOT_EQUAL, "icmp ne i32"},
  };
  for (auto const& c : cases) {
    auto col = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
    auto lit = std::make_shared<dbcompiler::Literal>(7);
    dbcompiler::BinaryExpression op{c.op, col, lit};
    auto const text = emit_text(op);
    EXPECT_NE(text.find(c.expected_substr), std::string::npos)
      << "Operator " << static_cast<int>(c.op) << " did not emit " << c.expected_substr;
  }
}

TEST(LlvmEmitterTest, ArithmeticOnColumnEmitsSignedInstructions)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  struct Case {
    dbcompiler::BinaryOperator op;
    char const* expected_opcode;
  };
  Case const cases[] = {
    {dbcompiler::BinaryOperator::ADD, "add i32"},
    {dbcompiler::BinaryOperator::SUB, "sub i32"},
    {dbcompiler::BinaryOperator::MUL, "mul i32"},
    {dbcompiler::BinaryOperator::DIV, "sdiv i32"},
  };
  for (auto const& c : cases) {
    auto col        = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
    auto lit        = std::make_shared<dbcompiler::Literal>(7);
    auto arithmetic = std::make_shared<dbcompiler::BinaryExpression>(c.op, col, lit);
    auto zero       = std::make_shared<dbcompiler::Literal>(0);
    dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, arithmetic, zero};
    auto const text = emit_text(predicate);
    EXPECT_NE(text.find(c.expected_opcode), std::string::npos)
      << "Operator " << static_cast<int>(c.op) << " did not emit " << c.expected_opcode;
  }
}

// And/Or operands are required by BinaryExpression's ctor to be BOOL-typed. Passing two
// comparison results (both BOOL) goes through cleanly and emits `and i1` / `or i1`.
TEST(LlvmEmitterTest, LogicalAndOnComparisonOperandsEmitsBitwiseAndOnI1)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_a = std::make_shared<dbcompiler::Literal>(100);
  auto lit_b = std::make_shared<dbcompiler::Literal>(800);
  auto cmp_a = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0, lit_a);
  auto cmp_b =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, col0, lit_b);
  dbcompiler::BinaryExpression logical_and{dbcompiler::BinaryOperator::LOGICAL_AND, cmp_a, cmp_b};
  EXPECT_TRUE(emit_and_verify(logical_and));
  auto const text = emit_text(logical_and);
  EXPECT_NE(text.find("and i1"), std::string::npos);
  // No need for the `to_bool` coercion: both operands are already i1 from the comparison.
  EXPECT_EQ(text.find("to_bool"), std::string::npos);
}

// ===== UnaryExpression NULL handling =====

TEST(LlvmEmitterTest, IsNullEmitsBranchAndPhi)
{
  // IS NULL on a column should branch on whether the validity slot is null (no-mask fast
  // path) and merge the two outcomes with a phi node.
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, col0};
  EXPECT_TRUE(emit_and_verify(is_null));
  auto const text = emit_text(is_null);

  EXPECT_NE(text.find("icmp ne ptr"), std::string::npos);    // has_mask check
  EXPECT_NE(text.find("br i1"), std::string::npos);          // conditional branch
  EXPECT_NE(text.find("validity_byte"), std::string::npos);  // mask load
  EXPECT_NE(text.find("phi i1"), std::string::npos);         // merge
  // IS NULL inverts the is_valid result; LLVM lowers Not(x) to xor (x, true).
  EXPECT_NE(text.find("xor i1"), std::string::npos);
}

TEST(LlvmEmitterTest, IsNotNullSkipsTheNegation)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression is_not_null{dbcompiler::UnaryOperator::IS_NOT_NULL, col0};
  EXPECT_TRUE(emit_and_verify(is_not_null));
  auto const text = emit_text(is_not_null);

  // The branch + phi infrastructure is the same as IS NULL.
  EXPECT_NE(text.find("phi i1"), std::string::npos);
  // But no final xor: IS NOT NULL returns the is_valid value directly.
  EXPECT_EQ(text.find("xor i1"), std::string::npos);
}

TEST(LlvmEmitterTest, IsNullOnNonColumnExpressionThrows)
{
  // IS NULL on a non-column expression has different SQL semantics (any NULL operand
  // propagates) and is not implemented in v1; the emitter must surface it as a clear
  // exception.
  auto lit       = std::make_shared<dbcompiler::Literal>(42);
  auto inner_lit = std::make_shared<dbcompiler::Literal>(0);
  auto add =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::ADD, lit, inner_lit);
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, add};
  EXPECT_THROW(emit_text(is_null), dbcompiler::NotImplementedError);
}

TEST(LlvmEmitterTest, EvenRowsPredicateShapeMatchesFilterTest)
{
  // Replicates the (col0 > 100) AND (col0 < 800) shape used in the filter integration tests.
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_lhs = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_100  = std::make_shared<dbcompiler::Literal>(100);
  auto gt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_lhs, lit_100);

  auto col0_rhs = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_800  = std::make_shared<dbcompiler::Literal>(800);
  auto lt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::LESS, col0_rhs, lit_800);

  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, gt, lt};

  EXPECT_TRUE(emit_and_verify(root));
  auto const text = emit_text(root);
  EXPECT_NE(text.find("icmp sgt i32"), std::string::npos);
  EXPECT_NE(text.find("icmp slt i32"), std::string::npos);
  EXPECT_NE(text.find("and i1"), std::string::npos);

  // Dump the full IR once so the build log records the actual emitter output.
  std::cerr << "\n=== Emitted IR: (col0 > 100) AND (col0 < 800) ===\n" << text << "\n";
}

}  // namespace
