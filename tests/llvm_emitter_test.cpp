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

/// Emits the predicate IR for `root` and returns it as text.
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

// INT64 column comparison: load + literal materialize at i64 width, icmp is i64.
TEST(LlvmEmitterTest, Int64ColumnRefAndLiteralEmitI64LoadAndIcmp)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT64});
  auto lit = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::int64(1000));
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER, col0, lit};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("load i64"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i64"), std::string::npos);
  // No accidental i32 narrowing on the column-access chain.
  EXPECT_EQ(text.find("load i32"), std::string::npos);
}

// DATE is stored as int32 days since epoch, so the load + icmp run on i32 even though
// the AST type is DATE. The Literal::date factory also materializes as an i32 constant.
TEST(LlvmEmitterTest, DateColumnAndLiteralEmitI32LoadAndIcmp)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::DATE});
  auto lit = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::date(8766));
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER_EQUAL, col0, lit};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("load i32"), std::string::npos);
  EXPECT_NE(text.find("icmp sge i32"), std::string::npos);
}

// DECIMAL64 is i64 in IR; the scale is purely a type-system concept and never appears
// in the IR. A column comparison emits the same load + icmp shape as INT64.
TEST(LlvmEmitterTest, Decimal64ColumnAndLiteralEmitI64LoadAndIcmp)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRef>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto lit = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::decimal64(2400, 2));
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::LESS, col0, lit};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("load i64"), std::string::npos);
  EXPECT_NE(text.find("icmp slt i64"), std::string::npos);
  // No i32 narrowing on the column access chain.
  EXPECT_EQ(text.find("load i32"), std::string::npos);
}

// DECIMAL64 division is rejected at AST construction time, so there is no IR emitted
// for it. The non-integer-divisible 0.2400 / 5.00 = 0.0480 case is the canonical
// truncation foot-gun: a raw `sdiv i64` with result scale = lhs_scale - rhs_scale would
// return 2400 / 500 = 4 with scale 2, i.e. 0.04 -- silently wrong by 20%. This test
// documents the lockdown at the emitter boundary; the parallel rejection assertion at
// the AST layer lives in expression_test.cpp's Decimal64DivRejected.
TEST(LlvmEmitterTest, Decimal64DivRejectedBeforeEmission)
{
  auto a = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::decimal64(2400, 4));
  auto b = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::decimal64(500, 2));
  // BinaryExpression ctor throws NotImplementedError before any emit_text / emit_and_verify
  // call could run, so the emitter never sees this AST.
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::DIV, a, b),
               dbcompiler::NotImplementedError);
}

// Q6's revenue subexpression: extprice(s=2) * discount(s=2). The AST type comes out as
// DECIMAL64(s=4) and the IR is a plain `mul i64` -- no scale conversion needed because
// the same instruction works for any matching scale.
TEST(LlvmEmitterTest, Decimal64MulEmitsI64Mul)
{
  auto extprice = std::make_shared<dbcompiler::ColumnRef>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto discount = std::make_shared<dbcompiler::ColumnRef>(
    1u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto mul = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::MUL, extprice, discount);
  EXPECT_EQ(mul->type(), dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, 4));

  // The emitter rejects non-BOOL roots, so wrap the multiply in a comparison against zero
  // (scale=4 to match the multiply's result type).
  auto zero = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::decimal64(0, 4));
  dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, mul, zero};
  EXPECT_TRUE(emit_and_verify(predicate));
  auto const text = emit_text(predicate);
  EXPECT_NE(text.find("mul i64"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i64"), std::string::npos);
}

// Each arithmetic op produces the correct i64 opcode under an INT64 ColumnRef. Mirrors
// ArithmeticOnColumnEmitsSignedInstructions for the INT64 path.
TEST(LlvmEmitterTest, ArithmeticOnInt64ColumnEmitsI64Instructions)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT64};
  struct Case {
    dbcompiler::BinaryOperator op;
    char const* expected_opcode;
  };
  Case const cases[] = {
    {dbcompiler::BinaryOperator::ADD, "add i64"},
    {dbcompiler::BinaryOperator::SUB, "sub i64"},
    {dbcompiler::BinaryOperator::MUL, "mul i64"},
    {dbcompiler::BinaryOperator::DIV, "sdiv i64"},
  };
  for (auto const& c : cases) {
    auto col   = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
    auto lit   = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::int64(7));
    auto arith = std::make_shared<dbcompiler::BinaryExpression>(c.op, col, lit);
    auto zero  = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::int64(0));
    dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, arith, zero};
    auto const text = emit_text(predicate);
    EXPECT_NE(text.find(c.expected_opcode), std::string::npos)
      << "Operator " << static_cast<int>(c.op) << " did not emit " << c.expected_opcode;
  }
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

// Short-circuit AND emits a CondBr around the RHS subtree and a phi that merges `false`
// (from the short-circuit path) with the RHS value (from the eval path). The RHS column
// access must NOT appear ahead of the branch.
TEST(LlvmEmitterTest, LogicalAndEmitsShortCircuitCfg)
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
  // Short-circuit CFG: rhs-eval block + merge block + phi i1, no bitwise `and i1`.
  EXPECT_NE(text.find("and_rhs"), std::string::npos);
  EXPECT_NE(text.find("and_merge"), std::string::npos);
  EXPECT_NE(text.find("phi i1"), std::string::npos);
  EXPECT_NE(text.find("br i1"), std::string::npos);
  EXPECT_EQ(text.find("and i1"), std::string::npos);
}

// Symmetric short-circuit shape for OR: CondBr destinations are swapped (true short-
// circuits, false evaluates RHS) and the merge constant is `true`.
TEST(LlvmEmitterTest, LogicalOrEmitsShortCircuitCfg)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_a = std::make_shared<dbcompiler::Literal>(100);
  auto lit_b = std::make_shared<dbcompiler::Literal>(800);
  auto cmp_a =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, col0, lit_a);
  auto cmp_b = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0, lit_b);
  dbcompiler::BinaryExpression logical_or{dbcompiler::BinaryOperator::LOGICAL_OR, cmp_a, cmp_b};
  EXPECT_TRUE(emit_and_verify(logical_or));
  auto const text = emit_text(logical_or);
  EXPECT_NE(text.find("or_rhs"), std::string::npos);
  EXPECT_NE(text.find("or_merge"), std::string::npos);
  EXPECT_NE(text.find("phi i1"), std::string::npos);
  EXPECT_NE(text.find("br i1"), std::string::npos);
  EXPECT_EQ(text.find("or i1"), std::string::npos);
}

// IS NULL on the LHS makes the LHS subtree emit its own CFG (check_validity / no_mask /
// validity_merge). The short-circuit phi's first incoming block must be the LHS's
// terminal block (validity_merge), not the function entry. verifyModule catches a wrong
// predecessor; also assert both CFGs coexist in the emitted IR.
TEST(LlvmEmitterTest, ShortCircuitAndPicksUpIsNullLhsMergeBlock)
{
  auto col_type      = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_for_null = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto is_null       = std::make_shared<dbcompiler::UnaryExpression>(
    dbcompiler::UnaryOperator::IS_NOT_NULL, col0_for_null);
  auto col0_for_cmp = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_0        = std::make_shared<dbcompiler::Literal>(0);
  auto gt           = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_for_cmp, lit_0);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, is_null, gt};

  EXPECT_TRUE(emit_and_verify(root));
  auto const text = emit_text(root);
  EXPECT_NE(text.find("validity_merge"), std::string::npos);
  EXPECT_NE(text.find("and_merge"), std::string::npos);
}

// Nested short-circuit: (a AND b) OR c. Both subtrees create their own merge CFGs; the
// outer phi must reference the inner AND's merge block as its first predecessor.
TEST(LlvmEmitterTest, NestedShortCircuitVerifies)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col_a    = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto col_b    = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto col_c    = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_1    = std::make_shared<dbcompiler::Literal>(1);
  auto lit_2    = std::make_shared<dbcompiler::Literal>(2);
  auto lit_3    = std::make_shared<dbcompiler::Literal>(3);
  auto cmp_a    = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col_a, lit_1);
  auto cmp_b =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, col_b, lit_2);
  auto cmp_c =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::EQUAL, col_c, lit_3);
  auto inner_and = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::LOGICAL_AND, cmp_a, cmp_b);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_OR, inner_and, cmp_c};

  EXPECT_TRUE(emit_and_verify(root));
  auto const text = emit_text(root);
  // Both inner AND CFG and outer OR CFG present.
  EXPECT_NE(text.find("and_merge"), std::string::npos);
  EXPECT_NE(text.find("or_merge"), std::string::npos);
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
  // The AND is short-circuited: a conditional branch + phi merge replaces the bitwise
  // `and i1`. See LogicalAndEmitsShortCircuitCfg for the dedicated CFG-shape assertions.
  EXPECT_NE(text.find("and_merge"), std::string::npos);
  EXPECT_NE(text.find("phi i1"), std::string::npos);

  // Dump the full IR once so the build log records the actual emitter output.
  std::cerr << "\n=== Emitted IR: (col0 > 100) AND (col0 < 800) ===\n" << text << "\n";
}

}  // namespace
