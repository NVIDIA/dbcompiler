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

#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

namespace {

/// Test visitor that counts visits per node type and recursively walks BinaryExpression children.
/// Validates that `accept` dispatches to the correct overload for each concrete node type.
class CountingVisitor : public dbcompiler::ExpressionVisitor {
 public:
  int literal_count    = 0;
  int column_ref_count = 0;
  int binary_op_count  = 0;
  int unary_op_count   = 0;

  void visit(dbcompiler::LiteralExpression const&) override { ++literal_count; }
  void visit(dbcompiler::ColumnRefExpression const&) override { ++column_ref_count; }
  void visit(dbcompiler::BinaryExpression const& node) override
  {
    ++binary_op_count;
    node.left().accept(*this);
    node.right().accept(*this);
  }
  void visit(dbcompiler::UnaryExpression const& node) override
  {
    ++unary_op_count;
    node.child().accept(*this);
  }
};

TEST(ExpressionTest, LiteralAccessorsAndType)
{
  dbcompiler::LiteralExpression lit{42};
  EXPECT_EQ(lit.value(), 42);
  EXPECT_EQ(lit.type(), dbcompiler::DataType{dbcompiler::DataType::INT32});
}

TEST(ExpressionTest, Int64LiteralAccessorsAndType)
{
  // Use a value that doesn't fit in int32 so a sloppy implementation that stuffs the value
  // into the int32 variant slot would round-trip wrong.
  constexpr int64_t big = int64_t{1} << 40;  // 2^40
  auto lit              = dbcompiler::LiteralExpression::int64(big);
  EXPECT_EQ(lit.int64_value(), big);
  EXPECT_EQ(lit.type(), dbcompiler::DataType{dbcompiler::DataType::INT64});
}

TEST(ExpressionTest, DateLiteralAccessorsAndType)
{
  // Days since the Unix epoch; the literal stores the raw int32 day count.
  auto lit = dbcompiler::LiteralExpression::date(8766);  // ~1994-01-01
  EXPECT_EQ(lit.date_value(), 8766);
  EXPECT_EQ(lit.type(), dbcompiler::DataType{dbcompiler::DataType::DATE});
}

TEST(ExpressionTest, Decimal64LiteralCarriesScaleOnType)
{
  // 24.00 with scale 2 -> raw 2400. The scale lives on the DataType.
  auto lit = dbcompiler::LiteralExpression::decimal64(2400, 2);
  EXPECT_EQ(lit.decimal64_value(), 2400);
  EXPECT_EQ(lit.type(), dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, 2));
  EXPECT_EQ(lit.type().scale(), 2);

  // A different scale produces a distinct DataType, so two DECIMAL64 literals with the same
  // raw value but different scales are not equal at the type level.
  auto other = dbcompiler::LiteralExpression::decimal64(2400, 4);
  EXPECT_NE(other.type(), lit.type());
}

TEST(ExpressionTest, LiteralAccessorsThrowOnWrongType)
{
  // The accessors are [[nodiscard]], so wrap each call in a maybe_unused-capture block to
  // keep the throw assertion inside EXPECT_THROW without tripping -Werror=unused-result.
  // Same pattern as reduce_test.cpp's EXPECT_THROW on finalize().
  auto expect_throws = [](auto&& callable) {
    EXPECT_THROW({ [[maybe_unused]] auto unused = callable(); }, dbcompiler::LogicError);
  };

  auto i64 = dbcompiler::LiteralExpression::int64(1);
  // INT32 accessor on an INT64 literal must throw rather than silently truncating.
  expect_throws([&] { return i64.value(); });
  expect_throws([&] { return i64.date_value(); });
  expect_throws([&] { return i64.decimal64_value(); });

  dbcompiler::LiteralExpression i32{42};
  expect_throws([&] { return i32.int64_value(); });
  expect_throws([&] { return i32.date_value(); });
  expect_throws([&] { return i32.decimal64_value(); });

  auto dec = dbcompiler::LiteralExpression::decimal64(2400, 2);
  expect_throws([&] { return dec.value(); });
  expect_throws([&] { return dec.int64_value(); });

  auto date = dbcompiler::LiteralExpression::date(0);
  expect_throws([&] { return date.value(); });
  expect_throws([&] { return date.int64_value(); });
}

TEST(ExpressionTest, ColumnRefAccessorsAndType)
{
  dbcompiler::ColumnRefExpression col{3u, dbcompiler::DataType{dbcompiler::DataType::INT64}};
  EXPECT_EQ(col.column_idx(), 3u);
  EXPECT_EQ(col.type(), dbcompiler::DataType{dbcompiler::DataType::INT64});
}

TEST(ExpressionTest, BinaryExpressionAccessorsAndChildren)
{
  auto left  = std::make_shared<dbcompiler::LiteralExpression>(10);
  auto right = std::make_shared<dbcompiler::LiteralExpression>(20);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::ADD, left, right};

  EXPECT_EQ(op.op(), dbcompiler::BinaryOperator::ADD);
  // Arithmetic op type propagates from the left operand.
  EXPECT_EQ(op.type(), dbcompiler::DataType{dbcompiler::DataType::INT32});

  auto const* left_lit  = dynamic_cast<dbcompiler::LiteralExpression const*>(&op.left());
  auto const* right_lit = dynamic_cast<dbcompiler::LiteralExpression const*>(&op.right());
  ASSERT_NE(left_lit, nullptr);
  ASSERT_NE(right_lit, nullptr);
  EXPECT_EQ(left_lit->value(), 10);
  EXPECT_EQ(right_lit->value(), 20);
}

TEST(ExpressionTest, BinaryExpressionComparisonAndLogicalTypeIsBool)
{
  auto a = std::make_shared<dbcompiler::LiteralExpression>(1);
  auto b = std::make_shared<dbcompiler::LiteralExpression>(2);
  // Comparison takes INT32 operands and produces BOOL.
  dbcompiler::BinaryExpression gt{dbcompiler::BinaryOperator::GREATER, a, b};
  EXPECT_EQ(gt.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});

  // Logical takes BOOL operands (built here from comparison results) and produces BOOL.
  auto cmp1 =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::GREATER, a, b);
  auto cmp2 =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, a, b);
  dbcompiler::BinaryExpression logical_and{dbcompiler::BinaryOperator::LOGICAL_AND, cmp1, cmp2};
  EXPECT_EQ(logical_and.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});
}

TEST(ExpressionTest, BinaryExpressionRejectsTypeMismatch)
{
  auto int_lit = std::make_shared<dbcompiler::LiteralExpression>(1);
  // And/Or with non-BOOL operands is a logic error.
  EXPECT_THROW(
    dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::LOGICAL_AND, int_lit, int_lit),
    dbcompiler::LogicError);
  EXPECT_THROW(
    dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::LOGICAL_OR, int_lit, int_lit),
    dbcompiler::LogicError);

  // Mixing a comparison (BOOL) and an INT32 literal into Add is a type-id mismatch — the
  // matching check fires first and produces LogicError. (It used to throw
  // NotImplementedError under the v1 INT32-only arithmetic rule.)
  auto cmp = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, int_lit, int_lit);
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::ADD, cmp, int_lit),
               dbcompiler::LogicError);
}

TEST(ExpressionTest, BinaryExpressionAcceptsInt64Arithmetic)
{
  auto a =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(10));
  auto b =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(20));
  dbcompiler::BinaryExpression add{dbcompiler::BinaryOperator::ADD, a, b};
  // Arithmetic returns the operand type.
  EXPECT_EQ(add.type(), dbcompiler::DataType{dbcompiler::DataType::INT64});
}

TEST(ExpressionTest, BinaryExpressionAcceptsInt64AndDateComparison)
{
  auto a64 =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(10));
  auto b64 =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(20));
  dbcompiler::BinaryExpression gt64{dbcompiler::BinaryOperator::GREATER, a64, b64};
  EXPECT_EQ(gt64.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});

  auto a_date =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::date(8766));
  auto b_date =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::date(9131));
  dbcompiler::BinaryExpression gte_date{dbcompiler::BinaryOperator::GREATER_EQUAL, a_date, b_date};
  EXPECT_EQ(gte_date.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});
}

TEST(ExpressionTest, BinaryExpressionRejectsDateArithmetic)
{
  // DATE + DATE is type-id-matching but v1 does not implement DATE arithmetic semantics
  // (SQL's DATE + INTERVAL is a separate feature), so the "supported types" check
  // promotes this to NotImplementedError rather than LogicError.
  auto a =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::date(8766));
  auto b =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::date(9131));
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::ADD, a, b),
               dbcompiler::NotImplementedError);
}

TEST(ExpressionTest, BinaryExpressionRejectsInt32Int64Mix)
{
  // INT32 mixed with INT64 fails the type-id-match check before the supported-types
  // check, producing LogicError (caller built a malformed AST).
  auto i32 = std::make_shared<dbcompiler::LiteralExpression>(1);
  auto i64 =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(1));
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::ADD, i32, i64),
               dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::GREATER, i32, i64),
               dbcompiler::LogicError);
}

TEST(ExpressionTest, BinaryExpressionDecimal64MulAddsScales)
{
  // Q6's extprice(scale=2) * discount(scale=2) -> revenue(scale=4) is the canonical case.
  auto a = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(10494950, 2));
  auto b =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::decimal64(5, 2));
  dbcompiler::BinaryExpression mul{dbcompiler::BinaryOperator::MUL, a, b};
  EXPECT_EQ(mul.type(), dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, 4));

  // MUL/DIV explicitly allow mixed scales (only ADD/SUB/cmp require matching).
  auto c = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(100, 3));
  dbcompiler::BinaryExpression mul_mixed{dbcompiler::BinaryOperator::MUL, a, c};
  EXPECT_EQ(mul_mixed.type(), dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, 5));
}

TEST(ExpressionTest, BinaryExpressionDecimal64MulRejectsScaleOverflow)
{
  // MUL sums the operand scales. Two near-INT32_MAX scales would overflow int32; the
  // implementation does the add in int64 and validates the result fits back into the
  // int32 scale slot on DataType.
  auto a = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(1, INT32_MAX));
  auto b = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(1, INT32_MAX));
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::MUL, a, b),
               dbcompiler::LogicError);
}

TEST(ExpressionTest, BinaryExpressionDecimal64AddSubRequireMatchingScales)
{
  auto a = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(2400, 2));
  auto b = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(500, 2));
  dbcompiler::BinaryExpression add{dbcompiler::BinaryOperator::ADD, a, b};
  EXPECT_EQ(add.type(), dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, 2));

  // Different scales rejected with LogicError -- strict mode, no implicit rescale in v1.
  auto c = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(500, 3));
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::ADD, a, c),
               dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::SUB, a, c),
               dbcompiler::LogicError);
}

TEST(ExpressionTest, BinaryExpressionDecimal64ComparisonRequiresMatchingScale)
{
  auto a = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(2400, 2));
  auto b = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(500, 2));
  dbcompiler::BinaryExpression cmp{dbcompiler::BinaryOperator::LESS, a, b};
  EXPECT_EQ(cmp.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});

  auto c = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(500, 3));
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::LESS, a, c),
               dbcompiler::LogicError);
}

TEST(ExpressionTest, BinaryExpressionDecimal64MixedWithOtherTypeRejected)
{
  // DECIMAL64 mixed with INT64 fails the type-id match, regardless of scale.
  auto dec = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(2400, 2));
  auto i64 =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(24));
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::MUL, dec, i64),
               dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::LESS, dec, i64),
               dbcompiler::LogicError);
}

TEST(ExpressionTest, UnaryExpressionAccessorsAndType)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, col0};
  EXPECT_EQ(is_null.op(), dbcompiler::UnaryOperator::IS_NULL);
  EXPECT_EQ(is_null.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});
  auto const* child = dynamic_cast<dbcompiler::ColumnRefExpression const*>(&is_null.child());
  ASSERT_NE(child, nullptr);
  EXPECT_EQ(child->column_idx(), 0u);
}

TEST(ExpressionTest, VisitorDispatchesToUnaryExpressionInCompoundPredicate)
{
  // Build `IsNotNull(col0) AND (col0 > 100)` to exercise dispatch into UnaryExpression branch.
  auto const col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_for_null  = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto is_not_null    = std::make_shared<dbcompiler::UnaryExpression>(
    dbcompiler::UnaryOperator::IS_NOT_NULL, col0_for_null);
  auto col0_for_cmp = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_100      = std::make_shared<dbcompiler::LiteralExpression>(100);
  auto gt           = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_for_cmp, lit_100);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, is_not_null, gt};

  CountingVisitor visitor;
  root.accept(visitor);

  // 2 BinaryExpression (root And, inner Gt), 1 UnaryExpression (IsNotNull), 2 ColumnRefExpression,
  // 1 LiteralExpression (100).
  EXPECT_EQ(visitor.binary_op_count, 2);
  EXPECT_EQ(visitor.unary_op_count, 1);
  EXPECT_EQ(visitor.column_ref_count, 2);
  EXPECT_EQ(visitor.literal_count, 1);
}

TEST(ExpressionTest, VisitorDispatchesToCorrectOverload)
{
  // Build `(col0 > 100) AND (col0 < 800)`.
  auto const col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_lhs       = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_100        = std::make_shared<dbcompiler::LiteralExpression>(100);
  auto gt             = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_lhs, lit_100);

  auto col0_rhs = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_800  = std::make_shared<dbcompiler::LiteralExpression>(800);
  auto lt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::LESS, col0_rhs, lit_800);

  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, gt, lt};

  CountingVisitor visitor;
  root.accept(visitor);

  // 3 BinaryExpression (root, gt, lt), 2 ColumnRefExpression (one per comparison), 2
  // LiteralExpression (100, 800).
  EXPECT_EQ(visitor.binary_op_count, 3);
  EXPECT_EQ(visitor.column_ref_count, 2);
  EXPECT_EQ(visitor.literal_count, 2);
}

}  // namespace

#include <dbcompiler/plan/aggregate.hpp>

namespace {

std::shared_ptr<dbcompiler::PlanNode const> make_plan_input()
{ return std::make_shared<dbcompiler::PlanNode>(); }

TEST(AggregationNodeTest, ConstructsWithPredicateAndAggregates)
{
  auto input = make_plan_input();
  auto col0  = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto threshold = std::make_shared<dbcompiler::LiteralExpression>(50);
  auto predicate = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0, threshold);

  auto col_for_sum = std::make_shared<dbcompiler::ColumnRefExpression>(
    1u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> aggregates{
    {col_for_sum, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  dbcompiler::AggregationNode node{
    input, predicate, aggregates, {}, dbcompiler::AggregationNode::Tuning{}};

  EXPECT_EQ(&node.input(), input.get());
  ASSERT_NE(node.predicate(), nullptr);
  EXPECT_EQ(node.predicate()->type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});

  ASSERT_EQ(node.aggregates().size(), 1u);
  EXPECT_EQ(node.aggregates()[0].function_, dbcompiler::AggregationNode::AggregateFunction::SUM);
  EXPECT_EQ(node.aggregates()[0].expression_.get(), col_for_sum.get());

  EXPECT_TRUE(node.key_expressions().empty());
}

TEST(AggregationNodeTest, AllowsNullPredicateForUnfilteredAggregate)
{
  auto col = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> aggregates{
    {col, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  // Filterless construction: predicate() returns nullptr. Lowering callers pass that through to
  // emit_reduce to produce aggregate bitcode without filter bitcode.
  dbcompiler::AggregationNode node{make_plan_input(),
                                   /*predicate=*/nullptr,
                                   aggregates,
                                   {},
                                   dbcompiler::AggregationNode::Tuning{}};
  EXPECT_EQ(node.predicate(), nullptr);
  EXPECT_EQ(node.aggregates().size(), 1u);
}

TEST(AggregationNodeTest, CarriesKeyExpressions)
{
  // Grouped aggregation is supported (lowered via emit_local_groupby / emit_global_groupby), so the
  // node now accepts key expressions and exposes them.
  auto col = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> aggregates{
    {col, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto key = std::make_shared<dbcompiler::ColumnRefExpression>(
    1u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<std::shared_ptr<dbcompiler::Expression const>> keys{key};

  dbcompiler::AggregationNode node{make_plan_input(),
                                   /*predicate=*/nullptr,
                                   aggregates,
                                   /*key_expressions=*/keys,
                                   dbcompiler::AggregationNode::Tuning{}};
  ASSERT_EQ(node.key_expressions().size(), 1u);
  EXPECT_EQ(node.key_expressions()[0], key);
}

// DECIMAL64 DIV result scale is lhs_scale - rhs_scale (raw integer division, truncating).
TEST(BinaryExpressionTest, DecimalDivResultScaleIsScaleDifference)
{
  using namespace dbcompiler;
  auto numerator   = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::DECIMAL64, 4});
  auto denominator = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::DECIMAL64, 2});
  BinaryExpression div{BinaryOperator::DIV, numerator, denominator};
  EXPECT_EQ(div.type().type_id(), DataType::DECIMAL64);
  EXPECT_EQ(div.type().scale(), 2);  // 4 - 2
}

// AVG shape: a DECIMAL64(s) sum divided by a scale-0 count keeps the numerator's scale.
TEST(BinaryExpressionTest, DecimalDivByScaleZeroKeepsNumeratorScale)
{
  using namespace dbcompiler;
  auto sum   = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::DECIMAL64, 2});
  auto count = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::DECIMAL64, 0});
  BinaryExpression avg{BinaryOperator::DIV, sum, count};
  EXPECT_EQ(avg.type().scale(), 2);  // 2 - 0
}

// INT64 DIV stays INT64.
TEST(BinaryExpressionTest, IntegerDivKeepsType)
{
  using namespace dbcompiler;
  auto lhs = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  auto rhs = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT64});
  BinaryExpression div{BinaryOperator::DIV, lhs, rhs};
  EXPECT_EQ(div.type().type_id(), DataType::INT64);
}

}  // namespace
