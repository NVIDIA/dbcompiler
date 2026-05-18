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

  void visit(dbcompiler::Literal const&) override { ++literal_count; }
  void visit(dbcompiler::ColumnRef const&) override { ++column_ref_count; }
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
  dbcompiler::Literal lit{42};
  EXPECT_EQ(lit.value(), 42);
  EXPECT_EQ(lit.type(), dbcompiler::DataType{dbcompiler::DataType::INT32});
}

TEST(ExpressionTest, ColumnRefAccessorsAndType)
{
  dbcompiler::ColumnRef col{3u, dbcompiler::DataType{dbcompiler::DataType::INT64}};
  EXPECT_EQ(col.column_idx(), 3u);
  EXPECT_EQ(col.type(), dbcompiler::DataType{dbcompiler::DataType::INT64});
}

TEST(ExpressionTest, BinaryExpressionAccessorsAndChildren)
{
  auto left  = std::make_shared<dbcompiler::Literal>(10);
  auto right = std::make_shared<dbcompiler::Literal>(20);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::ADD, left, right};

  EXPECT_EQ(op.op(), dbcompiler::BinaryOperator::ADD);
  // Arithmetic op type propagates from the left operand.
  EXPECT_EQ(op.type(), dbcompiler::DataType{dbcompiler::DataType::INT32});

  auto const* left_lit  = dynamic_cast<dbcompiler::Literal const*>(&op.left());
  auto const* right_lit = dynamic_cast<dbcompiler::Literal const*>(&op.right());
  ASSERT_NE(left_lit, nullptr);
  ASSERT_NE(right_lit, nullptr);
  EXPECT_EQ(left_lit->value(), 10);
  EXPECT_EQ(right_lit->value(), 20);
}

TEST(ExpressionTest, BinaryExpressionComparisonAndLogicalTypeIsBool)
{
  auto a = std::make_shared<dbcompiler::Literal>(1);
  auto b = std::make_shared<dbcompiler::Literal>(2);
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
  auto int_lit = std::make_shared<dbcompiler::Literal>(1);
  // And/Or with non-BOOL operands is a logic error.
  EXPECT_THROW(
    dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::LOGICAL_AND, int_lit, int_lit),
    dbcompiler::LogicError);
  EXPECT_THROW(
    dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::LOGICAL_OR, int_lit, int_lit),
    dbcompiler::LogicError);

  // Mixing a comparison (BOOL) and a literal (INT32) into Add violates v1's INT32-only
  // arithmetic rule.
  auto cmp = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, int_lit, int_lit);
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::ADD, cmp, int_lit),
               dbcompiler::NotImplementedError);
}

TEST(ExpressionTest, UnaryExpressionAccessorsAndType)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, col0};
  EXPECT_EQ(is_null.op(), dbcompiler::UnaryOperator::IS_NULL);
  EXPECT_EQ(is_null.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});
  auto const* child = dynamic_cast<dbcompiler::ColumnRef const*>(&is_null.child());
  ASSERT_NE(child, nullptr);
  EXPECT_EQ(child->column_idx(), 0u);
}

TEST(ExpressionTest, VisitorDispatchesToUnaryExpressionInCompoundPredicate)
{
  // Build `IsNotNull(col0) AND (col0 > 100)` to exercise dispatch into UnaryExpression branch.
  auto const col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_for_null  = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto is_not_null    = std::make_shared<dbcompiler::UnaryExpression>(
    dbcompiler::UnaryOperator::IS_NOT_NULL, col0_for_null);
  auto col0_for_cmp = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_100      = std::make_shared<dbcompiler::Literal>(100);
  auto gt           = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_for_cmp, lit_100);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, is_not_null, gt};

  CountingVisitor visitor;
  root.accept(visitor);

  // 2 BinaryExpression (root And, inner Gt), 1 UnaryExpression (IsNotNull), 2 ColumnRef, 1 Literal
  // (100).
  EXPECT_EQ(visitor.binary_op_count, 2);
  EXPECT_EQ(visitor.unary_op_count, 1);
  EXPECT_EQ(visitor.column_ref_count, 2);
  EXPECT_EQ(visitor.literal_count, 1);
}

TEST(ExpressionTest, VisitorDispatchesToCorrectOverload)
{
  // Build `(col0 > 100) AND (col0 < 800)`.
  auto const col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_lhs       = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_100        = std::make_shared<dbcompiler::Literal>(100);
  auto gt             = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_lhs, lit_100);

  auto col0_rhs = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_800  = std::make_shared<dbcompiler::Literal>(800);
  auto lt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::LESS, col0_rhs, lit_800);

  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, gt, lt};

  CountingVisitor visitor;
  root.accept(visitor);

  // 3 BinaryExpression (root, gt, lt), 2 ColumnRef (one per comparison), 2 Literal (100, 800).
  EXPECT_EQ(visitor.binary_op_count, 3);
  EXPECT_EQ(visitor.column_ref_count, 2);
  EXPECT_EQ(visitor.literal_count, 2);
}

}  // namespace
