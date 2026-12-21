/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

namespace {

/// Test visitor that counts visits per node type and recursively walks expression children.
/// Validates that `accept` dispatches to the correct overload for each concrete node type.
class CountingVisitor : public dbcompiler::RecursiveExpressionVisitor {
 public:
  using dbcompiler::RecursiveExpressionVisitor::visit;

  int literal_count      = 0;
  int column_ref_count   = 0;
  int binary_op_count    = 0;
  int cast_count         = 0;
  int conditional_count  = 0;
  int unary_op_count     = 0;
  int substring_count    = 0;
  int string_match_count = 0;

  void visit(dbcompiler::LiteralExpression const&) override { ++literal_count; }
  void visit(dbcompiler::ColumnRefExpression const&) override { ++column_ref_count; }
  void visit(dbcompiler::BinaryExpression const& node) override
  {
    ++binary_op_count;
    dbcompiler::RecursiveExpressionVisitor::visit(node);
  }
  void visit(dbcompiler::CastExpression const& node) override
  {
    ++cast_count;
    dbcompiler::RecursiveExpressionVisitor::visit(node);
  }
  void visit(dbcompiler::IfThenElseExpression const& node) override
  {
    ++conditional_count;
    dbcompiler::RecursiveExpressionVisitor::visit(node);
  }
  void visit(dbcompiler::UnaryExpression const& node) override
  {
    ++unary_op_count;
    dbcompiler::RecursiveExpressionVisitor::visit(node);
  }
  void visit(dbcompiler::SubstringExpression const& node) override
  {
    ++substring_count;
    dbcompiler::RecursiveExpressionVisitor::visit(node);
  }
  void visit(dbcompiler::StringMatchExpression const& node) override
  {
    ++string_match_count;
    dbcompiler::RecursiveExpressionVisitor::visit(node);
  }
};

TEST(ExpressionTest, StringMatchAndNotValidateTypesAndVisitTheirChildren)
{
  using namespace dbcompiler;
  auto text = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
  std::vector<std::string> const segments{"Customer", "", "Complaints", "again"};
  auto match = std::make_shared<StringMatchExpression>(text, segments);
  UnaryExpression const predicate{UnaryOperator::LOGICAL_NOT, match};
  EXPECT_EQ(predicate.type(), DataType{DataType::BOOL});
  EXPECT_EQ(match->segments(), segments);
  CountingVisitor visitor;
  predicate.accept(visitor);
  EXPECT_EQ(visitor.unary_op_count, 1);
  EXPECT_EQ(visitor.string_match_count, 1);
  EXPECT_EQ(visitor.column_ref_count, 1);

  EXPECT_THROW(StringMatchExpression(nullptr, {"a", "b"}), LogicError);
  EXPECT_THROW(StringMatchExpression(std::make_shared<LiteralExpression>(1), {"a"}), LogicError);
  EXPECT_NO_THROW(StringMatchExpression(text, {}));
  EXPECT_NO_THROW(StringMatchExpression(text, {"", ""}));
  EXPECT_NO_THROW(StringMatchExpression(text, {std::string(65536, 'a'), "b"}));
  auto nullable_text = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING, true});
  EXPECT_EQ(StringMatchExpression(nullable_text, {"a", "b"}).type(),
            (DataType{DataType::BOOL, true}));
  EXPECT_THROW(UnaryExpression(UnaryOperator::LOGICAL_NOT, text), LogicError);
}

TEST(ExpressionTest, LogicalNotPreservesOperandNullability)
{
  using namespace dbcompiler;
  for (bool nullable : {false, true}) {
    DataType const bool_type{DataType::BOOL, nullable};
    auto column  = std::make_shared<ColumnRefExpression>(0u, bool_type);
    auto negated = std::make_shared<UnaryExpression>(UnaryOperator::LOGICAL_NOT, column);
    EXPECT_EQ(UnaryExpression::result_type(UnaryOperator::LOGICAL_NOT, bool_type), bool_type);
    EXPECT_EQ(negated->type(), bool_type);
    EXPECT_EQ(UnaryExpression(UnaryOperator::LOGICAL_NOT, negated).type(), bool_type);
  }
}

TEST(DataTypeTest, ReportsFixedWidthTypes)
{
  using dbcompiler::DataType;

  EXPECT_TRUE(DataType{DataType::BOOL}.is_fixed_width());
  EXPECT_TRUE(DataType{DataType::INT32}.is_fixed_width());
  EXPECT_TRUE(DataType{DataType::INT64}.is_fixed_width());
  EXPECT_TRUE(DataType{DataType::FLOAT32}.is_fixed_width());
  EXPECT_TRUE(DataType{DataType::FLOAT64}.is_fixed_width());
  EXPECT_TRUE(DataType{DataType::DATE}.is_fixed_width());
  EXPECT_TRUE((DataType{DataType::DECIMAL64, /*scale=*/2}.is_fixed_width()));
  EXPECT_FALSE(DataType{DataType::STRING}.is_fixed_width());

  EXPECT_TRUE((DataType{DataType::INT32, /*nullable=*/true}.is_fixed_width()));
  EXPECT_FALSE((DataType{DataType::STRING, /*nullable=*/true}.is_fixed_width()));
}

TEST(ExpressionTest, CompositeExpressionsRejectNullChildren)
{
  using namespace dbcompiler;
  std::shared_ptr<Expression const> const null_child;
  std::shared_ptr<Expression const> const one = std::make_shared<LiteralExpression>(1);
  std::shared_ptr<Expression const> const two = std::make_shared<LiteralExpression>(2);
  std::shared_ptr<Expression const> const condition =
    std::make_shared<BinaryExpression>(BinaryOperator::LESS, one, two);

  EXPECT_THROW((void)BinaryExpression(BinaryOperator::ADD, null_child, one), LogicError);
  EXPECT_THROW((void)BinaryExpression(BinaryOperator::ADD, one, null_child), LogicError);
  EXPECT_THROW((void)CastExpression(null_child, DataType{DataType::DECIMAL64, /*scale=*/2}),
               LogicError);
  EXPECT_THROW((void)IfThenElseExpression(null_child, one, two), LogicError);
  EXPECT_THROW((void)IfThenElseExpression(condition, null_child, two), LogicError);
  EXPECT_THROW((void)IfThenElseExpression(condition, one, null_child), LogicError);
  EXPECT_THROW((void)UnaryExpression(UnaryOperator::IS_NULL, null_child), LogicError);
}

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

TEST(ExpressionTest, StringLiteralCarriesBytesAndType)
{
  dbcompiler::LiteralExpression literal = dbcompiler::LiteralExpression::string("SAUDI ARABIA");
  EXPECT_EQ(literal.string_value(), "SAUDI ARABIA");
  EXPECT_EQ(literal.type(), dbcompiler::DataType{dbcompiler::DataType::STRING});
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
  EXPECT_EQ(col.input_side(), dbcompiler::ExpressionInputSide::unscoped);

  dbcompiler::ColumnRefExpression left_col{
    3u, dbcompiler::DataType{dbcompiler::DataType::INT64}, dbcompiler::ExpressionInputSide::left};
  EXPECT_EQ(left_col.input_side(), dbcompiler::ExpressionInputSide::left);
}

TEST(ExpressionTest, StringEqualityAndLiteralSearchAreBoolean)
{
  auto column = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::STRING});
  auto nation = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::string("SAUDI ARABIA"));
  dbcompiler::BinaryExpression equal{dbcompiler::BinaryOperator::EQUAL, column, nation};
  EXPECT_EQ(equal.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});

  auto pattern =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::string("green"));
  dbcompiler::StringMatchExpression contains{column, {"green"}};
  EXPECT_EQ(contains.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});
  dbcompiler::BinaryExpression starts_with{
    dbcompiler::BinaryOperator::STARTS_WITH, column, pattern};
  EXPECT_EQ(starts_with.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});
  dbcompiler::BinaryExpression ends_with{dbcompiler::BinaryOperator::ENDS_WITH, column, pattern};
  EXPECT_EQ(ends_with.type(), dbcompiler::DataType{dbcompiler::DataType::BOOL});

  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::LESS, column, nation),
               dbcompiler::NotImplementedError);
  EXPECT_THROW(
    dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::STARTS_WITH, column, column),
    dbcompiler::NotImplementedError);
  EXPECT_THROW(dbcompiler::BinaryExpression(dbcompiler::BinaryOperator::ENDS_WITH, column, column),
               dbcompiler::NotImplementedError);
}

TEST(ExpressionTest, SubstringExpressionIsAStringWithFixedBounds)
{
  auto text = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::STRING});
  dbcompiler::SubstringExpression country_code{text, 1, 2};
  EXPECT_EQ(country_code.type(), dbcompiler::DataType{dbcompiler::DataType::STRING});
  EXPECT_EQ(country_code.start(), 1);
  EXPECT_EQ(country_code.length(), 2);
  EXPECT_TRUE(country_code.result_always_inline());
  EXPECT_EQ(&country_code.child(), text.get());

  dbcompiler::SubstringExpression long_tail{text, 3, 10};
  EXPECT_FALSE(long_tail.result_always_inline());
  EXPECT_TRUE(dbcompiler::SubstringExpression(text, 100, 6).result_always_inline());

  CountingVisitor visitor;
  long_tail.accept(visitor);
  EXPECT_EQ(visitor.substring_count, 1);
  EXPECT_EQ(visitor.column_ref_count, 1);
}

TEST(ExpressionTest, SubstringExpressionRejectsBadOperandsAndBounds)
{
  auto text = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::STRING});
  auto number = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto nullable_text = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::STRING, /*nullable=*/true});

  EXPECT_THROW(dbcompiler::SubstringExpression(text, 0, 2), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::SubstringExpression(text, 1, -1), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::SubstringExpression(text, 1, 65536), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::SubstringExpression(number, 1, 2), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::SubstringExpression(nullptr, 1, 2), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::SubstringExpression(nullable_text, 1, 2),
               dbcompiler::NotImplementedError);
}

TEST(ExpressionTest, CastExpressionSupportsIntegerWideningAndDecimal64Casts)
{
  auto integer = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::CastExpression widened{integer, dbcompiler::DataType{dbcompiler::DataType::INT64}};
  EXPECT_EQ(widened.type(), dbcompiler::DataType{dbcompiler::DataType::INT64});

  dbcompiler::CastExpression integer_cast{
    integer, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2}};
  EXPECT_EQ(integer_cast.type(),
            dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, /*scale=*/2));
  EXPECT_EQ(&integer_cast.child(), integer.get());

  auto decimal = std::make_shared<dbcompiler::ColumnRefExpression>(
    1u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/4});
  dbcompiler::CastExpression decimal_rescale{
    decimal, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2}};
  EXPECT_EQ(decimal_rescale.type(),
            dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, /*scale=*/2));
}

TEST(ExpressionTest, CastExpressionConvertsEitherDecimalWidthToFloat64)
{
  dbcompiler::DataType const float64{dbcompiler::DataType::FLOAT64};
  for (dbcompiler::DataType::TypeId decimal_width :
       {dbcompiler::DataType::DECIMAL64, dbcompiler::DataType::DECIMAL128}) {
    auto decimal = std::make_shared<dbcompiler::ColumnRefExpression>(
      0u, dbcompiler::DataType{decimal_width, /*scale=*/2});
    EXPECT_EQ(dbcompiler::CastExpression(decimal, float64).type(), float64);

    auto excessive_scale = std::make_shared<dbcompiler::ColumnRefExpression>(
      0u, dbcompiler::DataType{decimal_width, /*scale=*/19});
    EXPECT_THROW(dbcompiler::CastExpression(excessive_scale, float64), dbcompiler::LogicError);
  }
}

TEST(ExpressionTest, CastExpressionRejectsUnsupportedOrExcessiveConversions)
{
  auto integer = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto int64_column = std::make_shared<dbcompiler::ColumnRefExpression>(
    1u, dbcompiler::DataType{dbcompiler::DataType::INT64});
  EXPECT_THROW(
    dbcompiler::CastExpression(int64_column, dbcompiler::DataType{dbcompiler::DataType::INT32}),
    dbcompiler::NotImplementedError);
  EXPECT_THROW(dbcompiler::CastExpression(
                 integer, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/19}),
               dbcompiler::LogicError);

  auto string = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::STRING});
  EXPECT_THROW(dbcompiler::CastExpression(
                 string, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2}),
               dbcompiler::NotImplementedError);

  auto nullable_integer = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32, /*nullable=*/true});
  EXPECT_THROW(
    dbcompiler::CastExpression(nullable_integer,
                               dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2}),
    dbcompiler::NotImplementedError);
}

TEST(ExpressionTest, VisitorRecursesThroughCastExpression)
{
  auto integer = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::CastExpression cast{
    integer, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2}};

  CountingVisitor visitor;
  cast.accept(visitor);

  EXPECT_EQ(visitor.cast_count, 1);
  EXPECT_EQ(visitor.column_ref_count, 1);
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

TEST(ExpressionTest, IfThenElseRequiresBooleanConditionAndMatchingFixedWidthResults)
{
  auto left  = std::make_shared<dbcompiler::LiteralExpression>(1);
  auto right = std::make_shared<dbcompiler::LiteralExpression>(2);
  auto condition =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, left, right);
  dbcompiler::IfThenElseExpression conditional{condition, left, right};

  EXPECT_EQ(conditional.type(), dbcompiler::DataType{dbcompiler::DataType::INT32});
  EXPECT_EQ(&conditional.condition(), condition.get());
  EXPECT_EQ(&conditional.then_expression(), left.get());
  EXPECT_EQ(&conditional.else_expression(), right.get());

  EXPECT_THROW(dbcompiler::IfThenElseExpression(left, left, right), dbcompiler::LogicError);

  auto int64_result =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(2));
  EXPECT_THROW(dbcompiler::IfThenElseExpression(condition, left, int64_result),
               dbcompiler::LogicError);

  auto decimal_scale_two = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(100, 2));
  auto decimal_scale_four = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(10000, 4));
  EXPECT_THROW(dbcompiler::IfThenElseExpression(condition, decimal_scale_two, decimal_scale_four),
               dbcompiler::LogicError);
}

TEST(ExpressionTest, IfThenElseRejectsNullableAndStringResults)
{
  auto left  = std::make_shared<dbcompiler::LiteralExpression>(1);
  auto right = std::make_shared<dbcompiler::LiteralExpression>(2);
  auto condition =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, left, right);

  auto nullable_left = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32, /*nullable=*/true});
  auto nullable_right = std::make_shared<dbcompiler::ColumnRefExpression>(
    1u, dbcompiler::DataType{dbcompiler::DataType::INT32, /*nullable=*/true});
  EXPECT_THROW(dbcompiler::IfThenElseExpression(condition, nullable_left, nullable_right),
               dbcompiler::NotImplementedError);

  auto string_left =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::string("MAIL"));
  auto string_right =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::string("SHIP"));
  EXPECT_THROW(dbcompiler::IfThenElseExpression(condition, string_left, string_right),
               dbcompiler::NotImplementedError);
}

TEST(ExpressionTest, VisitorRecursesThroughIfThenElse)
{
  auto value = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto zero      = std::make_shared<dbcompiler::LiteralExpression>(0);
  auto condition = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, value, zero);
  auto one = std::make_shared<dbcompiler::LiteralExpression>(1);
  dbcompiler::IfThenElseExpression conditional{condition, one, zero};

  CountingVisitor visitor;
  conditional.accept(visitor);

  EXPECT_EQ(visitor.conditional_count, 1);
  EXPECT_EQ(visitor.binary_op_count, 1);
  EXPECT_EQ(visitor.column_ref_count, 1);
  EXPECT_EQ(visitor.literal_count, 3);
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

TEST(ExpressionTest, YearAcceptsNonNullableDateAndReturnsInt64)
{
  auto date = std::make_shared<dbcompiler::ColumnRefExpression>(
    1u, dbcompiler::DataType{dbcompiler::DataType::DATE});
  dbcompiler::UnaryExpression year{dbcompiler::UnaryOperator::YEAR, date};
  EXPECT_EQ(year.op(), dbcompiler::UnaryOperator::YEAR);
  EXPECT_EQ(year.type(), dbcompiler::DataType{dbcompiler::DataType::INT64});

  auto integer = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  EXPECT_THROW(dbcompiler::UnaryExpression(dbcompiler::UnaryOperator::YEAR, integer),
               dbcompiler::LogicError);

  auto nullable_date = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DATE, /*nullable=*/true});
  EXPECT_THROW(dbcompiler::UnaryExpression(dbcompiler::UnaryOperator::YEAR, nullable_date),
               dbcompiler::NotImplementedError);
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

TEST(ExpressionTest, PublicResultTypeFunctionsMatchConstructorRules)
{
  using namespace dbcompiler;

  DataType const int32_type{DataType::INT32};
  DataType const int64_type{DataType::INT64};
  DataType const bool_type{DataType::BOOL};
  DataType const string_type{DataType::STRING};
  DataType const decimal_type{DataType::DECIMAL64, /*scale=*/2};

  EXPECT_EQ(BinaryExpression::result_type(BinaryOperator::ADD, int32_type, int32_type), int32_type);
  EXPECT_EQ(StringMatchExpression::result_type(string_type), bool_type);
  EXPECT_THROW((void)BinaryExpression::result_type(BinaryOperator::ADD, int32_type, int64_type),
               LogicError);

  EXPECT_EQ(CastExpression::result_type(int32_type, decimal_type), decimal_type);
  EXPECT_EQ(IfThenElseExpression::result_type(bool_type, int64_type, int64_type), int64_type);
  EXPECT_EQ(UnaryExpression::result_type(UnaryOperator::YEAR, DataType{DataType::DATE}),
            int64_type);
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
