/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/sql/parser.hpp>

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace dbcompiler::sql {
namespace {

TEST(SqlParserTest, OwnsNamesAndPreservesLiteralSpelling)
{
  Query const query = parse(std::string{R"(SELECT x."Va""l" + .25E-3 AS "Total" FROM T AS X;)"});
  ASSERT_EQ(query.outputs.size(), 1);
  ASSERT_EQ(query.sources.size(), 1);
  EXPECT_EQ(std::get<std::string>(query.sources.front().value), "t");
  EXPECT_EQ(query.sources.front().alias, "x");
  EXPECT_EQ(query.outputs.front().second, "Total");
  auto const& sum = std::get<BinaryExpr>(query.outputs.front().first->value);
  EXPECT_EQ(sum.op, BinaryOp::add);
  EXPECT_EQ(std::get<ColumnRef>(sum.left->value).parts, (Names{"x", "Va\"l"}));
  EXPECT_EQ(std::get<NumberLiteral>(sum.right->value).text, ".25E-3");
}

TEST(SqlParserTest, MixedCaseKeywordsPreserveQuotedNamesAndValues)
{
  auto query       = parse(std::string{R"(SeLeCt SuM(T."VaL") FrOm T WhErE NaMe NoT LiKe 'AbC%')"});
  auto const& call = std::get<FunctionCall>(query.outputs.front().first->value);
  EXPECT_EQ(call.name, "sum");
  EXPECT_EQ(std::get<ColumnRef>(call.arguments.front()->value).parts, (Names{"t", "VaL"}));
  auto const& negate = std::get<UnaryExpr>(query.where->value);
  EXPECT_EQ(negate.op, UnaryOp::logical_not);
  auto const& like = std::get<BinaryExpr>(negate.operand->value);
  EXPECT_EQ(like.op, BinaryOp::like);
  EXPECT_EQ(std::get<StringLiteral>(like.right->value).value, "AbC%");
}

TEST(SqlParserTest, AndBindsMoreTightlyThanOr)
{
  Query const query = parse("SELECT * FROM t WHERE label='it''s' OR k>3 AND v<=4");
  ASSERT_NE(query.where, nullptr);
  auto const& condition = std::get<BinaryExpr>(query.where->value);
  ASSERT_EQ(condition.op, BinaryOp::logical_or);
  EXPECT_EQ(std::get<BinaryExpr>(condition.right->value).op, BinaryOp::logical_and);
  auto const& comparison = std::get<BinaryExpr>(condition.left->value);
  EXPECT_EQ(std::get<StringLiteral>(comparison.right->value).value, "it's");
}

TEST(SqlParserTest, BetweenKeepsItsAndSeparateFromLogicalAnd)
{
  Query const query = parse("SELECT * FROM t WHERE k BETWEEN 1 AND 2 AND v IS NOT NULL");
  ASSERT_NE(query.where, nullptr);
  auto const& condition = std::get<BinaryExpr>(query.where->value);
  EXPECT_EQ(condition.op, BinaryOp::logical_and);
  EXPECT_TRUE(std::get<IsNullExpr>(condition.right->value).negated);
  auto const& range = std::get<BinaryExpr>(condition.left->value);
  EXPECT_EQ(range.op, BinaryOp::logical_and);
  auto const& lower = std::get<BinaryExpr>(range.left->value);
  auto const& upper = std::get<BinaryExpr>(range.right->value);
  EXPECT_EQ(lower.op, BinaryOp::greater_equal);
  EXPECT_EQ(upper.op, BinaryOp::less_equal);
  EXPECT_EQ(std::get<ColumnRef>(lower.left->value).parts, Names{"k"});
  EXPECT_EQ(std::get<ColumnRef>(upper.left->value).parts, Names{"k"});
  EXPECT_EQ(std::get<NumberLiteral>(lower.right->value).text, "1");
  EXPECT_EQ(std::get<NumberLiteral>(upper.right->value).text, "2");
}

TEST(SqlParserTest, OuterOnlyModifiesLeftRightAndFullJoins)
{
  for (auto const& [kind, expected] : std::vector<std::pair<std::string, JoinKind>>{
         {"left", JoinKind::left}, {"right", JoinKind::right}, {"full", JoinKind::full}}) {
    auto query = parse("SELECT * FROM t " + kind + " OUTER JOIN u ON t.k=u.k");
    ASSERT_EQ(query.sources.size(), 2);
    EXPECT_EQ(query.sources[1].join, expected);
  }
  EXPECT_THROW((void)parse("SELECT * FROM t INNER OUTER JOIN u ON t.k=u.k"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT * FROM t CROSS OUTER JOIN u"), std::invalid_argument);
}

TEST(SqlParserTest, RejectsMisplacedOn)
{
  for (auto statement : {"SELECT * FROM t ON t.k=1",
                         "SELECT * FROM t,u ON t.k=u.k",
                         "SELECT * FROM t CROSS JOIN u ON t.k=u.k"}) {
    EXPECT_THROW((void)parse(statement), std::invalid_argument);
  }
  auto query = parse("SELECT * FROM t JOIN u ON t.k=u.k");
  ASSERT_EQ(query.sources.size(), 2);
  EXPECT_EQ(query.sources[0].join, JoinKind::none);
  EXPECT_EQ(query.sources[1].join, JoinKind::inner);
  EXPECT_NE(query.sources[1].on, nullptr);
}

TEST(SqlParserTest, RequiresOnForExplicitJoins)
{
  for (std::string kind : {"JOIN", "INNER JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"}) {
    SCOPED_TRACE(kind);
    EXPECT_THROW((void)parse("SELECT * FROM t " + kind + " u WHERE t.k=u.k"),
                 std::invalid_argument);
  }
  EXPECT_NO_THROW((void)parse("SELECT * FROM t, u WHERE t.k=u.k"));
  EXPECT_NO_THROW((void)parse("SELECT * FROM t CROSS JOIN u"));
  EXPECT_THROW((void)parse("SELECT * FROM t JOIN u USING (k)"), NotImplementedError);
}

TEST(SqlParserTest, LimitIsAnUnsignedInteger)
{
  EXPECT_FALSE(parse("SELECT k FROM t").limit);
  EXPECT_EQ(parse("SELECT k FROM t LIMIT 0").limit, 0u);
  EXPECT_EQ(parse("SELECT k FROM t LIMIT 18446744073709551615").limit, UINT64_MAX);
  for (std::string value : {"18446744073709551616", "-1", "1e2", "1.0", "'1'", ""}) {
    EXPECT_THROW((void)parse("SELECT k FROM t LIMIT " + value), std::invalid_argument);
  }
}

TEST(SqlParserTest, ExtractOnlyAcceptsYear)
{
  auto query = parse("SELECT EXTRACT(YeAr FROM d) FROM t");
  EXPECT_EQ(std::get<FunctionCall>(query.outputs.front().first->value).name, "year");
  EXPECT_THROW((void)parse("SELECT EXTRACT(MONTH FROM d) FROM t"), NotImplementedError);
  EXPECT_THROW((void)parse("SELECT EXTRACT(SUM FROM v) FROM t"), NotImplementedError);
}

TEST(SqlParserTest, CaseRequiresWhen)
{
  EXPECT_THROW((void)parse("SELECT CASE k ELSE 10 END FROM t"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT CASE k END FROM t"), std::invalid_argument);
  EXPECT_NO_THROW((void)parse("SELECT CASE WHEN k=1 THEN 10 ELSE 20 END FROM t"));
  auto query = parse("SELECT CASE k WHEN 1 THEN 10 WHEN 2 THEN 20 END FROM t");
  EXPECT_EQ(std::get<CaseExpr>(query.outputs.front().first->value).branches.size(), 2);
}

TEST(SqlParserTest, RejectsCastParameters)
{
  EXPECT_THROW((void)parse("SELECT CAST(v AS DOUBLE(10)) FROM t"), NotImplementedError);
  EXPECT_THROW((void)parse("SELECT CAST(v AS DECIMAL(8,2)) FROM t"), NotImplementedError);
  EXPECT_NO_THROW((void)parse("SELECT CAST(v AS DOUBLE) FROM t"));
}

TEST(SqlParserTest, UnaryAndBinaryOperatorPrecedence)
{
  Query const query = parse("SELECT -v + k * 2 FROM t");
  ASSERT_EQ(query.outputs.size(), 1);
  auto const& sum = std::get<BinaryExpr>(query.outputs.front().first->value);
  EXPECT_EQ(sum.op, BinaryOp::add);
  auto const& negative = std::get<UnaryExpr>(sum.left->value);
  EXPECT_EQ(negative.op, UnaryOp::minus);
  EXPECT_EQ(std::get<ColumnRef>(negative.operand->value).parts, Names{"v"});
  auto const& product = std::get<BinaryExpr>(sum.right->value);
  EXPECT_EQ(product.op, BinaryOp::multiply);
  EXPECT_EQ(std::get<ColumnRef>(product.left->value).parts, Names{"k"});
  EXPECT_EQ(std::get<NumberLiteral>(product.right->value).text, "2");
}

TEST(SqlParserTest, NumericLiteralsRequireSeparationFromAliases)
{
  EXPECT_THROW((void)parse("SELECT 0x10 FROM t"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT 1_000 FROM t"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT 123abc FROM t"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT 1.25e2abc FROM t"), std::invalid_argument);
  Query const query = parse("SELECT 123 abc, 1e3 AS n FROM t");
  ASSERT_EQ(query.outputs.size(), 2);
  EXPECT_EQ(query.outputs[0].second, "abc");
  EXPECT_EQ(query.outputs[1].second, "n");
}

TEST(SqlParserTest, ReservedWordsAreNotImplicitAliases)
{
  for (std::string modifier : {"SEMI", "ANTI", "ASOF", "GLOBAL", "NATURAL"}) {
    SCOPED_TRACE(modifier);
    EXPECT_THROW((void)parse("SELECT * FROM t " + modifier + " JOIN u ON k=j"),
                 NotImplementedError);
  }
  for (std::string keyword : {"lateral", "window", "over", "filter", "qualify"}) {
    SCOPED_TRACE(keyword);
    EXPECT_THROW((void)parse("SELECT k " + keyword + " FROM t"), NotImplementedError);
  }
  Query const query = parse(R"(SELECT k "filter" FROM t "asof")");
  EXPECT_EQ(query.outputs.at(0).second, "filter");
  EXPECT_EQ(query.sources.at(0).alias, "asof");
}

TEST(SqlParserTest, RejectsIncompleteAndUnsupportedSyntax)
{
  EXPECT_THROW((void)parse("SELECT 1e FROM t"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT 1E+ FROM t"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT 'abc FROM t"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT k FROM t /*"), std::invalid_argument);
  EXPECT_THROW((void)parse("SELECT * FROM t WHERE k IN (SELECT k FROM u"), std::invalid_argument);
  EXPECT_THROW((void)parse("WITH RECURSIVE x AS (SELECT k FROM t) SELECT * FROM x"),
               NotImplementedError);
  EXPECT_THROW((void)parse("SELECT * FROM t; SELECT * FROM u"), NotImplementedError);
}

}  // namespace
}  // namespace dbcompiler::sql
