/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compile_utilities.hpp"
#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/plan/concatenate.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/sql/binder.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>

#include <cudf/table/table.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <utility>

namespace dbcompiler::sql {
namespace {

constexpr int64_t wide_value = int64_t{1} << 40;
// Fits in INT64, but two of them do not.
constexpr int64_t large_value = 8'000'000'000'000'000'000LL;

class SqlBinderTest : public test::TestWithRmm {
 protected:
  Catalog catalog;
  void SetUp() override
  {
    catalog.register_table("t",
                           {{"k", DataType{DataType::INT32}},
                            {"v", DataType{DataType::INT64}},
                            {"Note", DataType{DataType::INT32, true}}});
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(test::make_int32_column({1, 2, 1}, stream()));
    columns.push_back(test::make_int64_column({wide_value, -3, wide_value}, stream()));
    columns.push_back(test::make_int32_column_with_validity({0, 2, 3}, {0, 1, 1}, stream()));
    catalog.append_partition("t", test::make_table(std::move(columns)));
  }
  BoundQuery bind(std::string_view statement) { return plan_sql(catalog, statement); }
  std::unique_ptr<cudf::table> execute(std::string_view statement)
  {
    auto bound    = bind(statement);
    auto compiled = test::compile_plan(*bound.plan, catalog);
    auto result   = to_cudf(compiled.execute(catalog, stream(), mr()), stream(), mr());
    stream().sync();
    return result;
  }
  template <class T>
  std::vector<T> values(std::string_view statement)
  { return values<T>(execute(statement)->view().column(0)); }
  template <class T>
  std::vector<T> values(cudf::column_view column)
  {
    EXPECT_EQ(column.null_count(), 0);
    if (column.type() != cudf::data_type{cudf::type_to_id<T>()}) {
      throw std::runtime_error{"Unexpected SQL result type"};
    }
    std::vector<T> data(column.size());
    DBCOMPILER_CUDA_TRY(
      cudaMemcpy(data.data(), column.data<T>(), data.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return data;
  }
  /// Copies the raw 128-bit integers of a DECIMAL128 column that must have the given scale.
  std::vector<__int128> wide_values(cudf::column_view column, int32_t scale)
  {
    EXPECT_EQ(column.type().id(), cudf::type_id::DECIMAL128);
    EXPECT_EQ(column.type().scale(), -scale);
    EXPECT_EQ(column.null_count(), 0);
    std::vector<__int128> data(column.size());
    DBCOMPILER_CUDA_TRY(cudaMemcpy(
      data.data(), column.head(), data.size() * sizeof(__int128), cudaMemcpyDeviceToHost));
    return data;
  }
};

TEST_F(SqlBinderTest, ResolvesAliasesAndQualifiedWildcards)
{
  auto bound = bind(R"(SELECT f.v AS amount,f."Note" AS note FROM t AS f WHERE k=1)");
  EXPECT_NE(dynamic_cast<ConcatenateNode const*>(bound.plan.get()), nullptr);
  EXPECT_EQ(bound.names, (std::vector<std::string>{"amount", "note"}));
  EXPECT_EQ(bound.types,
            (std::vector<DataType>{DataType{DataType::INT64}, DataType{DataType::INT32, true}}));
  EXPECT_EQ(bind("SELECT a.* FROM t a").names, (std::vector<std::string>{"k", "v", "Note"}));
  EXPECT_EQ(values<int64_t>("SELECT v AS amount FROM t WHERE k=1"),
            (std::vector<int64_t>{wide_value, wide_value}));
  auto empty = execute("SELECT * FROM t WHERE k>10");
  EXPECT_EQ(empty->num_rows(), 0);
  EXPECT_EQ(empty->num_columns(), 3);
}

TEST_F(SqlBinderTest, RejectsRunningOnSeveralInstances)
{
  // The binder places no exchanges, so each instance would count only its own share of the rows.
  BoundQuery bound       = bind("SELECT COUNT(*) FROM t");
  CompiledQuery compiled = test::compile_plan(*bound.plan, catalog);
  ExecuteOptions options;
  options.num_instances = 2;
  EXPECT_THROW((void)compiled.execute(catalog, stream(), mr(), options), NotImplementedError);
  // The same compiled query still runs with one instance.
  EXPECT_EQ(compiled.execute(catalog, stream(), mr())->num_rows(), 1);
  stream().sync();
}

TEST_F(SqlBinderTest, RejectsUnknownAmbiguousAndShadowedNames)
{
  for (auto statement : {"SELECT missing FROM t",
                         "SELECT t.v FROM t f",
                         "SELECT x.* FROM t",
                         "SELECT v AS amount FROM t WHERE amount=1",
                         "SELECT k FROM t a JOIN t b ON a.k=b.k",
                         "SELECT k FROM t WHERE EXISTS (SELECT missing FROM t u WHERE u.k=t.k)",
                         "SELECT k FROM t x WHERE EXISTS (SELECT 1 FROM (SELECT k AS inner_key "
                         "FROM t) x WHERE x.k=x.inner_key)"}) {
    SCOPED_TRACE(statement);
    EXPECT_THROW(bind(statement), std::invalid_argument);
  }
  EXPECT_EQ(values<int32_t>("SELECT k FROM t x WHERE EXISTS (SELECT 1 FROM (SELECT k AS inner_key "
                            "FROM t WHERE k=2) y WHERE x.k=y.inner_key)"),
            std::vector<int32_t>{2});
}

TEST_F(SqlBinderTest, RejectsLimitOutsideEngineRange)
{ EXPECT_THROW(bind("SELECT k FROM t ORDER BY k LIMIT 4294967296"), std::invalid_argument); }

TEST_F(SqlBinderTest, RejectsUnsupportedQueriesBeforeCompilation)
{
  for (auto statement : {"SELECT k FROM t LIMIT 0",
                         "SELECT k FROM t HAVING k=1",
                         "SELECT COUNT(missing.*) FROM t",
                         "SELECT COUNT(t.*) FROM t",
                         "SELECT k FROM t WHERE EXISTS "
                         "(SELECT 1 FROM t u WHERE u.k=t.k ORDER BY u.k)",
                         "SELECT a.v FROM t a,t b",
                         "SELECT a.v FROM t a JOIN t b ON a.v>b.v",
                         "SELECT k FROM t WHERE v IN (SELECT b.v FROM t b WHERE b.k=t.k)",
                         "SELECT k FROM t WHERE k=(SELECT COUNT(*) FROM t ORDER BY 1 LIMIT 0)",
                         // An outer row without matching inner rows must see the value zero here.
                         "SELECT k FROM t a WHERE 0=(SELECT CASE WHEN AVG(b.v) IS NULL THEN 0 "
                         "ELSE 1 END FROM t b WHERE b.k=a.k)",
                         "SELECT CAST(0.5 AS FLOAT) FROM t",
                         "SELECT CAST(123 AS DECIMAL(8,2)) FROM t",
                         "SELECT CAST(123 AS NUMERIC) FROM t",
                         "SELECT CAST(k AS DOUBLE) FROM t",
                         "SELECT CAST(v AS DOUBLE) FROM t",
                         "SELECT 9223372036854775808 FROM t",
                         "SELECT -9223372036854775809 FROM t"}) {
    SCOPED_TRACE(statement);
    EXPECT_THROW(bind(statement), NotImplementedError);
  }
}

TEST_F(SqlBinderTest, ScalarSubqueryMustBeADirectComparisonOperand)
{
  EXPECT_THROW(bind("SELECT k FROM t WHERE k=CASE WHEN k=2 THEN "
                    "(SELECT SUM(k) FROM t WHERE k>10) ELSE 1 END"),
               NotImplementedError);
  EXPECT_THROW(bind("SELECT k FROM t WHERE (SELECT SUM(k) FROM t)+1=k"), NotImplementedError);
  EXPECT_THROW(bind("SELECT k FROM t WHERE (SELECT SUM(k) FROM t)=(SELECT SUM(v) FROM t)"),
               NotImplementedError);
  EXPECT_EQ(values<int32_t>("SELECT k FROM t WHERE (SELECT SUM(k) FROM t WHERE k=1)=k"),
            std::vector<int32_t>{2});
  EXPECT_EQ(execute("SELECT k FROM t WHERE k=(SELECT SUM(k) FROM t WHERE k>10)")->num_rows(), 0);
}

TEST_F(SqlBinderTest, SelfJoinKeepsDistinctColumnReferences)
{
  EXPECT_EQ(
    values<int32_t>(
      "SELECT b.k FROM t a JOIN (SELECT k-1 AS shifted, k FROM t) b ON a.k=b.shifted WHERE a.k=1"),
    (std::vector<int32_t>{2, 2}));
}

TEST_F(SqlBinderTest, RejectsMixedJoinSyntaxInEitherOrder)
{
  for (auto statement : {"SELECT a.k FROM t a, t b JOIN t c ON b.k=c.k WHERE a.k=b.k",
                         "SELECT a.k FROM t a JOIN t b ON a.k=b.k, t c WHERE b.k=c.k"}) {
    try {
      bind(statement);
      FAIL() << statement;
    } catch (NotImplementedError const& error) {
      EXPECT_NE(std::string{error.what()}.find("Mixing comma"), std::string::npos);
    }
  }
}

TEST_F(SqlBinderTest, MinAndMaxUseDistinctAggregates)
{
  EXPECT_EQ(values<int32_t>("SELECT k FROM t GROUP BY k HAVING MIN(v)<0 AND MAX(v)<0"),
            std::vector<int32_t>{2});
  EXPECT_EQ(execute("SELECT COUNT(*) FROM t GROUP BY k-k HAVING MIN(v)<0 AND MAX(v)>0")->num_rows(),
            1);
  EXPECT_THROW(bind("SELECT median(v) FROM t"), NotImplementedError);
}

TEST_F(SqlBinderTest, ValidatesGroupAndOrderOrdinals)
{
  for (std::string clause : {"GROUP BY", "ORDER BY"}) {
    for (std::string ordinal : {"0", "2", "18446744073709551616"}) {
      EXPECT_THROW(bind("SELECT k FROM t " + clause + " " + ordinal), std::invalid_argument);
    }
  }
  EXPECT_EQ(values<int32_t>("SELECT k FROM t GROUP BY 1 ORDER BY 1"), (std::vector<int32_t>{1, 2}));
}

TEST_F(SqlBinderTest, IntegerWidthsAndDecimalScales)
{
  auto bound = bind(
    "SELECT k*k,k*v,v*2,CASE WHEN k=1 THEN v ELSE 1.0 END,CASE WHEN k=1 THEN 0.5 ELSE v END FROM "
    "t");
  EXPECT_EQ(bound.types,
            (std::vector<DataType>{DataType{DataType::INT32},
                                   DataType{DataType::INT64},
                                   DataType{DataType::INT64},
                                   DataType{DataType::INT64},
                                   DataType{DataType::DECIMAL64, 1}}));
  auto sums = bind("SELECT SUM(k*0.00001),SUM(k*0.000001),SUM(k*k) FROM t");
  EXPECT_EQ(sums.types,
            (std::vector<DataType>{DataType{DataType::DECIMAL128, 5, true},
                                   DataType{DataType::DECIMAL128, 6, true},
                                   DataType{DataType::INT64, true}}));
  for (int64_t boundary : {INT64_MIN, INT64_MAX}) {
    EXPECT_EQ(values<int64_t>("SELECT " + std::to_string(boundary) + " FROM t WHERE k=2"),
              std::vector<int64_t>{boundary});
  }
  EXPECT_EQ(values<int32_t>("SELECT k FROM t WHERE k+10>11.0000000001"), std::vector<int32_t>{2});
  EXPECT_EQ(values<int64_t>("SELECT SUM(-v) FROM t"), std::vector<int64_t>{3 - 2 * wide_value});
  EXPECT_EQ(values<int64_t>("SELECT SUM(k*1000000000) FROM t"), std::vector<int64_t>{4000000000});
  EXPECT_EQ(values<int64_t>("SELECT COUNT(DISTINCT v+1.0) FROM t"), std::vector<int64_t>{2});
  EXPECT_EQ(values<int64_t>("SELECT SUM(CASE WHEN k=1 THEN v+1.0 ELSE v-1 END) FROM t"),
            std::vector<int64_t>{2 * wide_value - 2});
}

TEST_F(SqlBinderTest, DecimalSumCarriesIntoHighWordAtAnyScale)
{
  // Each scaled value fits in INT64, but the sum of three rows exceeds even UINT64_MAX. The
  // scale must not decide whether the total is accumulated in 128 bits.
  for (auto const& [literal, scale] :
       {std::pair{"80000000000000000.00", 2}, std::pair{"8000000000000.000000", 6}}) {
    SCOPED_TRACE(literal);
    auto result = execute("SELECT SUM(" + std::string{literal} + ") FROM t");
    ASSERT_EQ(result->num_rows(), 1);
    EXPECT_EQ(wide_values(result->view().column(0), scale),
              std::vector<__int128>{__int128{3} * large_value});
  }
  // The two rows of k=1 pass INT64_MAX. A 64-bit total would turn negative and drop that group.
  EXPECT_EQ(
    values<int32_t>("SELECT k FROM t GROUP BY k HAVING SUM(80000000000000000.00)>0 ORDER BY k"),
    (std::vector<int32_t>{1, 2}));
}

TEST_F(SqlBinderTest, WideSumsFeedCastsDivisionAndExtrema)
{
  // In raw units, store 10 totals twice `large_value` and store 22 its negation. Both totals are
  // beyond 64 bits, so a consumer that read only the low word would get them wrong.
  catalog.register_table("sales",
                         {{"region", DataType{DataType::INT32}},
                          {"store", DataType{DataType::INT32}},
                          {"amount", DataType{DataType::DECIMAL64, 2}}});
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(test::make_int32_column({1, 1, 1, 2, 2, 2, 2, 2}, stream()));
  columns.push_back(test::make_int32_column({10, 10, 11, 20, 21, 21, 22, 22}, stream()));
  columns.push_back(test::make_decimal64_column(
    {large_value, large_value, 500, -700, large_value, -300, -large_value, -large_value},
    2,
    stream()));
  catalog.append_partition("sales", test::make_table(std::move(columns)));
  __int128 const store_total = __int128{2} * large_value;

  auto overall = execute(
    "SELECT MIN(total),MAX(total) FROM "
    "(SELECT store,SUM(amount) AS total FROM sales GROUP BY store) s");
  ASSERT_EQ(overall->num_rows(), 1);
  EXPECT_EQ(wide_values(overall->view().column(0), 2), std::vector<__int128>{-store_total});
  EXPECT_EQ(wide_values(overall->view().column(1), 2), std::vector<__int128>{store_total});

  auto regional = execute(
    "SELECT region,MIN(total),MAX(total) FROM (SELECT region,store,SUM(amount) AS total "
    "FROM sales GROUP BY region,store) s GROUP BY region ORDER BY region");
  EXPECT_EQ(values<int32_t>(regional->view().column(0)), (std::vector<int32_t>{1, 2}));
  EXPECT_EQ(wide_values(regional->view().column(1), 2), (std::vector<__int128>{500, -store_total}));
  EXPECT_EQ(wide_values(regional->view().column(2), 2),
            (std::vector<__int128>{store_total, __int128{large_value} - 300}));

  // Store 10 totals 1.6e17, which FLOAT64 represents exactly.
  EXPECT_EQ(values<double>("SELECT CAST(SUM(amount) AS DOUBLE) FROM sales WHERE store=10"),
            std::vector<double>{1.6e17});
  EXPECT_EQ(values<double>("SELECT SUM(amount)/2.0 FROM sales WHERE store=10"),
            std::vector<double>{8e16});
  EXPECT_EQ(values<double>("SELECT CAST(SUM(k*0.000001) AS DOUBLE) FROM t"),
            std::vector<double>{4e-6});

  // At scale zero the divisor is one. A total of 2^53+3 lies halfway between two FLOAT64 values
  // and rounds to the even one.
  catalog.register_table("counts", {{"units", DataType{DataType::DECIMAL64, 0}}});
  std::vector<std::unique_ptr<Column>> units;
  units.push_back(test::make_decimal64_column({int64_t{1} << 53, 3}, 0, stream()));
  catalog.append_partition("counts", test::make_table(std::move(units)));
  EXPECT_EQ(values<double>("SELECT CAST(SUM(units) AS DOUBLE) FROM counts"),
            std::vector<double>{9007199254740996.0});
}

TEST_F(SqlBinderTest, EmptyScalarAggregatesAndGroupedAverage)
{
  auto result = execute("SELECT SUM(v),COUNT(*),MIN(v),MAX(v),AVG(v) FROM t WHERE k>10");
  ASSERT_EQ(result->num_rows(), 1);
  ASSERT_EQ(result->num_columns(), 5);
  for (int position : {0, 2, 3, 4}) {
    EXPECT_EQ(result->view().column(position).null_count(), 1);
  }
  EXPECT_EQ(values<int64_t>(result->view().column(1)), std::vector<int64_t>{0});
  EXPECT_EQ(execute("SELECT k,AVG(v) FROM t WHERE k>10 GROUP BY k")->num_rows(), 0);
  EXPECT_EQ(values<int64_t>("SELECT SUM(v) FROM t"), std::vector<int64_t>{2 * wide_value - 3});
}

TEST_F(SqlBinderTest, RejectsEmptySensitiveAggregatesInMembershipTests)
{
  // A matching literal determines the result even when the aggregate is NULL.
  EXPECT_THROW(bind("SELECT 1 IN (1, SUM(v)) FROM t WHERE k>10"), NotImplementedError);
  EXPECT_THROW(bind("SELECT 1 NOT IN (1, MAX(v)) FROM t WHERE k>10"), NotImplementedError);
}

TEST_F(SqlBinderTest, GroupingHavingAndJoins)
{
  EXPECT_THROW(bind("SELECT k,COUNT(*) FROM t GROUP BY k HAVING v>0"), std::invalid_argument);
  EXPECT_THROW(bind("SELECT COUNT(DISTINCT *) FROM t"), std::invalid_argument);
  EXPECT_THROW(bind("SELECT COUNT(DISTINCT k,v) FROM t"), std::invalid_argument);
  EXPECT_EQ(values<int64_t>("SELECT COUNT(*) AS k FROM t GROUP BY k HAVING k=2"),
            std::vector<int64_t>{1});
  EXPECT_EQ(values<int64_t>("SELECT COUNT(*) AS n FROM t GROUP BY k HAVING n=2"),
            std::vector<int64_t>{2});
  EXPECT_EQ(values<int64_t>("SELECT COUNT(*) AS v FROM t GROUP BY k HAVING MAX(v)>0"),
            std::vector<int64_t>{2});
  EXPECT_EQ(
    values<int64_t>(
      "WITH pairs AS (SELECT DISTINCT k FROM t) SELECT COUNT(*) FROM t JOIN pairs ON t.k=pairs.k"),
    std::vector<int64_t>{3});
  EXPECT_EQ(values<int64_t>("SELECT COUNT(*) FROM t a,t b WHERE a.k=b.k"), std::vector<int64_t>{5});
  EXPECT_EQ(values<int64_t>("SELECT COUNT(*) FROM t a JOIN t b ON a.k=b.k AND a.v>b.k"),
            std::vector<int64_t>{4});
  EXPECT_EQ(values<int64_t>("SELECT COUNT(*) FROM t a JOIN t b ON a.k=b.k AND a.v>b.v"),
            std::vector<int64_t>{0});
}

TEST_F(SqlBinderTest, ScientificNotation)
{
  EXPECT_EQ(values<double>("SELECT CAST(1.25e+2 AS DOUBLE) FROM t WHERE k=2"),
            std::vector<double>{125.0});
  EXPECT_EQ(values<double>("SELECT CAST(25E-2 AS DOUBLE) FROM t WHERE k=2"),
            std::vector<double>{0.25});
  for (std::string exponent : {"+2147483648", "-2147483649", "-2147483648"}) {
    EXPECT_THROW(bind("SELECT 1e" + exponent + " FROM t"), NotImplementedError);
  }
}

TEST_F(SqlBinderTest, SubstringBounds)
{
  catalog.register_table("labels", {{"s", DataType{DataType::STRING}}});
  EXPECT_NO_THROW(bind("SELECT SUBSTRING(s FROM 1 FOR 0), SUBSTR(s,1,65535) FROM labels"));
  for (std::string bounds : {"0,1", "1,65536", "2147483648,1", "1,2147483648", "1,1.5"}) {
    EXPECT_THROW(bind("SELECT SUBSTR(s," + bounds + ") FROM labels"), std::invalid_argument);
  }
  EXPECT_THROW(bind("SELECT SUBSTR(s,1,s) FROM labels"), NotImplementedError);
}

TEST_F(SqlBinderTest, BinaryOperatorMapping)
{
  EXPECT_EQ(values<int32_t>("SELECT (k+3)*2-1 FROM t WHERE "
                            "(k>1 AND k<=2 AND v<0 AND v>=-3) OR (k=1 AND k<>1)"),
            std::vector<int32_t>{9});
  EXPECT_EQ(values<double>("SELECT 3.0/2.0 FROM t WHERE k!=1"), std::vector<double>{1.5});
  EXPECT_THROW(bind("SELECT k%2 FROM t"), NotImplementedError);
}

TEST_F(SqlBinderTest, ReportsUnsupportedNullLiterals)
{
  for (auto statement : {"SELECT NULL FROM t",
                         "SELECT CASE WHEN k=1 THEN v END FROM t",
                         "SELECT CASE WHEN k=1 THEN NULL ELSE v END FROM t"}) {
    try {
      bind(statement);
      FAIL() << statement;
    } catch (NotImplementedError const& error) {
      EXPECT_NE(std::string{error.what()}.find("NULL literal"), std::string::npos);
    }
  }
  EXPECT_NO_THROW(bind(R"(SELECT k FROM t WHERE "Note" IS NULL)"));
}

TEST_F(SqlBinderTest, DecimalToDoubleRoundsOnce)
{
  constexpr int64_t base = int64_t{1} << 53;
  std::vector<int64_t> raw;
  std::vector<double> expected;
  for (int sign : {1, -1}) {
    for (int offset : {99, 100, 101, 150, 299, 300, 301}) {
      raw.push_back(sign * (base * 100 + offset));
      expected.push_back(sign * (base + (offset <= 100 ? 0 : offset < 300 ? 2 : 4)));
    }
  }
  catalog.register_table("scaled", {{"amount", DataType{DataType::DECIMAL64, 2}}});
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(test::make_decimal64_column(raw, 2, stream()));
  catalog.append_partition("scaled", test::make_table(std::move(columns)));
  auto actual = values<double>("SELECT CAST(amount AS DOUBLE) FROM scaled");
  std::ranges::sort(actual);
  std::ranges::sort(expected);
  EXPECT_EQ(actual, expected);
}
}  // namespace
}  // namespace dbcompiler::sql
