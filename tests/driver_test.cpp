/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// End-to-end tests of the plan driver: a Q1-shaped plan (TableScanNode -> grouped AggregationNode
// with a fused predicate) is compiled with compile_plan and executed against a Catalog. Negative
// tests cover the plan shapes the driver rejects and the catalog validation of scan names and
// column references.

#include "compile_utilities.hpp"
#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/exchange.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/materialize.hpp>
#include <dbcompiler/plan/project.hpp>
#include <dbcompiler/plan/reusable_materialize.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace dbcompiler;
using dbcompiler::test::compile_plan;
using dbcompiler::test::make_decimal64_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::make_string_column;
using dbcompiler::test::read_column;
using dbcompiler::test::read_strings;

class DriverTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }

  // Registers a three-column table whose scan projection ("store", "amount") is a strict subset
  // in a different position than the registered schema ({extra, store, amount}), so the driver's
  // name -> schema-index mapping is actually exercised.
  Catalog make_sales_catalog(std::vector<std::vector<int32_t>> const& store_partitions,
                             std::vector<std::vector<int32_t>> const& amount_partitions)
  {
    Catalog catalog;
    catalog.register_table("sales",
                           {{"extra", DataType{DataType::INT32}},
                            {"store", DataType{DataType::INT32}},
                            {"amount", DataType{DataType::INT32}}});
    for (std::size_t partition_idx = 0; partition_idx < store_partitions.size(); ++partition_idx) {
      std::vector<int32_t> const extra(store_partitions[partition_idx].size(), 0);
      std::vector<std::unique_ptr<Column>> columns;
      columns.push_back(make_int32_column(extra, stream()));
      columns.push_back(make_int32_column(store_partitions[partition_idx], stream()));
      columns.push_back(make_int32_column(amount_partitions[partition_idx], stream()));
      catalog.append_partition("sales", dbcompiler::test::make_table(std::move(columns)));
    }
    return catalog;
  }

  // SELECT store, SUM(amount), COUNT(*) FROM sales WHERE store < `store_limit` GROUP BY store.
  std::shared_ptr<AggregationNode const> make_sales_plan(int32_t store_limit,
                                                         AggregationNode::Tuning tuning = {})
  {
    auto scan =
      std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
    auto store     = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto amount    = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
    auto predicate = std::make_shared<BinaryExpression>(
      BinaryOperator::LESS, store, std::make_shared<LiteralExpression>(store_limit));
    std::vector<AggregationNode::Aggregate> aggregates{
      {amount, AggregationNode::AggregateFunction::SUM},
      {nullptr, AggregationNode::AggregateFunction::COUNT}};
    return std::make_shared<AggregationNode>(scan,
                                             predicate,
                                             aggregates,
                                             std::vector<std::shared_ptr<Expression const>>{store},
                                             std::move(tuning));
  }

  struct GroupExpectation {
    int64_t sum;
    int64_t count;
  };

  std::map<int32_t, GroupExpectation> host_reference(
    std::vector<std::vector<int32_t>> const& store_partitions,
    std::vector<std::vector<int32_t>> const& amount_partitions,
    int32_t store_limit)
  {
    std::map<int32_t, GroupExpectation> expected;
    for (std::size_t partition_idx = 0; partition_idx < store_partitions.size(); ++partition_idx) {
      for (std::size_t row_idx = 0; row_idx < store_partitions[partition_idx].size(); ++row_idx) {
        int32_t const store = store_partitions[partition_idx][row_idx];
        if (store >= store_limit) { continue; }
        expected[store].sum += amount_partitions[partition_idx][row_idx];
        expected[store].count += 1;
      }
    }
    return expected;
  }

  std::map<int32_t, GroupExpectation> read_result(Table const& result)
  {
    std::vector<int32_t> keys = read_column<int32_t>(result.column(0), result.num_rows(), stream());
    std::vector<int64_t> sums = read_column<int64_t>(result.column(1), result.num_rows(), stream());
    std::vector<int64_t> counts =
      read_column<int64_t>(result.column(2), result.num_rows(), stream());
    std::map<int32_t, GroupExpectation> groups;
    for (SizeType row_idx = 0; row_idx < result.num_rows(); ++row_idx) {
      groups[keys[row_idx]] = {sums[row_idx], counts[row_idx]};
    }
    return groups;
  }

  template <typename T>
  std::vector<T> read_logical_column(Table const& result, SizeType column_idx)
  {
    Column const* column = result.column(column_idx);
    std::vector<T> data  = read_column<T>(column, result.num_rows(), stream());
    std::shared_ptr<PositionList> const& pos_list = column->pos_list();
    if (pos_list == nullptr) { return data; }

    std::vector<SizeType> positions(pos_list->size());
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(positions.data(),
                                        pos_list->indices(),
                                        positions.size() * sizeof(SizeType),
                                        cudaMemcpyDeviceToHost,
                                        stream().get()));
    stream().sync();

    std::vector<T> logical_values;
    logical_values.reserve(positions.size());
    for (SizeType const position : positions) {
      logical_values.push_back(data[position]);
    }
    return logical_values;
  }
};

TEST_F(DriverTest, CompilesAndExecutesFilteredGroupedAggregate)
{
  // Four partitions of 500 rows: several chunks per run, one per worker in the 4-thread runs.
  std::vector<std::vector<int32_t>> store_partitions(4);
  std::vector<std::vector<int32_t>> amount_partitions(4);
  for (int32_t partition_idx = 0; partition_idx < 4; ++partition_idx) {
    for (int32_t row_idx = 0; row_idx < 500; ++row_idx) {
      store_partitions[partition_idx].push_back(row_idx % 5);
      amount_partitions[partition_idx].push_back(row_idx + 500 * partition_idx);
    }
  }
  Catalog catalog = make_sales_catalog(store_partitions, amount_partitions);

  constexpr int32_t store_limit = 3;
  AggregationNode::Tuning tuning;
  tuning.mapping_preload_columns              = {0};
  tuning.aggregate_preload_columns            = {1};
  tuning.preload_tile_rows                    = 256;
  std::shared_ptr<AggregationNode const> plan = make_sales_plan(store_limit, std::move(tuning));
  CompiledQuery query                         = compile_plan(*plan, catalog);

  std::map<int32_t, GroupExpectation> const expected =
    host_reference(store_partitions, amount_partitions, store_limit);

  // Run the same compiled query repeatedly without recompiling under different worker counts,
  // confirming that each run wires fresh state and the worker count does not change the result.
  for (SizeType const num_threads : {SizeType{1}, SizeType{4}}) {
    ExecuteOptions options;
    options.num_threads           = num_threads;
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), options);
    stream().sync();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_columns(), 3u);
    std::map<int32_t, GroupExpectation> const groups = read_result(*result);
    ASSERT_EQ(groups.size(), expected.size());
    for (auto const& [key, expectation] : expected) {
      ASSERT_TRUE(groups.contains(key));
      EXPECT_EQ(groups.at(key).sum, expectation.sum) << "key " << key << " threads " << num_threads;
      EXPECT_EQ(groups.at(key).count, expectation.count)
        << "key " << key << " threads " << num_threads;
    }
  }
}

TEST_F(DriverTest, MaterializesSelectedFilteredColumns)
{
  std::vector<std::vector<int32_t>> const stores{{0, 1, 2, 3, 1}};
  std::vector<std::vector<int32_t>> const amounts{{10, 20, 30, 40, 50}};
  Catalog catalog = make_sales_catalog(stores, amounts);

  std::shared_ptr<TableScanNode> scan =
    std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  std::shared_ptr<ColumnRefExpression> scan_store =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  std::shared_ptr<Expression const> predicate = std::make_shared<BinaryExpression>(
    BinaryOperator::LESS, scan_store, std::make_shared<LiteralExpression>(3));
  std::shared_ptr<FilterNode> filtered =
    std::make_shared<FilterNode>(scan, predicate, TmaPreloadConfig{{0}, 256});
  std::shared_ptr<MaterializeNode> materialized =
    std::make_shared<MaterializeNode>(filtered, std::vector<SizeType>{0, 1});
  std::shared_ptr<ColumnRefExpression> store =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  std::shared_ptr<ColumnRefExpression> amount =
    std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  AggregationNode plan{materialized,
                       /*predicate=*/nullptr,
                       {{amount, AggregationNode::AggregateFunction::SUM}},
                       {store},
                       AggregationNode::Tuning{}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_NE(result, nullptr);

  std::vector<int32_t> keys = read_column<int32_t>(result->column(0), result->num_rows(), stream());
  std::vector<int64_t> sums = read_column<int64_t>(result->column(1), result->num_rows(), stream());
  std::map<int32_t, int64_t> groups;
  for (SizeType row_idx = 0; row_idx < result->num_rows(); ++row_idx) {
    groups[keys[row_idx]] = sums[row_idx];
  }
  std::map<int32_t, int64_t> const expected{{0, 10}, {1, 70}, {2, 30}};
  EXPECT_EQ(groups, expected);
}

TEST_F(DriverTest, UnfilteredAggregateCompiles)
{
  std::vector<std::vector<int32_t>> const stores{{0, 1, 0, 1, 2}};
  std::vector<std::vector<int32_t>> const amounts{{10, 20, 30, 40, 50}};
  Catalog catalog = make_sales_catalog(stores, amounts);

  auto scan = std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  auto store  = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  AggregationNode plan{scan,
                       /*predicate=*/nullptr,
                       {{amount, AggregationNode::AggregateFunction::SUM}},
                       {store},
                       AggregationNode::Tuning{}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_NE(result, nullptr);
  std::vector<int32_t> keys = read_column<int32_t>(result->column(0), result->num_rows(), stream());
  std::vector<int64_t> sums = read_column<int64_t>(result->column(1), result->num_rows(), stream());
  std::map<int32_t, int64_t> groups;
  for (SizeType row_idx = 0; row_idx < result->num_rows(); ++row_idx) {
    groups[keys[row_idx]] = sums[row_idx];
  }
  std::map<int32_t, int64_t> const expected{{0, 40}, {1, 60}, {2, 50}};
  EXPECT_EQ(groups, expected);
}

TEST_F(DriverTest, GroupsByYearDerivedFromDateAcrossChunks)
{
  Catalog catalog;
  catalog.register_table(
    "events", {{"event_date", DataType{DataType::DATE}}, {"amount", DataType{DataType::INT32}}});
  auto append_partition = [&](std::vector<int32_t> const& dates,
                              std::vector<int32_t> const& amounts) {
    std::unique_ptr<rmm::device_buffer> date_buffer =
      dbcompiler::test::copy_host_to_device(dates, stream());
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(std::make_unique<Column>(DataType{DataType::DATE},
                                               static_cast<SizeType>(dates.size()),
                                               Buffer{std::move(date_buffer)}));
    columns.push_back(make_int32_column(amounts, stream()));
    catalog.append_partition("events", dbcompiler::test::make_table(std::move(columns)));
  };
  append_partition({-1, 0}, {1, 2});
  append_partition({364, 365}, {3, 4});
  append_partition({-365, 729}, {5, 6});
  append_partition({730, 10957}, {7, 8});

  std::shared_ptr<TableScanNode> scan =
    std::make_shared<TableScanNode>("events", std::vector<std::string>{"event_date", "amount"});
  std::shared_ptr<ColumnRefExpression> date =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::DATE});
  std::shared_ptr<UnaryExpression> year =
    std::make_shared<UnaryExpression>(UnaryOperator::YEAR, date);
  std::shared_ptr<ColumnRefExpression> amount =
    std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  AggregationNode plan{scan,
                       /*predicate=*/nullptr,
                       {{amount, AggregationNode::AggregateFunction::SUM}},
                       {year},
                       AggregationNode::Tuning{}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_NE(result, nullptr);

  std::vector<int64_t> years =
    read_column<int64_t>(result->column(0), result->num_rows(), stream());
  std::vector<int64_t> sums = read_column<int64_t>(result->column(1), result->num_rows(), stream());
  std::map<int64_t, int64_t> groups;
  for (SizeType row_idx = 0; row_idx < result->num_rows(); ++row_idx) {
    groups[years[row_idx]] = sums[row_idx];
  }
  std::map<int64_t, int64_t> const expected{{1969, 6}, {1970, 5}, {1971, 10}, {1972, 7}, {2000, 8}};
  EXPECT_EQ(groups, expected);
}

// SELECT store, SUM(amount), COUNT(*) FROM sales GROUP BY store ORDER BY SUM(amount) DESC, store.
// The aggregation finishes the scan pipeline, so the sort has to run as a second pipeline fed by
// a transfer-mode ResultEmitter. Execute twice to ensure each run wires fresh sink instances.
TEST_F(DriverTest, SortsAggregateResultInAContinuationPipeline)
{
  std::vector<std::vector<int32_t>> const stores{{2, 0, 1, 2}, {1, 0, 2}};
  std::vector<std::vector<int32_t>> const amounts{{10, 40, 20, 5}, {30, 2, 1}};
  Catalog catalog = make_sales_catalog(stores, amounts);

  std::shared_ptr<TableScanNode> scan =
    std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  std::shared_ptr<ColumnRefExpression> store =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  std::shared_ptr<ColumnRefExpression> amount =
    std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  std::shared_ptr<AggregationNode> aggregation = std::make_shared<AggregationNode>(
    scan,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{amount, AggregationNode::AggregateFunction::SUM},
                                            {nullptr, AggregationNode::AggregateFunction::COUNT}},
    std::vector<std::shared_ptr<Expression const>>{store},
    AggregationNode::Tuning{});
  SortNode const plan{
    aggregation, {{.column_idx = 1, .ascending = false}, {.column_idx = 0, .ascending = true}}};

  CompiledQuery query = compile_plan(plan, catalog);
  for (int run_idx = 0; run_idx < 2; ++run_idx) {
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    stream().sync();

    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_rows(), 3u);
    EXPECT_EQ(read_logical_column<int32_t>(*result, 0), (std::vector<int32_t>{1, 0, 2}));
    EXPECT_EQ(read_logical_column<int64_t>(*result, 1), (std::vector<int64_t>{50, 42, 16}));
    EXPECT_EQ(read_logical_column<int64_t>(*result, 2), (std::vector<int64_t>{2, 2, 3}));
  }
}

TEST_F(DriverTest, ProjectsExpressionsAfterAnAggregate)
{
  Catalog catalog = make_sales_catalog({{0, 1, 2, 3}}, {{10, 20, 30, 40}});

  std::shared_ptr<TableScanNode> scan =
    std::make_shared<TableScanNode>("sales", std::vector<std::string>{"amount"});
  std::shared_ptr<ColumnRefExpression> amount =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  std::shared_ptr<AggregationNode> aggregate = std::make_shared<AggregationNode>(
    scan,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{amount, AggregationNode::AggregateFunction::SUM},
                                            {nullptr, AggregationNode::AggregateFunction::COUNT}},
    std::vector<std::shared_ptr<Expression const>>{},
    AggregationNode::Tuning{});

  DataType const int64_type{DataType::INT64};
  auto sum       = std::make_shared<ColumnRefExpression>(0u, int64_type);
  auto count     = std::make_shared<ColumnRefExpression>(1u, int64_type);
  auto average   = std::make_shared<BinaryExpression>(BinaryOperator::DIV, sum, count);
  auto projected = std::make_shared<ProjectNode>(
    aggregate,
    std::vector<ProjectNode::Projection>{SizeType{0}, average, SizeType{1}},
    TmaPreloadConfig{{0, 1}, 256});
  SortNode const plan{projected, {{.column_idx = 0}}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
  stream().sync();

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1u);
  ASSERT_EQ(result->num_columns(), 3u);
  EXPECT_EQ(read_column<int64_t>(result->column(0), 1u, stream()), (std::vector<int64_t>{100}));
  EXPECT_EQ(read_column<int64_t>(result->column(1), 1u, stream()), (std::vector<int64_t>{25}));
  EXPECT_EQ(read_column<int64_t>(result->column(2), 1u, stream()), (std::vector<int64_t>{4}));
}

// Q4-shaped four-pipeline plan:
//   orders filter -> build-left join sink
//   lineitem scan -> semi-join probe sink
//   matched-order emit -> local/global groupby sink
//   grouped result emit -> sort sink
// Phone numbers with two-character country codes, as in TPC-H Q22, plus a few short strings so both
// the inline and the out-of-line source paths of the substring are exercised.
Catalog make_customer_catalog(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  Catalog catalog;
  catalog.register_table("customer",
                         {{"c_id", DataType{DataType::INT32}},
                          {"c_phone", DataType{DataType::STRING}},
                          {"c_acctbal", DataType{DataType::INT32}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({1, 2, 3}, stream));
    columns.push_back(make_string_column({"13-123-456", "31-555-000", "13-999-111"}, stream, mr));
    columns.push_back(make_int32_column({10, 20, 30}, stream));
    catalog.append_partition("customer", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({4, 5, 6}, stream));
    columns.push_back(make_string_column({"23-0", "13-7", "1"}, stream, mr));
    columns.push_back(make_int32_column({40, 50, 60}, stream));
    catalog.append_partition("customer", dbcompiler::test::make_table(std::move(columns)));
  }
  return catalog;
}

TEST_F(DriverTest, FiltersOnASubstringOfStringColumns)
{
  Catalog catalog = make_customer_catalog(stream(), mr());
  DataType const string_type{DataType::STRING};
  auto scan =
    std::make_shared<TableScanNode>("customer", std::vector<std::string>{"c_id", "c_phone"});
  auto phone = std::make_shared<ColumnRefExpression>(1u, string_type);

  // A two-byte prefix, so every result is inline whatever the source looked like.
  auto is_thirteen = std::make_shared<BinaryExpression>(
    BinaryOperator::EQUAL,
    std::make_shared<SubstringExpression>(phone, 1, 2),
    std::make_shared<LiteralExpression>(LiteralExpression::string("13")));
  SortNode const prefix_plan{std::make_shared<FilterNode>(scan, is_thirteen), {{.column_idx = 0}}};
  CompiledQuery prefix_query    = compile_plan(prefix_plan, catalog);
  std::unique_ptr<Table> result = prefix_query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(read_logical_column<int32_t>(*result, 0), (std::vector<int32_t>{1, 3, 5}));

  // A start inside a word exercises the register realignment of out-of-line sources.
  auto is_dash_zero = std::make_shared<BinaryExpression>(
    BinaryOperator::EQUAL,
    std::make_shared<SubstringExpression>(phone, 3, 3),
    std::make_shared<LiteralExpression>(LiteralExpression::string("-99")));
  SortNode const inner_plan{std::make_shared<FilterNode>(scan, is_dash_zero), {{.column_idx = 0}}};
  CompiledQuery inner_query = compile_plan(inner_plan, catalog);
  result                    = inner_query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_EQ(result->num_rows(), 1u);
  EXPECT_EQ(read_logical_column<int32_t>(*result, 0), (std::vector<int32_t>{3}));

  // A substring of an inline-only substring reads the inner word directly and never touches varlen.
  auto nested = std::make_shared<BinaryExpression>(
    BinaryOperator::EQUAL,
    std::make_shared<SubstringExpression>(std::make_shared<SubstringExpression>(phone, 1, 4), 3, 2),
    std::make_shared<LiteralExpression>(LiteralExpression::string("-1")));
  SortNode const nested_plan{std::make_shared<FilterNode>(scan, nested), {{.column_idx = 0}}};
  CompiledQuery nested_query = compile_plan(nested_plan, catalog);
  result                     = nested_query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_EQ(result->num_rows(), 1u);
  EXPECT_EQ(read_logical_column<int32_t>(*result, 0), (std::vector<int32_t>{1}));

  // A start at or past the end yields the empty string: the two four-character phones and the
  // one-character one.
  auto is_empty = std::make_shared<BinaryExpression>(
    BinaryOperator::EQUAL,
    std::make_shared<SubstringExpression>(phone, 5, 2),
    std::make_shared<LiteralExpression>(LiteralExpression::string("")));
  SortNode const empty_plan{std::make_shared<FilterNode>(scan, is_empty), {{.column_idx = 0}}};
  CompiledQuery empty_query = compile_plan(empty_plan, catalog);
  result                    = empty_query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(read_logical_column<int32_t>(*result, 0), (std::vector<int32_t>{4, 5, 6}));
}

TEST_F(DriverTest, GroupsByAProjectedSubstring)
{
  Catalog catalog = make_customer_catalog(stream(), mr());
  auto scan       = std::make_shared<TableScanNode>(
    "customer", std::vector<std::string>{"c_id", "c_phone", "c_acctbal"});
  auto country_code = std::make_shared<SubstringExpression>(
    std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING}), 1, 2);
  auto coded = std::make_shared<ProjectNode>(
    scan, std::vector<ProjectNode::Projection>{country_code, SizeType{2}});

  DataType const string_type{DataType::STRING};
  auto code    = std::make_shared<ColumnRefExpression>(0u, string_type);
  auto balance = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  auto in_list = std::make_shared<BinaryExpression>(
    BinaryOperator::LOGICAL_OR,
    std::make_shared<BinaryExpression>(
      BinaryOperator::EQUAL,
      code,
      std::make_shared<LiteralExpression>(LiteralExpression::string("13"))),
    std::make_shared<BinaryExpression>(
      BinaryOperator::EQUAL,
      code,
      std::make_shared<LiteralExpression>(LiteralExpression::string("23"))));
  auto grouped = std::make_shared<AggregationNode>(
    coded,
    in_list,
    std::vector<AggregationNode::Aggregate>{{balance, AggregationNode::AggregateFunction::SUM},
                                            {nullptr, AggregationNode::AggregateFunction::COUNT}},
    std::vector<std::shared_ptr<Expression const>>{code},
    AggregationNode::Tuning{});
  SortNode const plan{grouped, {{.column_idx = 0}}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_EQ(result->num_rows(), 2u);
  EXPECT_EQ(read_strings(result->column(0), 2, stream(), mr()),
            (std::vector<std::string>{"13", "23"}));
  EXPECT_EQ(read_column<int64_t>(result->column(1), 2, stream()), (std::vector<int64_t>{90, 40}));
  EXPECT_EQ(read_column<int64_t>(result->column(2), 2, stream()), (std::vector<int64_t>{3, 1}));
}

TEST_F(DriverTest, ProjectsLongSubstringsIntoAnOwningColumn)
{
  Catalog catalog;
  catalog.register_table(
    "words", {{"word_id", DataType{DataType::INT32}}, {"text", DataType{DataType::STRING}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({1, 2, 3, 4}, stream()));
    columns.push_back(
      make_string_column({"abcdefghijklmnop", "0123456789", "tiny", "seven77"}, stream(), mr()));
    catalog.append_partition("words", dbcompiler::test::make_table(std::move(columns)));
  }
  auto scan = std::make_shared<TableScanNode>("words", std::vector<std::string>{"word_id", "text"});
  auto text = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING});
  // Results that may be long: a word-aligned start, a start inside a word, and a start past
  // the end. Short sources stay inline in every case.
  auto projected = std::make_shared<ProjectNode>(
    scan,
    std::vector<ProjectNode::Projection>{SizeType{0},
                                         std::make_shared<SubstringExpression>(text, 1, 8),
                                         std::make_shared<SubstringExpression>(text, 3, 10),
                                         std::make_shared<SubstringExpression>(text, 20, 9)});
  SortNode const plan{projected, {{.column_idx = 0}}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_EQ(result->num_rows(), 4u);
  EXPECT_EQ(read_strings(result->column(1), 4, stream(), mr()),
            (std::vector<std::string>{"abcdefgh", "01234567", "tiny", "seven77"}));
  EXPECT_EQ(read_strings(result->column(2), 4, stream(), mr()),
            (std::vector<std::string>{"cdefghijkl", "23456789", "ny", "ven77"}));
  EXPECT_EQ(read_strings(result->column(3), 4, stream(), mr()),
            (std::vector<std::string>{"", "", "", ""}));
  // The computed columns own their bytes and borrow nothing from the scan.
  EXPECT_TRUE(result->column(2)->owns_data());
  EXPECT_TRUE(result->column(2)->owns_varlen());
}

TEST_F(DriverTest, RejectsComparingASubstringThatMayExceedTheInlineLimit)
{
  Catalog catalog = make_customer_catalog(stream(), mr());
  auto scan =
    std::make_shared<TableScanNode>("customer", std::vector<std::string>{"c_id", "c_phone"});
  auto phone    = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING});
  auto too_long = std::make_shared<BinaryExpression>(
    BinaryOperator::EQUAL,
    std::make_shared<SubstringExpression>(phone, 1, 8),
    std::make_shared<LiteralExpression>(LiteralExpression::string("13-123-4")));
  SortNode const plan{std::make_shared<FilterNode>(scan, too_long), {{.column_idx = 0}}};
  EXPECT_THROW((void)compile_plan(plan, catalog), NotImplementedError);
}

TEST_F(DriverTest, ExecutesBuildLeftSemiJoinThroughPhysicalPipelines)
{
  Catalog catalog;
  catalog.register_table("orders",
                         {{"o_orderkey", DataType{DataType::INT64}},
                          {"o_orderdate", DataType{DataType::DATE}},
                          {"o_orderpriority", DataType{DataType::STRING}}});
  catalog.register_table("lineitem",
                         {{"l_orderkey", DataType{DataType::INT64}},
                          {"l_commitdate", DataType{DataType::DATE}},
                          {"l_receiptdate", DataType{DataType::DATE}}});

  auto make_date_column = [&](std::vector<int32_t> const& dates) {
    std::unique_ptr<rmm::device_buffer> buffer =
      dbcompiler::test::copy_host_to_device(dates, stream());
    stream().sync();
    return std::make_unique<Column>(
      DataType{DataType::DATE}, static_cast<SizeType>(dates.size()), Buffer{std::move(buffer)});
  };
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int64_column({1, 2, 3}, stream()));
    columns.push_back(make_date_column({8582, 8583, 8673}));
    columns.push_back(make_string_column({"1-URGENT", "2-HIGH", "1-URGENT"}, stream(), mr()));
    catalog.append_partition("orders", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int64_column({4, 5, 6}, stream()));
    columns.push_back(make_date_column({8674, 8500, 8600}));
    columns.push_back(make_string_column({"3-MEDIUM", "2-HIGH", "2-HIGH"}, stream(), mr()));
    catalog.append_partition("orders", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int64_column({1, 1, 2, 3}, stream()));
    columns.push_back(make_date_column({10, 30, 50, 70}));
    columns.push_back(make_date_column({20, 20, 40, 80}));
    catalog.append_partition("lineitem", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int64_column({3, 6, 999}, stream()));
    columns.push_back(make_date_column({90, 100, 1}));
    columns.push_back(make_date_column({80, 101, 2}));
    catalog.append_partition("lineitem", dbcompiler::test::make_table(std::move(columns)));
  }

  std::shared_ptr<TableScanNode> orders_scan = std::make_shared<TableScanNode>(
    "orders", std::vector<std::string>{"o_orderkey", "o_orderdate", "o_orderpriority"});
  std::shared_ptr<ColumnRefExpression> order_date =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::DATE});
  std::shared_ptr<Expression const> order_filter = std::make_shared<BinaryExpression>(
    BinaryOperator::LOGICAL_AND,
    std::make_shared<BinaryExpression>(
      BinaryOperator::GREATER_EQUAL,
      order_date,
      std::make_shared<LiteralExpression>(LiteralExpression::date(8582))),
    std::make_shared<BinaryExpression>(
      BinaryOperator::LESS,
      order_date,
      std::make_shared<LiteralExpression>(LiteralExpression::date(8674))));
  std::shared_ptr<FilterNode> filtered_orders =
    std::make_shared<FilterNode>(orders_scan, order_filter);

  std::shared_ptr<TableScanNode> lineitem_scan = std::make_shared<TableScanNode>(
    "lineitem", std::vector<std::string>{"l_orderkey", "l_commitdate", "l_receiptdate"});
  std::shared_ptr<ColumnRefExpression> order_key =
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64});
  std::shared_ptr<ColumnRefExpression> lineitem_order_key =
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64});
  std::shared_ptr<ColumnRefExpression> commit_date =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::DATE}, ExpressionInputSide::right);
  std::shared_ptr<ColumnRefExpression> receipt_date =
    std::make_shared<ColumnRefExpression>(2, DataType{DataType::DATE}, ExpressionInputSide::right);
  std::shared_ptr<Expression const> lineitem_filter =
    std::make_shared<BinaryExpression>(BinaryOperator::LESS, commit_date, receipt_date);
  std::shared_ptr<SemiJoinNode> semi_join = std::make_shared<SemiJoinNode>(
    filtered_orders,
    lineitem_scan,
    std::vector<std::shared_ptr<Expression const>>{order_key},
    std::vector<std::shared_ptr<Expression const>>{lineitem_order_key},
    lineitem_filter);

  std::shared_ptr<ColumnRefExpression> priority =
    std::make_shared<ColumnRefExpression>(2, DataType{DataType::STRING});
  std::shared_ptr<AggregationNode> aggregation = std::make_shared<AggregationNode>(
    semi_join,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{nullptr, AggregationNode::AggregateFunction::COUNT}},
    std::vector<std::shared_ptr<Expression const>>{priority},
    AggregationNode::Tuning{});
  SortNode plan{aggregation, {{.column_idx = 0}}};

  CompiledQuery query = compile_plan(plan, catalog);
  for (int run_idx = 0; run_idx < 2; ++run_idx) {
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    stream().sync();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_rows(), 2);
    result->column(0)->materialize(stream(),
                                   mr(),
                                   dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                     dbcompiler::RowLayout::dense});
    result->column(1)->materialize(stream(),
                                   mr(),
                                   dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                     dbcompiler::RowLayout::dense});
    EXPECT_EQ(read_strings(result->column(0), 2, stream(), mr()),
              (std::vector<std::string>{"1-URGENT", "2-HIGH"}));
    EXPECT_EQ(read_column<int64_t>(result->column(1), 2, stream()), (std::vector<int64_t>{2, 1}));
  }

  // Sorting a semi-join result directly exercises the escaping-result rule. The sort's
  // single-chunk fast path may preserve its input storage, so lowering must configure finalize to
  // resolve every build-owned column before returning it. The table must remain valid after all
  // join pipeline residues have been destroyed.
  SortNode direct_result_plan{semi_join, {{.column_idx = 0}}};
  CompiledQuery direct_result_query    = compile_plan(direct_result_plan, catalog);
  std::unique_ptr<Table> direct_result = direct_result_query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_NE(direct_result, nullptr);
  ASSERT_EQ(direct_result->num_rows(), 3);
  for (SizeType column_idx = 0; column_idx < direct_result->num_columns(); ++column_idx) {
    direct_result->column(column_idx)
      ->materialize(stream(),
                    mr(),
                    dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                      dbcompiler::RowLayout::dense});
  }
  EXPECT_EQ(read_column<int64_t>(direct_result->column(0), 3, stream()),
            (std::vector<int64_t>{1, 3, 6}));
  EXPECT_EQ(read_column<int32_t>(direct_result->column(1), 3, stream()),
            (std::vector<int32_t>{8582, 8673, 8600}));
  EXPECT_EQ(read_strings(direct_result->column(2), 3, stream(), mr()),
            (std::vector<std::string>{"1-URGENT", "1-URGENT", "2-HIGH"}));
}

// SELECT SUM(amount), COUNT(*) FROM sales WHERE store < 3 (no GROUP BY): the keyless shape
// lowers to the single-state reduce operator instead of the two groupby phases, and produces a
// one-row result.
TEST_F(DriverTest, CompilesAndExecutesKeylessAggregate)
{
  std::vector<std::vector<int32_t>> store_partitions(2);
  std::vector<std::vector<int32_t>> amount_partitions(2);
  for (int32_t partition_idx = 0; partition_idx < 2; ++partition_idx) {
    for (int32_t row_idx = 0; row_idx < 1000; ++row_idx) {
      store_partitions[partition_idx].push_back(row_idx % 5);
      amount_partitions[partition_idx].push_back(row_idx + 1000 * partition_idx);
    }
  }
  Catalog catalog = make_sales_catalog(store_partitions, amount_partitions);

  constexpr int32_t store_limit = 3;
  auto scan = std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  auto store     = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount    = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  auto predicate = std::make_shared<BinaryExpression>(
    BinaryOperator::LESS, store, std::make_shared<LiteralExpression>(store_limit));
  AggregationNode::Tuning tuning;
  tuning.mapping_preload_columns   = {0};
  tuning.aggregate_preload_columns = {1};
  tuning.preload_tile_rows         = 256;
  AggregationNode const plan{scan,
                             predicate,
                             {{amount, AggregationNode::AggregateFunction::SUM},
                              {nullptr, AggregationNode::AggregateFunction::COUNT}},
                             {},
                             std::move(tuning)};

  CompiledQuery query = compile_plan(plan, catalog);

  int64_t expected_sum   = 0;
  int64_t expected_count = 0;
  for (std::size_t partition_idx = 0; partition_idx < store_partitions.size(); ++partition_idx) {
    for (std::size_t row_idx = 0; row_idx < store_partitions[partition_idx].size(); ++row_idx) {
      if (store_partitions[partition_idx][row_idx] >= store_limit) { continue; }
      expected_sum += amount_partitions[partition_idx][row_idx];
      expected_count += 1;
    }
  }

  // As in the grouped test above, run twice; each run builds a fresh reduce state and merges the
  // partial states from both partition chunks.
  for (int run_idx = 0; run_idx < 2; ++run_idx) {
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    stream().sync();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_rows(), 1u);
    ASSERT_EQ(result->num_columns(), 2u);
    EXPECT_EQ(read_column<int64_t>(result->column(0), 1, stream())[0], expected_sum)
      << "run " << run_idx;
    EXPECT_EQ(read_column<int64_t>(result->column(1), 1, stream())[0], expected_count)
      << "run " << run_idx;
  }
}

TEST_F(DriverTest, ExplicitRunPartialPreservesDuplicatesAndHashFinalMergesThem)
{
  using Algorithm = AggregationNode::Algorithm;
  using Function  = AggregationNode::AggregateFunction;
  Catalog catalog;
  DataType const type{DataType::INT64};
  catalog.register_table(
    "runs",
    {{"key", type, ColumnEncoding{.value_spec = rle_spec(plain_spec(), plain_spec())}},
     {"amount", type}});
  std::vector<int64_t> keys;
  for (int64_t key : {1, 2, 1}) {
    keys.insert(keys.end(), 64, key);
  }
  for (int partition_idx = 0; partition_idx < 2; ++partition_idx) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_rle_int64_column(keys, stream(), mr()));
    columns.push_back(make_int64_column(std::vector<int64_t>(keys.size(), 3), stream()));
    catalog.append_partition("runs", dbcompiler::test::make_table(std::move(columns)));
  }
  auto scan   = std::make_shared<TableScanNode>("runs", std::vector<std::string>{"key", "amount"});
  auto key    = std::make_shared<ColumnRefExpression>(0, type);
  auto amount = std::make_shared<ColumnRefExpression>(1, type);
  // A key-only hash aggregation must combine nonadjacent runs of the same key.
  AggregationNode::Tuning distinct_tuning;
  distinct_tuning.strategy = AggregationNode::GroupbyStrategy::global_only;
  AggregationNode const distinct{scan, nullptr, {}, {key}, distinct_tuning};
  CompiledQuery distinct_query = compile_plan(distinct, catalog);
  auto distinct_result         = distinct_query.execute(catalog, stream(), mr());
  ASSERT_EQ(distinct_result->num_columns(), 1u);
  std::vector<int64_t> distinct_keys = read_logical_column<int64_t>(*distinct_result, 0);
  std::sort(distinct_keys.begin(), distinct_keys.end());
  EXPECT_EQ(distinct_keys, (std::vector<int64_t>{1, 2}));
  distinct_tuning.algorithm = Algorithm::rle_run;
  AggregationNode const per_run{scan, nullptr, {}, {key}, distinct_tuning};
  EXPECT_THROW((void)compile_plan(per_run, catalog), NotImplementedError);

  for (AggregationNode::GroupbyStrategy strategy :
       {AggregationNode::GroupbyStrategy::local_preagg_then_global,
        AggregationNode::GroupbyStrategy::local_then_global,
        AggregationNode::GroupbyStrategy::global_only}) {
    AggregationNode::Tuning tuning;
    tuning.strategy  = strategy;
    tuning.algorithm = Algorithm::rle_run;
    auto partial     = std::make_shared<AggregationNode>(
      scan,
      nullptr,
      std::vector<AggregationNode::Aggregate>{{amount, Function::SUM}, {nullptr, Function::COUNT}},
      std::vector<std::shared_ptr<Expression const>>{key},
      tuning);
    // A different RLE column does not make a plain grouping key eligible.
    AggregationNode wrong_key{scan, nullptr, {{nullptr, Function::COUNT}}, {amount}, tuning};
    EXPECT_THROW((void)compile_plan(wrong_key, catalog), NotImplementedError);
    CompiledQuery partial_query = compile_plan(SortNode{partial, {{.column_idx = 0}}}, catalog);
    auto partial_result         = partial_query.execute(catalog, stream(), mr());
    ASSERT_EQ(partial_result->num_rows(), 6);
    EXPECT_EQ(read_logical_column<int64_t>(*partial_result, 0),
              (std::vector<int64_t>{1, 1, 1, 1, 2, 2}));
    EXPECT_EQ(read_logical_column<int64_t>(*partial_result, 1), std::vector<int64_t>(6, 192));
    EXPECT_EQ(read_logical_column<int64_t>(*partial_result, 2), std::vector<int64_t>(6, 64));
    for (bool exchange : {false, true}) {
      std::shared_ptr<PlanNode const> input = partial;
      if (exchange) {
        input = std::make_shared<ShuffleNode>(
          partial, HashPartitioner{std::vector<std::shared_ptr<Expression const>>{key}});
      }
      tuning.algorithm = Algorithm::hash;
      tuning.strategy  = AggregationNode::GroupbyStrategy::global_only;
      auto final       = std::make_shared<AggregationNode>(
        input,
        nullptr,
        std::vector<AggregationNode::Aggregate>{
          {amount, Function::SUM}, {std::make_shared<ColumnRefExpression>(2, type), Function::SUM}},
        std::vector<std::shared_ptr<Expression const>>{key},
        tuning);
      CompiledQuery query =
        compile_plan(SortNode{std::make_shared<GatherNode>(final), {{.column_idx = 0}}}, catalog);
      auto result = query.execute(catalog, stream(), mr());
      ASSERT_EQ(result->num_rows(), 2);
      EXPECT_EQ(read_logical_column<int64_t>(*result, 1), (std::vector<int64_t>{768, 384}));
      EXPECT_EQ(read_logical_column<int64_t>(*result, 2), (std::vector<int64_t>{256, 128}));
    }
    // HASH must execute directly even when the input key is RLE encoded.
    AggregationNode hash_plan{scan, nullptr, {{amount, Function::SUM}}, {key}, tuning};
    CompiledQuery hash_query = compile_plan(hash_plan, catalog);
    for (LinkUnitTimings const& unit : hash_query.link_unit_timings()) {
      for (std::string const& name : unit.kernel_names) {
        EXPECT_NE(name, "rle_run_aggregate_kernel");
      }
    }
    auto hash_result = hash_query.execute(catalog, stream(), mr());
    EXPECT_EQ(hash_result->num_rows(), 2);
  }
}

TEST_F(DriverTest, ExplicitAggregateExecutionRejectsUnsupportedContracts)
{
  using Algorithm = AggregationNode::Algorithm;
  using Function  = AggregationNode::AggregateFunction;
  Catalog catalog = make_sales_catalog({{1, 1}}, {{2, 3}});
  auto scan = std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  auto key  = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto amount = std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT32});
  AggregationNode::Tuning tuning;
  tuning.strategy = AggregationNode::GroupbyStrategy::global_only;
  auto make_plan  = [&](Function function = Function::SUM) {
    return AggregationNode{scan, nullptr, {{amount, function}}, {key}, tuning};
  };
  tuning.algorithm = Algorithm::rle_run;
  EXPECT_THROW((void)make_plan(Function::AVG), NotImplementedError);
  EXPECT_THROW((void)compile_plan(make_plan(), catalog), NotImplementedError);  // Plain key.
  tuning.strategy = AggregationNode::GroupbyStrategy::local_then_global;
  EXPECT_NO_THROW((void)make_plan());
  EXPECT_THROW((void)compile_plan(make_plan(), catalog), NotImplementedError);
}

TEST_F(DriverTest, StandaloneEncodedRunReductionMergesBeforeHaving)
{
  using Function = AggregationNode::AggregateFunction;
  Catalog catalog;
  DataType const key_type{DataType::INT64};
  catalog.register_table(
    "measurements",
    {{"key", key_type, ColumnEncoding{.value_spec = rle_spec(plain_spec(), delta_bitpack_spec())}},
     {"value", key_type}});
  std::vector<int64_t> keys;
  std::vector<int64_t> values;
  for (int64_t key : {-1, 2, -1, 3}) {
    keys.insert(keys.end(), 64, key);
    values.insert(values.end(), 64, key == -1 ? -2 : 5);
  }
  for (int partition_idx = 0; partition_idx < 2; ++partition_idx) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_rle_int64_column(keys, stream(), mr(), true));
    columns.push_back(make_int64_column(values, stream()));
    catalog.append_partition("measurements", dbcompiler::test::make_table(std::move(columns)));
  }
  for (bool use_run_reduction : {false, true}) {
    auto scan =
      std::make_shared<TableScanNode>("measurements", std::vector<std::string>{"key", "value"});
    auto key   = std::make_shared<ColumnRefExpression>(0, key_type);
    auto value = std::make_shared<ColumnRefExpression>(1, key_type);
    AggregationNode::Tuning tuning;
    tuning.strategy                      = AggregationNode::GroupbyStrategy::global_only;
    tuning.cardinality_upper_bound_table = "measurements";
    auto grouped                         = std::make_shared<AggregationNode>(
      scan,
      nullptr,
      std::vector<AggregationNode::Aggregate>{{value, Function::SUM}, {nullptr, Function::COUNT}},
      std::vector<std::shared_ptr<Expression const>>{key},
      tuning);
    if (use_run_reduction) {
      tuning.algorithm = AggregationNode::Algorithm::rle_run;
      auto partial     = std::make_shared<AggregationNode>(
        scan,
        nullptr,
        std::vector<AggregationNode::Aggregate>{{value, Function::SUM}, {nullptr, Function::COUNT}},
        std::vector<std::shared_ptr<Expression const>>{key},
        tuning);
      tuning.algorithm = AggregationNode::Algorithm::hash;
      grouped          = std::make_shared<AggregationNode>(
        partial,
        nullptr,
        std::vector<AggregationNode::Aggregate>{
          {value, Function::SUM},
          {std::make_shared<ColumnRefExpression>(2, key_type), Function::SUM}},
        std::vector<std::shared_ptr<Expression const>>{key},
        tuning);
    }
    auto filtered = std::make_shared<FilterNode>(
      grouped,
      std::make_shared<BinaryExpression>(
        BinaryOperator::GREATER,
        value,
        std::make_shared<LiteralExpression>(LiteralExpression::int64(500))));
    CompiledQuery query      = compile_plan(SortNode{filtered, {{.column_idx = 0}}}, catalog);
    bool has_filter          = false;
    bool has_run_source      = false;
    int hash_aggregate_count = 0;
    for (LinkUnitTimings const& unit : query.link_unit_timings()) {
      for (std::string const& name : unit.kernel_names) {
        has_filter |= name == "filter_kernel";
        has_run_source |= name == "rle_run_aggregate_kernel";
        if (name == "global_groupby_accumulate_kernel") { ++hash_aggregate_count; }
      }
    }
    EXPECT_TRUE(has_filter);
    EXPECT_EQ(has_run_source, use_run_reduction);
    EXPECT_EQ(hash_aggregate_count, 1);
    for (int repeat = 0; repeat < 2; ++repeat) {
      std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
      ASSERT_EQ(result->num_rows(), 2);
      EXPECT_EQ(read_logical_column<int64_t>(*result, 0), (std::vector<int64_t>{2, 3}));
      // Each individual run contributes only 320, below HAVING's threshold.
      EXPECT_EQ(read_logical_column<int64_t>(*result, 1), (std::vector<int64_t>{640, 640}));
      EXPECT_EQ(read_logical_column<int64_t>(*result, 2), (std::vector<int64_t>{128, 128}));
    }
  }
}

TEST_F(DriverTest, EncodedRunAggregationKeepsDecimal128Extrema)
{
  using Function = AggregationNode::AggregateFunction;
  // Raising the scale by 18 places moves every amount beyond 64 bits, and the mixed signs put the
  // minimum and the maximum in different high words.
  constexpr int32_t wide_scale    = 18;
  constexpr __int128 scale_factor = 1'000'000'000'000'000'000;
  DataType const key_type{DataType::INT64};
  DataType const narrow_type{DataType::DECIMAL64, /*scale=*/0};
  DataType const wide_type{DataType::DECIMAL128, wide_scale};
  Catalog catalog;
  catalog.register_table(
    "runs",
    {{"key", key_type, ColumnEncoding{.value_spec = rle_spec(plain_spec(), plain_spec())}},
     {"amount", narrow_type}});
  std::vector<int64_t> keys;
  for (int64_t key : {1, 2, 1}) {
    keys.insert(keys.end(), 64, key);
  }
  int64_t const num_rows = static_cast<int64_t>(keys.size());
  std::map<int64_t, std::pair<int64_t, int64_t>> narrow_extrema;  // Key to (minimum, maximum).
  for (int64_t partition_idx = 0; partition_idx < 2; ++partition_idx) {
    std::vector<int64_t> amounts;
    for (int64_t row_idx = 0; row_idx < num_rows; ++row_idx) {
      int64_t const magnitude = 1000 + 37 * row_idx + 500 * partition_idx;
      int64_t const amount    = row_idx % 2 == 0 ? magnitude : -magnitude;
      amounts.push_back(amount);
      auto [extrema, inserted] = narrow_extrema.try_emplace(keys[row_idx], amount, amount);
      extrema->second.first    = std::min(extrema->second.first, amount);
      extrema->second.second   = std::max(extrema->second.second, amount);
    }
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_rle_int64_column(keys, stream(), mr()));
    columns.push_back(make_decimal64_column(amounts, 0, stream()));
    catalog.append_partition("runs", dbcompiler::test::make_table(std::move(columns)));
  }
  std::vector<__int128> expected_minima;
  std::vector<__int128> expected_maxima;
  for (auto const& [key, extrema] : narrow_extrema) {
    expected_minima.push_back(extrema.first * scale_factor);
    expected_maxima.push_back(extrema.second * scale_factor);
  }

  auto scan   = std::make_shared<TableScanNode>("runs", std::vector<std::string>{"key", "amount"});
  auto key    = std::make_shared<ColumnRefExpression>(0, key_type);
  auto amount = std::make_shared<CastExpression>(
    std::make_shared<ColumnRefExpression>(1, narrow_type), wide_type);
  std::vector<AggregationNode::Aggregate> const extrema_of_amount{{amount, Function::MIN},
                                                                  {amount, Function::MAX}};
  std::vector<std::shared_ptr<Expression const>> const group_keys{key};
  for (bool use_run_partial : {false, true}) {
    AggregationNode::Tuning tuning;
    tuning.strategy = AggregationNode::GroupbyStrategy::global_only;
    // A hash aggregation over an RLE key folds each run on its own, then merges the run into the
    // group that other runs update at the same time.
    auto grouped =
      std::make_shared<AggregationNode>(scan, nullptr, extrema_of_amount, group_keys, tuning);
    if (use_run_partial) {
      // The run algorithm returns one row per run, so the hash aggregation above it reads the
      // minimum and maximum back as DECIMAL128 columns.
      tuning.algorithm = AggregationNode::Algorithm::rle_run;
      auto partial =
        std::make_shared<AggregationNode>(scan, nullptr, extrema_of_amount, group_keys, tuning);
      tuning.algorithm = AggregationNode::Algorithm::hash;
      grouped          = std::make_shared<AggregationNode>(
        partial,
        nullptr,
        std::vector<AggregationNode::Aggregate>{
          {std::make_shared<ColumnRefExpression>(1, wide_type), Function::MIN},
          {std::make_shared<ColumnRefExpression>(2, wide_type), Function::MAX}},
        group_keys,
        tuning);
    }
    CompiledQuery query = compile_plan(SortNode{grouped, {{.column_idx = 0}}}, catalog);
    bool has_run_source = false;
    for (LinkUnitTimings const& unit : query.link_unit_timings()) {
      for (std::string const& name : unit.kernel_names) {
        has_run_source |= name == "rle_run_aggregate_kernel";
      }
    }
    EXPECT_EQ(has_run_source, use_run_partial);
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    ASSERT_EQ(result->num_rows(), 2);
    EXPECT_EQ(read_logical_column<int64_t>(*result, 0), (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(read_logical_column<__int128>(*result, 1), expected_minima);
    EXPECT_EQ(read_logical_column<__int128>(*result, 2), expected_maxima);
  }
}

// A 128-bit minimum or maximum needs a 16-byte aligned address in every place a strategy keeps
// aggregate states. That is next to the key in the hash table when the keys fit in 64 bits, a
// separate array when they do not, and shared memory during preaggregation. COUNT(*) is asked for
// first and adds 8 bytes to the two 16-byte values, so the size of the state is also rounded up
// to a multiple of 16. A state that ended up misaligned would fail its kernel with a
// misaligned-address error.
TEST_F(DriverTest, GroupbyStrategiesKeepDecimal128ExtremaAligned)
{
  using Function = AggregationNode::AggregateFunction;
  using Strategy = AggregationNode::GroupbyStrategy;
  // Raising the scale by 18 places moves every amount beyond 64 bits.
  constexpr int32_t wide_scale    = 18;
  constexpr __int128 scale_factor = 1'000'000'000'000'000'000;
  DataType const key_type{DataType::INT64};
  DataType const narrow_type{DataType::DECIMAL64, /*scale=*/0};
  DataType const wide_type{DataType::DECIMAL128, wide_scale};
  Catalog catalog;
  catalog.register_table("orders",
                         {{"region", key_type}, {"store", key_type}, {"amount", narrow_type}});

  struct Expectation {
    int64_t count{0};
    int64_t minimum{std::numeric_limits<int64_t>::max()};
    int64_t maximum{std::numeric_limits<int64_t>::min()};
  };
  // Indexed by whether the region is a key as well. The key is (region, store), with region 0
  // standing in when only the store is a key.
  std::array<std::map<std::pair<int64_t, int64_t>, Expectation>, 2> expected;
  constexpr int64_t rows_per_partition = 3000;
  // Both partitions hold every group, so every strategy merges groups seen in more than one chunk.
  for (int64_t partition_idx = 0; partition_idx < 2; ++partition_idx) {
    std::vector<int64_t> regions;
    std::vector<int64_t> stores;
    std::vector<int64_t> amounts;
    for (int64_t row_idx = 0; row_idx < rows_per_partition; ++row_idx) {
      int64_t const region    = (row_idx / 7) % 3;
      int64_t const store     = row_idx % 41;
      int64_t const magnitude = 1000 + 37 * row_idx + 500 * partition_idx;
      int64_t const amount    = row_idx % 2 == 0 ? magnitude : -magnitude;
      regions.push_back(region);
      stores.push_back(store);
      amounts.push_back(amount);
      for (bool const group_by_region : {false, true}) {
        Expectation& group = expected[group_by_region][{group_by_region ? region : 0, store}];
        group.count += 1;
        group.minimum = std::min(group.minimum, amount);
        group.maximum = std::max(group.maximum, amount);
      }
    }
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int64_column(regions, stream()));
    columns.push_back(make_int64_column(stores, stream()));
    columns.push_back(make_decimal64_column(amounts, 0, stream()));
    catalog.append_partition("orders", dbcompiler::test::make_table(std::move(columns)));
  }

  auto scan = std::make_shared<TableScanNode>(
    "orders", std::vector<std::string>{"region", "store", "amount"});
  auto region = std::make_shared<ColumnRefExpression>(0u, key_type);
  auto store  = std::make_shared<ColumnRefExpression>(1u, key_type);
  auto amount = std::make_shared<CastExpression>(
    std::make_shared<ColumnRefExpression>(2u, narrow_type), wide_type);
  std::vector<AggregationNode::Aggregate> const aggregates{
    {nullptr, Function::COUNT}, {amount, Function::MIN}, {amount, Function::MAX}};

  // One 64-bit key shares its hash-table slot with the state. Two of them do not fit in the slot,
  // so their states live in a separate array.
  for (bool const group_by_region : {false, true}) {
    std::vector<std::shared_ptr<Expression const>> group_keys;
    if (group_by_region) { group_keys.push_back(region); }
    group_keys.push_back(store);
    SizeType const num_keys = static_cast<SizeType>(group_keys.size());
    for (Strategy const strategy :
         {Strategy::local_preagg_then_global, Strategy::local_then_global, Strategy::global_only}) {
      SCOPED_TRACE("group by region: " + std::to_string(group_by_region) + ", strategy " +
                   std::to_string(static_cast<int>(strategy)));
      AggregationNode::Tuning tuning;
      tuning.strategy = strategy;
      AggregationNode const plan{scan, /*predicate=*/nullptr, aggregates, group_keys, tuning};
      CompiledQuery query           = compile_plan(plan, catalog);
      std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
      ASSERT_NE(result, nullptr);
      ASSERT_EQ(result->num_columns(), num_keys + 3);
      ASSERT_EQ(result->num_rows(), expected[group_by_region].size());

      std::vector<int64_t> const result_regions = group_by_region
                                                    ? read_logical_column<int64_t>(*result, 0)
                                                    : std::vector<int64_t>(result->num_rows(), 0);
      std::vector<int64_t> const result_stores =
        read_logical_column<int64_t>(*result, num_keys - 1);
      std::vector<int64_t> const counts  = read_logical_column<int64_t>(*result, num_keys);
      std::vector<__int128> const minima = read_logical_column<__int128>(*result, num_keys + 1);
      std::vector<__int128> const maxima = read_logical_column<__int128>(*result, num_keys + 2);
      std::set<std::pair<int64_t, int64_t>> seen_groups;
      for (SizeType row_idx = 0; row_idx < result->num_rows(); ++row_idx) {
        std::pair<int64_t, int64_t> const group_key{result_regions[row_idx],
                                                    result_stores[row_idx]};
        ASSERT_TRUE(expected[group_by_region].contains(group_key));
        EXPECT_TRUE(seen_groups.insert(group_key).second);
        Expectation const& group = expected[group_by_region].at(group_key);
        EXPECT_EQ(counts[row_idx], group.count);
        EXPECT_TRUE(minima[row_idx] == group.minimum * scale_factor);
        EXPECT_TRUE(maxima[row_idx] == group.maximum * scale_factor);
      }
    }
  }
}

// The three group-by strategies and identity hashing are different ways of carrying out one
// logical aggregation, so they have to agree group for group. Run without a predicate because the
// driver cannot fuse one into global_only yet (covered by RejectsUnsupportedGroupbyTuning below).
TEST_F(DriverTest, GroupbyStrategiesProduceTheSameGroups)
{
  std::vector<std::vector<int32_t>> store_partitions(2);
  std::vector<std::vector<int32_t>> amount_partitions(2);
  for (int32_t partition_idx = 0; partition_idx < 2; ++partition_idx) {
    for (int32_t row_idx = 0; row_idx < 1000; ++row_idx) {
      store_partitions[partition_idx].push_back(row_idx % 37);
      amount_partitions[partition_idx].push_back(row_idx + 1000 * partition_idx);
    }
  }
  Catalog catalog = make_sales_catalog(store_partitions, amount_partitions);

  // A limit above every key makes the reference an unfiltered aggregate.
  std::map<int32_t, GroupExpectation> const expected =
    host_reference(store_partitions, amount_partitions, /*store_limit=*/1000);

  std::vector<AggregationNode::Tuning> tunings;
  for (AggregationNode::GroupbyStrategy const strategy :
       {AggregationNode::GroupbyStrategy::local_preagg_then_global,
        AggregationNode::GroupbyStrategy::local_then_global,
        AggregationNode::GroupbyStrategy::global_only}) {
    AggregationNode::Tuning tuning;
    tuning.strategy = strategy;
    tunings.push_back(tuning);
  }
  AggregationNode::Tuning identity_tuning;
  identity_tuning.strategy                      = AggregationNode::GroupbyStrategy::global_only;
  identity_tuning.hash_function                 = AggregationNode::HashFunction::identity;
  identity_tuning.cardinality_upper_bound_table = "sales";
  tunings.push_back(identity_tuning);

  for (std::size_t tuning_idx = 0; tuning_idx < tunings.size(); ++tuning_idx) {
    auto scan =
      std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
    auto store  = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto amount = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
    AggregationNode const plan{scan,
                               /*predicate=*/nullptr,
                               {{amount, AggregationNode::AggregateFunction::SUM},
                                {nullptr, AggregationNode::AggregateFunction::COUNT}},
                               {store},
                               tunings[tuning_idx]};

    CompiledQuery query = compile_plan(plan, catalog);
    // Both partitions hold every key, so every strategy has to merge groups seen in more than one
    // chunk.
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    stream().sync();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_columns(), 3u);

    std::map<int32_t, GroupExpectation> const groups = read_result(*result);
    ASSERT_EQ(groups.size(), expected.size()) << "tuning " << tuning_idx;
    for (auto const& [key, expectation] : expected) {
      ASSERT_TRUE(groups.contains(key)) << "tuning " << tuning_idx << " key " << key;
      EXPECT_EQ(groups.at(key).sum, expectation.sum) << "tuning " << tuning_idx << " key " << key;
      EXPECT_EQ(groups.at(key).count, expectation.count)
        << "tuning " << tuning_idx << " key " << key;
    }
  }
}

TEST_F(DriverTest, KeyOnlyGroupbyDeduplicatesAcrossPartitions)
{
  // (-1, -1) packs to the all-ones sentinel. Reorder the keys and repeat pairs within and
  // across partitions.
  Catalog catalog = make_sales_catalog({{-1, 3, 3, 4}, {3, -1, 3}}, {{-1, 5, 5, 5}, {6, -1, 5}});
  auto scan = std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  auto store     = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount    = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  using Strategy = AggregationNode::GroupbyStrategy;
  for (Strategy strategy :
       {Strategy::local_preagg_then_global, Strategy::local_then_global, Strategy::global_only}) {
    SCOPED_TRACE(static_cast<int>(strategy));
    AggregationNode::Tuning tuning;
    tuning.strategy                = strategy;
    tuning.mapping_preload_columns = {0, 1};
    if (strategy == Strategy::global_only) { tuning.cardinality_upper_bound_table = "sales"; }
    AggregationNode const plan{scan, nullptr, {}, {amount, store}, tuning};
    CompiledQuery query           = compile_plan(plan, catalog);
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    ASSERT_EQ(result->num_columns(), 2u);
    ASSERT_EQ(result->num_rows(), 4u);
    std::vector<int32_t> const amounts = read_logical_column<int32_t>(*result, 0);
    std::vector<int32_t> const stores  = read_logical_column<int32_t>(*result, 1);
    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (SizeType row_idx = 0; row_idx < result->num_rows(); ++row_idx) {
      pairs.emplace_back(amounts[row_idx], stores[row_idx]);
    }
    std::sort(pairs.begin(), pairs.end());
    EXPECT_EQ(pairs, (std::vector<std::pair<int32_t, int32_t>>{{-1, -1}, {5, 3}, {5, 4}, {6, 3}}));
  }
}

TEST_F(DriverTest, KeyOnlyGroupbyPreservesTheSchemaOnEmptyInput)
{
  Catalog catalog = make_sales_catalog({}, {});
  auto scan       = std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store"});
  auto store      = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  AggregationNode const plan{scan, nullptr, {}, {store}, {}};
  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
  ASSERT_EQ(result->num_columns(), 1u);
  EXPECT_EQ(result->column(0)->type(), store->type());
  EXPECT_EQ(result->num_rows(), 0u);
}

TEST_F(DriverTest, KeyOnlyGroupbyExtractsStringKeys)
{
  Catalog catalog;
  DataType const type{DataType::STRING};
  catalog.register_table("parts", {{"brand", type}});
  for (char const* brand : {"A", "another long brand"}) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_string_column({"shared brand", brand, brand}, stream(), mr()));
    catalog.append_partition("parts", dbcompiler::test::make_table(std::move(columns)));
  }
  auto scan      = std::make_shared<TableScanNode>("parts", std::vector<std::string>{"brand"});
  auto key       = std::make_shared<ColumnRefExpression>(0u, type);
  using Strategy = AggregationNode::GroupbyStrategy;
  for (Strategy strategy :
       {Strategy::local_preagg_then_global, Strategy::local_then_global, Strategy::global_only}) {
    SCOPED_TRACE(static_cast<int>(strategy));
    AggregationNode::Tuning tuning;
    tuning.strategy = strategy;
    AggregationNode const plan{scan, nullptr, {}, {key}, tuning};
    CompiledQuery query           = compile_plan(plan, catalog);
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    ASSERT_EQ(result->num_columns(), 1u);
    ASSERT_EQ(result->num_rows(), 3u);
    std::vector<std::string> brands = read_strings(result->column(0), 3, stream(), mr());
    std::sort(brands.begin(), brands.end());
    EXPECT_EQ(brands, (std::vector<std::string>{"A", "another long brand", "shared brand"}));
  }
}

TEST_F(DriverTest, DecimalMinGroupbyStrategiesProduceTheSameGroups)
{
  DataType const decimal_type{DataType::DECIMAL64, /*scale=*/2};
  std::vector<std::vector<int32_t>> const part_keys{{1, 2, 3, 1}, {2, 1, 2, 3}};
  std::vector<std::vector<int64_t>> const supply_costs{
    {500, -20, std::numeric_limits<int64_t>::max(), 120},
    {-100, 330, 40, std::numeric_limits<int64_t>::max()}};
  std::map<int32_t, int64_t> const expected{
    {1, 120}, {2, -100}, {3, std::numeric_limits<int64_t>::max()}};

  Catalog catalog;
  catalog.register_table("costs",
                         {{"partkey", DataType{DataType::INT32}}, {"supplycost", decimal_type}});
  for (std::size_t partition_idx = 0; partition_idx < part_keys.size(); ++partition_idx) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column(part_keys[partition_idx], stream()));
    columns.push_back(make_decimal64_column(supply_costs[partition_idx], 2, stream()));
    catalog.append_partition("costs", dbcompiler::test::make_table(std::move(columns)));
  }

  for (AggregationNode::GroupbyStrategy const strategy :
       {AggregationNode::GroupbyStrategy::local_preagg_then_global,
        AggregationNode::GroupbyStrategy::local_then_global,
        AggregationNode::GroupbyStrategy::global_only}) {
    auto scan =
      std::make_shared<TableScanNode>("costs", std::vector<std::string>{"partkey", "supplycost"});
    auto part_key    = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto supply_cost = std::make_shared<ColumnRefExpression>(1u, decimal_type);
    AggregationNode::Tuning tuning;
    tuning.strategy = strategy;
    AggregationNode const plan{scan,
                               /*predicate=*/nullptr,
                               {{supply_cost, AggregationNode::AggregateFunction::MIN}},
                               {part_key},
                               tuning};

    CompiledQuery query           = compile_plan(plan, catalog);
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    stream().sync();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_columns(), 2u);
    EXPECT_EQ(result->column(1)->type(), decimal_type);

    std::vector<int32_t> const result_keys =
      read_column<int32_t>(result->column(0), result->num_rows(), stream());
    std::vector<int64_t> const result_mins =
      read_column<int64_t>(result->column(1), result->num_rows(), stream());
    std::map<int32_t, int64_t> actual;
    for (SizeType row_idx = 0; row_idx < result->num_rows(); ++row_idx) {
      bool const inserted = actual.emplace(result_keys[row_idx], result_mins[row_idx]).second;
      EXPECT_TRUE(inserted) << "duplicate group for key " << result_keys[row_idx];
    }
    EXPECT_EQ(actual, expected) << "strategy " << static_cast<int>(strategy);
  }
}

TEST_F(DriverTest, DecimalMaxGroupbyStrategiesProduceTheSameGroups)
{
  DataType const decimal_type{DataType::DECIMAL64, /*scale=*/4};
  std::vector<std::vector<int32_t>> const supplier_keys{{1, 2, 3, 1}, {2, 1, 2, 3}};
  std::vector<std::vector<int64_t>> const revenues{
    {-500, -20, std::numeric_limits<int64_t>::min(), -120},
    {-100, -330, -40, std::numeric_limits<int64_t>::min()}};
  std::map<int32_t, int64_t> const expected{
    {1, -120}, {2, -20}, {3, std::numeric_limits<int64_t>::min()}};

  Catalog catalog;
  catalog.register_table("revenues",
                         {{"supplier_key", DataType{DataType::INT32}}, {"revenue", decimal_type}});
  for (std::size_t partition_idx = 0; partition_idx < supplier_keys.size(); ++partition_idx) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column(supplier_keys[partition_idx], stream()));
    columns.push_back(make_decimal64_column(revenues[partition_idx], 4, stream()));
    catalog.append_partition("revenues", dbcompiler::test::make_table(std::move(columns)));
  }

  for (AggregationNode::GroupbyStrategy const strategy :
       {AggregationNode::GroupbyStrategy::local_preagg_then_global,
        AggregationNode::GroupbyStrategy::local_then_global,
        AggregationNode::GroupbyStrategy::global_only}) {
    auto scan = std::make_shared<TableScanNode>(
      "revenues", std::vector<std::string>{"supplier_key", "revenue"});
    auto supplier_key = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto revenue      = std::make_shared<ColumnRefExpression>(1u, decimal_type);
    AggregationNode::Tuning tuning;
    tuning.strategy = strategy;
    AggregationNode const plan{scan,
                               /*predicate=*/nullptr,
                               {{revenue, AggregationNode::AggregateFunction::MAX}},
                               {supplier_key},
                               tuning};

    CompiledQuery query           = compile_plan(plan, catalog);
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
    stream().sync();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_columns(), 2u);
    EXPECT_EQ(result->column(1)->type(), decimal_type);

    std::vector<int32_t> const result_keys =
      read_column<int32_t>(result->column(0), result->num_rows(), stream());
    std::vector<int64_t> const result_maxima =
      read_column<int64_t>(result->column(1), result->num_rows(), stream());
    std::map<int32_t, int64_t> actual;
    for (SizeType row_idx = 0; row_idx < result->num_rows(); ++row_idx) {
      bool const inserted = actual.emplace(result_keys[row_idx], result_maxima[row_idx]).second;
      EXPECT_TRUE(inserted) << "duplicate group for key " << result_keys[row_idx];
    }
    EXPECT_EQ(actual, expected) << "strategy " << static_cast<int>(strategy);
  }
}

TEST_F(DriverTest, RejectsUnsupportedGroupbyTuning)
{
  Catalog catalog = make_sales_catalog({{0}}, {{1}});
  auto scan = std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  auto store     = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount    = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  auto predicate = std::make_shared<BinaryExpression>(
    BinaryOperator::LESS, store, std::make_shared<LiteralExpression>(int32_t{3}));
  std::vector<AggregationNode::Aggregate> const aggregates{
    {amount, AggregationNode::AggregateFunction::SUM}};
  std::vector<std::shared_ptr<Expression const>> const keys{store};

  // The precompiled global accumulate kernel has no filter hook, so a fused predicate is refused
  // rather than silently dropped.
  AggregationNode::Tuning global_only;
  global_only.strategy = AggregationNode::GroupbyStrategy::global_only;
  AggregationNode const filtered_global_only{scan, predicate, aggregates, keys, global_only};
  EXPECT_THROW((void)compile_plan(filtered_global_only, catalog), NotImplementedError);

  // A chunk the dict fast path cannot handle falls back to the generic preaggregation kernels, so
  // asking for it without the preagg strategy is a contradiction.
  AggregationNode::Tuning dict_without_preagg;
  dict_without_preagg.strategy        = AggregationNode::GroupbyStrategy::local_then_global;
  dict_without_preagg.use_dict_preagg = true;
  AggregationNode const bad_dict{scan, nullptr, aggregates, keys, dict_without_preagg};
  EXPECT_THROW((void)compile_plan(bad_dict, catalog), LogicError);

  // With the right strategy it is still refused, because these keys are plain columns and the dict
  // path would read their values as dictionary codes.
  AggregationNode::Tuning dict_with_preagg;
  dict_with_preagg.use_dict_preagg = true;
  AggregationNode const unsupported_dict{scan, nullptr, aggregates, keys, dict_with_preagg};
  EXPECT_THROW((void)compile_plan(unsupported_dict, catalog), NotImplementedError);

  AggregationNode::Tuning compound_identity;
  compound_identity.hash_function = AggregationNode::HashFunction::identity;
  AggregationNode const unsupported_identity{
    scan, nullptr, aggregates, {store, amount}, compound_identity};
  EXPECT_THROW((void)compile_plan(unsupported_identity, catalog), NotImplementedError);

  AggregationNode::Tuning missing_bound;
  missing_bound.cardinality_upper_bound_table = "missing_table";
  AggregationNode const unresolved_bound{scan, nullptr, aggregates, keys, missing_bound};
  EXPECT_THROW((void)compile_plan(unresolved_bound, catalog), LogicError);

  // A keyless aggregation lowers to a reduce, which none of these settings describe, so they are
  // ignored rather than rejected.
  AggregationNode const keyless{scan, predicate, aggregates, {}, global_only};
  EXPECT_NO_THROW((void)compile_plan(keyless, catalog));
}

TEST_F(DriverTest, RejectsUnsupportedPlanShapes)
{
  Catalog catalog = make_sales_catalog({{0}}, {{1}});

  // Root that is not an AggregationNode.
  PlanNode const bare_node;
  EXPECT_THROW((void)compile_plan(bare_node, catalog), NotImplementedError);

  auto scan = std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  auto store  = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});

  // Grouped aggregation whose input is not a TableScanNode.
  AggregationNode const non_scan_input{std::make_shared<PlanNode>(),
                                       nullptr,
                                       {{amount, AggregationNode::AggregateFunction::SUM}},
                                       {store},
                                       AggregationNode::Tuning{}};
  EXPECT_THROW((void)compile_plan(non_scan_input, catalog), NotImplementedError);

  AggregationNode const no_outputs{scan, nullptr, {}, {}, AggregationNode::Tuning{}};
  EXPECT_THROW((void)compile_plan(no_outputs, catalog), NotImplementedError);
}

TEST_F(DriverTest, RejectsInvalidColumnsAgainstCatalog)
{
  Catalog catalog = make_sales_catalog({{0}}, {{1}});
  auto store      = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount     = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  std::vector<AggregationNode::Aggregate> const aggregates{
    {amount, AggregationNode::AggregateFunction::SUM}};
  std::vector<std::shared_ptr<Expression const>> const keys{store};

  // Scan column name that is not part of the registered schema.
  auto bad_name_scan =
    std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "no_such_column"});
  AggregationNode const bad_name{
    bad_name_scan, nullptr, aggregates, keys, AggregationNode::Tuning{}};
  EXPECT_THROW((void)compile_plan(bad_name, catalog), LogicError);

  // Column reference index outside the two-column projection.
  auto scan = std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  auto out_of_range = std::make_shared<ColumnRefExpression>(2u, DataType{DataType::INT32});
  AggregationNode const bad_index{scan,
                                  nullptr,
                                  {{out_of_range, AggregationNode::AggregateFunction::SUM}},
                                  keys,
                                  AggregationNode::Tuning{}};
  EXPECT_THROW((void)compile_plan(bad_index, catalog), LogicError);

  // Column reference whose declared type disagrees with the registered column type.
  auto wrong_type = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT64});
  AggregationNode const bad_type{scan,
                                 nullptr,
                                 {{wrong_type, AggregationNode::AggregateFunction::SUM}},
                                 keys,
                                 AggregationNode::Tuning{}};
  EXPECT_THROW((void)compile_plan(bad_type, catalog), LogicError);

  // Sort keys address the immediate input schema just like column-reference expressions do.
  SortNode const bad_sort_key{
    std::make_shared<AggregationNode>(scan, nullptr, aggregates, keys, AggregationNode::Tuning{}),
    {{.column_idx = 2}}};
  EXPECT_THROW((void)compile_plan(bad_sort_key, catalog), LogicError);

  std::shared_ptr<MaterializeNode> bad_materialize_column =
    std::make_shared<MaterializeNode>(scan, std::vector<SizeType>{2});
  AggregationNode const materialized_bad_index{
    bad_materialize_column, nullptr, aggregates, keys, AggregationNode::Tuning{}};
  EXPECT_THROW((void)compile_plan(materialized_bad_index, catalog), LogicError);

  auto bad_relocate_column =
    std::make_shared<MaterializeNode>(scan, std::vector<SizeType>{}, std::vector<SizeType>{2});
  AggregationNode const relocated_bad_index{
    bad_relocate_column, nullptr, aggregates, keys, AggregationNode::Tuning{}};
  EXPECT_THROW((void)compile_plan(relocated_bad_index, catalog), LogicError);

  ProjectNode const bad_project_column{scan, {2}};
  EXPECT_THROW((void)compile_plan(bad_project_column, catalog), LogicError);
}

class DriverEncodingContractTest : public DriverTest {
 protected:
  Catalog make_encoded_catalog()
  {
    Catalog catalog;
    catalog.register_table("sales",
                           {{"store",
                             DataType{DataType::INT32},
                             {plain_spec(), /*has_pos_list=*/true, for_bitpack_spec()}},
                            {"amount", DataType{DataType::INT32}, {for_bitpack_spec()}}});
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_dict_int32_column(
      {10, 20, 30}, {0, 1, 2, 1}, /*bitpack_codes=*/true, stream(), mr()));
    columns.push_back(
      dbcompiler::test::make_for_bitpack_int32_column({5, 6, 7, 8}, stream(), mr()));
    catalog.append_partition("sales", dbcompiler::test::make_table(std::move(columns)));
    return catalog;
  }

  static std::shared_ptr<TableScanNode const> make_encoded_scan()
  { return std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"}); }
};

TEST_F(DriverEncodingContractTest, ReducesEncodedColumnsWithoutDecodingThemFirst)
{
  Catalog catalog = make_encoded_catalog();

  auto store  = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  AggregationNode const plan{
    make_encoded_scan(),
    std::make_shared<BinaryExpression>(
      BinaryOperator::LESS, store, std::make_shared<LiteralExpression>(int32_t{30})),
    {{amount, AggregationNode::AggregateFunction::SUM}},
    {},
    AggregationNode::Tuning{}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), ExecuteOptions{});
  stream().sync();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(read_column<int64_t>(result->column(0), 1, stream())[0], 19);
}

TEST_F(DriverEncodingContractTest, GroupbyMaterializesUnreadableColumns)
{
  Catalog catalog;
  catalog.register_table("metrics",
                         {{"key", DataType{DataType::INT32}},
                          {"amount", DataType{DataType::INT32}, {delta_bitpack_spec()}}});
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column({1, 1, 2, 2}, stream()));
  columns.push_back(
    dbcompiler::test::make_delta_bitpack_int32_column({5, 6, 7, 8}, stream(), mr()));
  catalog.append_partition("metrics", dbcompiler::test::make_table(std::move(columns)));

  auto scan = std::make_shared<TableScanNode>("metrics", std::vector<std::string>{"key", "amount"});
  auto key  = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  AggregationNode const plan{scan,
                             /*predicate=*/nullptr,
                             {{amount, AggregationNode::AggregateFunction::SUM}},
                             {key},
                             AggregationNode::Tuning{}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), ExecuteOptions{});
  stream().sync();
  ASSERT_NE(result, nullptr);

  std::vector<int32_t> const keys =
    read_column<int32_t>(result->column(0), result->num_rows(), stream());
  std::vector<int64_t> const sums =
    read_column<int64_t>(result->column(1), result->num_rows(), stream());
  std::map<int32_t, int64_t> groups;
  for (SizeType row_idx = 0; row_idx < result->num_rows(); ++row_idx) {
    groups[keys[row_idx]] = sums[row_idx];
  }
  EXPECT_EQ(groups, (std::map<int32_t, int64_t>{{1, 11}, {2, 15}}));

  // A filter reading another column leaves the values where they were and puts its row selection
  // over them, and they are no more readable there than they were before. Restoring the whole
  // stream is still open, so the groupby behind the filter reads the same column just as well.
  auto filtered = std::make_shared<FilterNode>(
    scan,
    std::make_shared<BinaryExpression>(
      BinaryOperator::GREATER, key, std::make_shared<LiteralExpression>(int32_t{1})));
  AggregationNode const filtered_plan{filtered,
                                      /*predicate=*/nullptr,
                                      {{amount, AggregationNode::AggregateFunction::SUM}},
                                      {key},
                                      AggregationNode::Tuning{}};

  CompiledQuery filtered_query = compile_plan(filtered_plan, catalog);
  std::unique_ptr<Table> filtered_result =
    filtered_query.execute(catalog, stream(), mr(), ExecuteOptions{});
  stream().sync();
  ASSERT_NE(filtered_result, nullptr);
  ASSERT_EQ(filtered_result->num_rows(), 1u);
  EXPECT_EQ(read_column<int32_t>(filtered_result->column(0), 1, stream())[0], 2);
  EXPECT_EQ(read_column<int64_t>(filtered_result->column(1), 1, stream())[0], 15);
}

TEST_F(DriverEncodingContractTest, ReusableMaterializationResolvesEncodedColumns)
{
  Catalog catalog = make_encoded_catalog();

  // The sink decodes the FOR-bitpacked values and gathers the dictionary through its bitpacked
  // codes. Later pipelines read the stored chunks as plain buffers, so the sums are only right if
  // the sink left plain buffers behind.
  auto store            = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount           = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  auto totals_per_store = std::make_shared<AggregationNode>(
    std::make_shared<ReusableMaterializeNode>(make_encoded_scan()),
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{amount, AggregationNode::AggregateFunction::SUM}},
    std::vector<std::shared_ptr<Expression const>>{store},
    AggregationNode::Tuning{});
  SortNode const plan{totals_per_store, {{.column_idx = 0}}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), ExecuteOptions{});
  stream().sync();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(read_logical_column<int32_t>(*result, 0), (std::vector<int32_t>{10, 20, 30}));
  EXPECT_EQ(read_logical_column<int64_t>(*result, 1), (std::vector<int64_t>{5, 14, 7}));
}

TEST_F(DriverEncodingContractTest, FiltersThroughDictionaryCodesWithoutGatheringTheValues)
{
  Catalog catalog = make_encoded_catalog();
  auto store      = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto amount     = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});

  // Both inputs already reach a row, so the filter only folds the rows it keeps into the existing
  // codes; neither column is gathered on the way.
  auto filtered = std::make_shared<FilterNode>(
    make_encoded_scan(),
    std::make_shared<BinaryExpression>(
      BinaryOperator::LESS, store, std::make_shared<LiteralExpression>(int32_t{30})));
  AggregationNode const plan{filtered,
                             /*predicate=*/nullptr,
                             {{amount, AggregationNode::AggregateFunction::SUM}},
                             {},
                             AggregationNode::Tuning{}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), ExecuteOptions{});
  stream().sync();
  ASSERT_NE(result, nullptr);
  // Logical stores are {10, 20, 30, 20}, so the rows below 30 carry amounts 5, 6 and 8.
  EXPECT_EQ(read_column<int64_t>(result->column(0), 1, stream())[0], 19);
}

TEST_F(DriverEncodingContractTest, ACarriedColumnNoConsumerReadsKeepsItsEncoding)
{
  // Nothing reads `comment`, whose nullable encoded values cannot be gathered through their
  // position list, so the plan only compiles if that column is never demanded.
  Catalog catalog;
  catalog.register_table("shipments",
                         {{"region", DataType{DataType::INT32}},
                          {"weight", DataType{DataType::INT32}},
                          {"comment",
                           DataType{DataType::INT32, /*nullable=*/true},
                           {for_bitpack_spec(), /*has_pos_list=*/true, plain_spec()}}});

  auto scan = std::make_shared<TableScanNode>(
    "shipments", std::vector<std::string>{"region", "weight", "comment"});
  auto region   = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto weight   = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
  auto filtered = std::make_shared<FilterNode>(
    scan,
    std::make_shared<BinaryExpression>(
      BinaryOperator::LESS, region, std::make_shared<LiteralExpression>(int32_t{10})));
  AggregationNode const plan{filtered,
                             /*predicate=*/nullptr,
                             {{weight, AggregationNode::AggregateFunction::SUM}},
                             {region},
                             AggregationNode::Tuning{}};

  EXPECT_NO_THROW((void)compile_plan(plan, catalog));
}

TEST_F(DriverEncodingContractTest, ReadingANullableEncodedColumnIsRefusedDuringLowering)
{
  Catalog catalog;
  DataType const nullable_int{DataType::INT32, /*nullable=*/true};
  catalog.register_table(
    "shipments",
    {{"comment", nullable_int, {for_bitpack_spec(), /*has_pos_list=*/false, plain_spec()}}});

  auto scan = std::make_shared<TableScanNode>("shipments", std::vector<std::string>{"comment"});
  MaterializeNode const materialized{scan, {0}};

  try {
    (void)compile_plan(materialized, catalog);
    FAIL() << "reading a nullable encoded column should not compile";
  } catch (NotImplementedError const& error) {
    std::string const message{error.what()};
    EXPECT_NE(message.find("materialization"), std::string::npos) << message;
    EXPECT_NE(message.find("comment"), std::string::npos) << message;
    EXPECT_NE(message.find("nullable encoded"), std::string::npos) << message;
    EXPECT_NE(message.find("for_bitpack"), std::string::npos) << message;
  }
}

TEST_F(DriverEncodingContractTest, WholeStreamDecodableCodesCanBeComposedAtCompileTime)
{
  auto expect_filter_compiles = [](std::shared_ptr<CodecSpec const> codes_spec) {
    Catalog catalog;
    catalog.register_table("sales",
                           {{"region", DataType{DataType::INT32}},
                            {"store",
                             DataType{DataType::INT32},
                             {plain_spec(), /*has_pos_list=*/true, std::move(codes_spec)}}});
    auto scan =
      std::make_shared<TableScanNode>("sales", std::vector<std::string>{"region", "store"});
    auto region   = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto filtered = std::make_shared<FilterNode>(
      scan,
      std::make_shared<BinaryExpression>(
        BinaryOperator::LESS, region, std::make_shared<LiteralExpression>(int32_t{10})));
    AggregationNode const plan{filtered,
                               /*predicate=*/nullptr,
                               {{nullptr, AggregationNode::AggregateFunction::COUNT}},
                               {},
                               AggregationNode::Tuning{}};
    EXPECT_NO_THROW((void)compile_plan(plan, catalog));
  };

  expect_filter_compiles(linear_spec());
}

TEST_F(DriverTest, RejectsStagingHintsItCannotHonor)
{
  std::vector<std::vector<int32_t>> const stores{{0, 1, 2, 3}};
  std::vector<std::vector<int32_t>> const amounts{{10, 20, 30, 40}};
  Catalog catalog = make_sales_catalog(stores, amounts);

  auto filter_with_hint = [](TmaPreloadConfig preload) {
    auto scan =
      std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
    auto store     = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto amount    = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
    auto predicate = std::make_shared<BinaryExpression>(
      BinaryOperator::LESS, store, std::make_shared<LiteralExpression>(int32_t{3}));
    auto filtered = std::make_shared<FilterNode>(scan, predicate, std::move(preload));
    return std::make_shared<AggregationNode>(
      filtered,
      /*predicate=*/nullptr,
      std::vector<AggregationNode::Aggregate>{{amount, AggregationNode::AggregateFunction::SUM}},
      std::vector<std::shared_ptr<Expression const>>{},
      AggregationNode::Tuning{});
  };

  struct UnhonorableHint {
    TmaPreloadConfig hint;
    char const* expected_message;
  };
  std::vector<UnhonorableHint> const unhonorable_hints{
    {TmaPreloadConfig{{0}, 200}, "multiple of 128"},
    {TmaPreloadConfig{{0}, 0}, "multiple of 128"},
    {TmaPreloadConfig{{7}, 256}, "out of range"},
    {TmaPreloadConfig{{0, 0}, 256}, "twice"},
    {TmaPreloadConfig{{1}, 256}, "does not read"},
  };
  for (UnhonorableHint const& unhonorable : unhonorable_hints) {
    try {
      (void)compile_plan(*filter_with_hint(unhonorable.hint), catalog);
      FAIL() << "a hint asking for " << unhonorable.expected_message << " should not compile";
    } catch (LogicError const& error) {
      std::string const message{error.what()};
      EXPECT_NE(message.find(unhonorable.expected_message), std::string::npos) << message;
      EXPECT_NE(message.find("filter"), std::string::npos) << message;
    }
  }
}

TEST_F(DriverTest, TableScanNodeValidatesLocally)
{
  EXPECT_THROW(TableScanNode("", {"store"}), LogicError);
  EXPECT_THROW(TableScanNode("sales", {}), LogicError);
  EXPECT_THROW(TableScanNode("sales", {"store", "store"}), LogicError);
}

TEST_F(DriverTest, SortNodeValidatesLocally)
{
  std::shared_ptr<TableScanNode> scan =
    std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store"});
  EXPECT_THROW(SortNode(nullptr, {{.column_idx = 0}}), LogicError);
  EXPECT_THROW(SortNode(scan, {}), LogicError);
}

TEST_F(DriverTest, MaterializeNodeValidatesLocally)
{
  std::shared_ptr<TableScanNode> scan =
    std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  EXPECT_THROW(MaterializeNode(nullptr, {0}), LogicError);
  EXPECT_THROW(MaterializeNode(scan, {}), LogicError);
  EXPECT_THROW(MaterializeNode(scan, {0, 0}), LogicError);
  EXPECT_THROW(MaterializeNode(scan, {}, {0, 0}), LogicError);
  EXPECT_THROW(MaterializeNode(scan, {0, 0}, {1}), LogicError);
  EXPECT_NO_THROW(MaterializeNode(scan, {}, {0}));
  EXPECT_NO_THROW(MaterializeNode(scan, {0}, {0}));
  EXPECT_NO_THROW(MaterializeNode(scan, {0}, {1}));
}

TEST_F(DriverTest, ReusableMaterializeNodeValidatesLocally)
{ EXPECT_THROW(ReusableMaterializeNode(nullptr), LogicError); }

TEST_F(DriverTest, ProjectNodeValidatesLocally)
{
  std::shared_ptr<TableScanNode> scan =
    std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
  EXPECT_THROW(ProjectNode(nullptr, {0}), LogicError);
  EXPECT_THROW(ProjectNode(scan, {}), LogicError);
  EXPECT_THROW(ProjectNode(scan, {0, 0}), LogicError);
  EXPECT_THROW(ProjectNode(scan,
                           std::vector<ProjectNode::Projection>{
                             SizeType{0}, std::shared_ptr<Expression const>{}, SizeType{1}}),
               LogicError);
}

}  // namespace
