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

// End-to-end tests of the plan driver: a Q1-shaped plan (TableScanNode -> grouped AggregationNode
// with a fused predicate) is compiled with compile_plan and executed against a Catalog. Negative
// tests cover the plan shapes the driver rejects and the catalog validation of scan names and
// column references.

#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace {

using namespace dbcompiler;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::read_column;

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
  std::shared_ptr<AggregationNode const> make_sales_plan(int32_t store_limit)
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
                                             AggregationNode::Tuning{});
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
};

TEST_F(DriverTest, CompilesAndExecutesFilteredGroupedAggregate)
{
  // Two partitions of 1000 rows, scanned below with chunk sizes that divide them differently.
  std::vector<std::vector<int32_t>> store_partitions(2);
  std::vector<std::vector<int32_t>> amount_partitions(2);
  for (int32_t partition_idx = 0; partition_idx < 2; ++partition_idx) {
    for (int32_t row_idx = 0; row_idx < 1000; ++row_idx) {
      store_partitions[partition_idx].push_back(row_idx % 5);
      amount_partitions[partition_idx].push_back(row_idx + 1000 * partition_idx);
    }
  }
  Catalog catalog = make_sales_catalog(store_partitions, amount_partitions);

  constexpr int32_t store_limit               = 3;
  std::shared_ptr<AggregationNode const> plan = make_sales_plan(store_limit);
  CompiledQuery query                         = compile_plan(*plan, catalog);

  std::map<int32_t, GroupExpectation> const expected =
    host_reference(store_partitions, amount_partitions, store_limit);

  // Run the same compiled query twice without recompiling, under chunk sizes that split each
  // partition into several chunks and into one, confirming that chunking is a per-run choice and
  // does not change the result.
  for (SizeType const chunk_size : {SizeType{512}, SizeType{4096}}) {
    ExecuteOptions options;
    options.chunk_size            = chunk_size;
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), options);
    stream().synchronize();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_columns(), 3u);
    std::map<int32_t, GroupExpectation> const groups = read_result(*result);
    ASSERT_EQ(groups.size(), expected.size());
    for (auto const& [key, expectation] : expected) {
      ASSERT_TRUE(groups.contains(key));
      EXPECT_EQ(groups.at(key).sum, expectation.sum) << "key " << key << " chunk " << chunk_size;
      EXPECT_EQ(groups.at(key).count, expectation.count)
        << "key " << key << " chunk " << chunk_size;
    }
  }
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
  stream().synchronize();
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
  AggregationNode const plan{scan,
                             predicate,
                             {{amount, AggregationNode::AggregateFunction::SUM},
                              {nullptr, AggregationNode::AggregateFunction::COUNT}},
                             {},
                             AggregationNode::Tuning{}};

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

  // As in the grouped test above, run twice under chunk sizes that split each partition into
  // several chunks and into one; each run builds a fresh reduce state.
  for (SizeType const chunk_size : {SizeType{512}, SizeType{4096}}) {
    ExecuteOptions options;
    options.chunk_size            = chunk_size;
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), options);
    stream().synchronize();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_rows(), 1u);
    ASSERT_EQ(result->num_columns(), 2u);
    EXPECT_EQ(read_column<int64_t>(result->column(0), 1, stream())[0], expected_sum)
      << "chunk " << chunk_size;
    EXPECT_EQ(read_column<int64_t>(result->column(1), 1, stream())[0], expected_count)
      << "chunk " << chunk_size;
  }
}

// The three group-by strategies are different ways of carrying out one logical aggregation, so
// they have to agree group for group. Run without a predicate because the driver cannot fuse one
// into global_only yet (covered by RejectsUnsupportedGroupbyTuning below).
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

  for (AggregationNode::GroupbyStrategy const strategy :
       {AggregationNode::GroupbyStrategy::local_preagg_then_global,
        AggregationNode::GroupbyStrategy::local_then_global,
        AggregationNode::GroupbyStrategy::global_only}) {
    auto scan =
      std::make_shared<TableScanNode>("sales", std::vector<std::string>{"store", "amount"});
    auto store  = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto amount = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
    AggregationNode::Tuning tuning;
    tuning.strategy = strategy;
    AggregationNode const plan{scan,
                               /*predicate=*/nullptr,
                               {{amount, AggregationNode::AggregateFunction::SUM},
                                {nullptr, AggregationNode::AggregateFunction::COUNT}},
                               {store},
                               tuning};

    CompiledQuery query = compile_plan(plan, catalog);
    // A chunk size that splits each partition several ways, so every strategy has to merge groups
    // seen in more than one chunk.
    ExecuteOptions options;
    options.chunk_size            = 512;
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), options);
    stream().synchronize();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_columns(), 3u);

    int const strategy_idx                           = static_cast<int>(strategy);
    std::map<int32_t, GroupExpectation> const groups = read_result(*result);
    ASSERT_EQ(groups.size(), expected.size()) << "strategy " << strategy_idx;
    for (auto const& [key, expectation] : expected) {
      ASSERT_TRUE(groups.contains(key)) << "strategy " << strategy_idx << " key " << key;
      EXPECT_EQ(groups.at(key).sum, expectation.sum)
        << "strategy " << strategy_idx << " key " << key;
      EXPECT_EQ(groups.at(key).count, expectation.count)
        << "strategy " << strategy_idx << " key " << key;
    }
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

  // With the right strategy it is still refused, because the driver lowers every scan column as
  // plain and the dict path would read those plain keys as dictionary codes.
  AggregationNode::Tuning dict_with_preagg;
  dict_with_preagg.use_dict_preagg = true;
  AggregationNode const unsupported_dict{scan, nullptr, aggregates, keys, dict_with_preagg};
  EXPECT_THROW((void)compile_plan(unsupported_dict, catalog), NotImplementedError);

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

  // Keys with no aggregates is the SELECT DISTINCT shape. Its aggregate state would be zero bytes,
  // so it has to be rejected while compiling rather than by an operator invariant while executing.
  AggregationNode const no_aggregates{scan, nullptr, {}, {store}, AggregationNode::Tuning{}};
  EXPECT_THROW((void)compile_plan(no_aggregates, catalog), NotImplementedError);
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
}

TEST_F(DriverTest, TableScanNodeValidatesLocally)
{
  EXPECT_THROW(TableScanNode("", {"store"}), LogicError);
  EXPECT_THROW(TableScanNode("sales", {}), LogicError);
  EXPECT_THROW(TableScanNode("sales", {"store", "store"}), LogicError);
}

}  // namespace
