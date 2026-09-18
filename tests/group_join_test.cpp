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

#include "../src/runtime/concrete_operator_blueprints.hpp"
#include "../src/runtime/plan_lowering.hpp"
#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/group_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace dbcompiler;
using dbcompiler::test::copy_host_to_device;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::read_column;

class GroupJoinTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }

  Catalog make_catalog()
  {
    Catalog catalog;
    DataType const int32_type{DataType::INT32};
    catalog.register_table("build_input", {{"build_key", int32_type}});
    catalog.register_table("probe_input", {{"probe_key", int32_type}, {"probe_value", int32_type}});
    append_partition(catalog, "build_input", {{1, 2}});
    append_partition(catalog, "build_input", {{4}});
    append_partition(catalog, "probe_input", {{1, 1}, {10, 11}});
    append_partition(catalog, "probe_input", {{3, 4}, {30, 40}});
    return catalog;
  }

  Catalog make_nullable_catalog()
  {
    Catalog catalog;
    DataType const int32_type{DataType::INT32};
    DataType const nullable_int32_type{DataType::INT32, /*nullable=*/true};
    catalog.register_table("build_input", {{"build_key", int32_type}});
    catalog.register_table("probe_input",
                           {{"probe_key", int32_type}, {"probe_value", nullable_int32_type}});
    append_partition(catalog, "build_input", {{1, 2, 4}});

    std::vector<std::unique_ptr<Column>> probe_columns;
    probe_columns.push_back(make_int32_column({1, 1, 4}, stream()));
    probe_columns.push_back(make_nullable_int32_column({10, 11, 40}, {1, 0, 1}));
    catalog.append_partition("probe_input", dbcompiler::test::make_table(std::move(probe_columns)));
    return catalog;
  }

  Catalog make_empty_probe_catalog()
  {
    Catalog catalog;
    DataType const int32_type{DataType::INT32};
    catalog.register_table("build_input", {{"build_key", int32_type}});
    catalog.register_table("probe_input", {{"probe_key", int32_type}, {"probe_value", int32_type}});
    append_partition(catalog, "build_input", {{1, 2, 4}});
    return catalog;
  }

  Catalog make_empty_build_catalog()
  {
    Catalog catalog;
    DataType const int32_type{DataType::INT32};
    catalog.register_table("build_input", {{"build_key", int32_type}});
    catalog.register_table("probe_input", {{"probe_key", int32_type}, {"probe_value", int32_type}});
    append_partition(catalog, "probe_input", {{1, 4}, {10, 40}});
    return catalog;
  }

  std::shared_ptr<DistinctBuildKeyGroupJoinNode> make_count_plan(
    bool preserve_left,
    bool count_star            = false,
    bool probe_value_nullable  = false,
    GroupJoinStrategy strategy = GroupJoinStrategy::generic)
  {
    DataType const int32_type{DataType::INT32};
    std::shared_ptr<TableScanNode> preserved =
      std::make_shared<TableScanNode>("build_input", std::vector<std::string>{"build_key"});
    std::shared_ptr<TableScanNode> non_preserved = std::make_shared<TableScanNode>(
      "probe_input", std::vector<std::string>{"probe_key", "probe_value"});

    std::shared_ptr<PlanNode const> left  = preserve_left ? preserved : non_preserved;
    std::shared_ptr<PlanNode const> right = preserve_left ? non_preserved : preserved;
    std::vector<std::shared_ptr<Expression const>> left_keys{
      std::make_shared<ColumnRefExpression>(0, int32_type)};
    std::vector<std::shared_ptr<Expression const>> right_keys{
      std::make_shared<ColumnRefExpression>(0, int32_type)};
    std::shared_ptr<Expression const> count_input =
      count_star ? nullptr
                 : std::make_shared<ColumnRefExpression>(
                     1, DataType{DataType::INT32, /*nullable=*/probe_value_nullable});
    std::vector<AggregationNode::Aggregate> aggregates{
      {count_input, AggregationNode::AggregateFunction::COUNT}};
    return std::make_shared<DistinctBuildKeyGroupJoinNode>(
      left,
      right,
      left_keys,
      right_keys,
      std::vector<std::shared_ptr<Expression const>>{
        std::make_shared<ColumnRefExpression>(0, int32_type)},
      std::move(aggregates),
      /*residual_predicate=*/nullptr,
      preserve_left ? OuterJoinType::left : OuterJoinType::right,
      TmaPreloadConfig{},
      TmaPreloadConfig{},
      GroupJoinTuning{.strategy = strategy});
  }

  bool contains_group_join(PlanNode const& plan, Catalog const& catalog)
  {
    std::vector<Pipeline> pipelines = PlanLowering{catalog}.lower(plan);
    for (Pipeline const& pipeline : pipelines) {
      for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipeline.operators) {
        if (dynamic_cast<GroupJoinBlueprint*>(blueprint.get()) != nullptr) { return true; }
      }
    }
    return false;
  }

  std::unique_ptr<Table> execute(PlanNode const& plan, Catalog const& catalog)
  {
    CompiledQuery query = compile_plan(plan, catalog);
    ExecuteOptions options;
    options.num_threads           = 2;
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), options);
    stream().synchronize();
    for (SizeType column_idx = 0; column_idx < result->num_columns(); ++column_idx) {
      result->column(column_idx)
        ->materialize(stream(), mr(), MaterializationTarget{AccessClass::plain, RowLayout::dense});
    }
    stream().synchronize();
    return result;
  }

 private:
  std::unique_ptr<Column> make_nullable_int32_column(std::vector<int32_t> const& values,
                                                     std::vector<uint8_t> const& validity)
  {
    DBCOMPILER_EXPECTS(values.size() == validity.size(),
                       "nullable test values and validity must have equal length");
    std::unique_ptr<rmm::device_buffer> data = copy_host_to_device(values, stream());
    std::unique_ptr<rmm::device_buffer> mask = copy_host_to_device(validity, stream());
    stream().synchronize();
    return std::make_unique<Column>(DataType{DataType::INT32, /*nullable=*/true},
                                    static_cast<SizeType>(values.size()),
                                    Buffer{std::move(data)},
                                    Buffer{std::move(mask)});
  }

  void append_partition(Catalog& catalog,
                        std::string const& table_name,
                        std::vector<std::vector<int32_t>> const& host_columns)
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.reserve(host_columns.size());
    for (std::vector<int32_t> const& host_column : host_columns) {
      columns.push_back(make_int32_column(host_column, stream()));
    }
    catalog.append_partition(table_name, dbcompiler::test::make_table(std::move(columns)));
  }
};

TEST_F(GroupJoinTest, FusesBothPreservedBuildSides)
{
  Catalog catalog = make_catalog();
  for (bool const preserve_left : {true, false}) {
    std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts = make_count_plan(preserve_left);
    ASSERT_TRUE(contains_group_join(*counts, catalog));
    SortNode const sorted{counts, {{.column_idx = 0}}};
    std::unique_ptr<Table> result = execute(sorted, catalog);

    ASSERT_EQ(result->num_rows(), 3);
    EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
              (std::vector<int32_t>{1, 2, 4}));
    EXPECT_EQ(read_column<int64_t>(result->column(1), 3, stream()),
              (std::vector<int64_t>{2, 0, 1}));
  }
}

TEST_F(GroupJoinTest, PreaggregatesBeforeProbingPreservedKeys)
{
  Catalog catalog = make_catalog();
  for (bool const preserve_left : {true, false}) {
    std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts =
      make_count_plan(/*preserve_left=*/preserve_left,
                      /*count_star=*/false,
                      /*probe_value_nullable=*/false,
                      GroupJoinStrategy::preaggregate);
    SortNode const sorted{counts, {{.column_idx = 0}}};
    std::unique_ptr<Table> result = execute(sorted, catalog);

    ASSERT_EQ(result->num_rows(), 3);
    EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
              (std::vector<int32_t>{1, 2, 4}));
    EXPECT_EQ(read_column<int64_t>(result->column(1), 3, stream()),
              (std::vector<int64_t>{2, 0, 1}));
  }
}

TEST_F(GroupJoinTest, PreaggregationHandlesPackedKeySentinel)
{
  Catalog catalog;
  DataType const int32_type{DataType::INT32};
  DataType const int64_type{DataType::INT64};
  catalog.register_table("build_input", {{"build_key", int64_type}});
  catalog.register_table("probe_input", {{"probe_key", int64_type}, {"probe_value", int32_type}});
  std::vector<std::unique_ptr<Column>> preserved_columns;
  preserved_columns.push_back(make_int64_column({-1, 2}, stream()));
  catalog.append_partition("build_input",
                           dbcompiler::test::make_table(std::move(preserved_columns)));
  std::vector<std::unique_ptr<Column>> non_preserved_columns;
  non_preserved_columns.push_back(make_int64_column({-1, -1, 3}, stream()));
  non_preserved_columns.push_back(make_int32_column({10, 11, 30}, stream()));
  catalog.append_partition("probe_input",
                           dbcompiler::test::make_table(std::move(non_preserved_columns)));

  std::shared_ptr<TableScanNode> preserved =
    std::make_shared<TableScanNode>("build_input", std::vector<std::string>{"build_key"});
  std::shared_ptr<TableScanNode> non_preserved = std::make_shared<TableScanNode>(
    "probe_input", std::vector<std::string>{"probe_key", "probe_value"});
  std::shared_ptr<ColumnRefExpression> preserved_key =
    std::make_shared<ColumnRefExpression>(0, int64_type);
  std::shared_ptr<ColumnRefExpression> non_preserved_key =
    std::make_shared<ColumnRefExpression>(0, int64_type);
  std::shared_ptr<ColumnRefExpression> non_preserved_value =
    std::make_shared<ColumnRefExpression>(1, int32_type);
  std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts =
    std::make_shared<DistinctBuildKeyGroupJoinNode>(
      preserved,
      non_preserved,
      std::vector<std::shared_ptr<Expression const>>{preserved_key},
      std::vector<std::shared_ptr<Expression const>>{non_preserved_key},
      std::vector<std::shared_ptr<Expression const>>{preserved_key},
      std::vector<AggregationNode::Aggregate>{
        {non_preserved_value, AggregationNode::AggregateFunction::COUNT}},
      /*residual_predicate=*/nullptr,
      OuterJoinType::left,
      TmaPreloadConfig{},
      TmaPreloadConfig{},
      GroupJoinTuning{.strategy = GroupJoinStrategy::preaggregate});
  SortNode const sorted{counts, {{.column_idx = 0}}};
  std::unique_ptr<Table> result = execute(sorted, catalog);

  ASSERT_EQ(result->num_rows(), 2);
  EXPECT_EQ(read_column<int64_t>(result->column(0), 2, stream()), (std::vector<int64_t>{-1, 2}));
  EXPECT_EQ(read_column<int64_t>(result->column(1), 2, stream()), (std::vector<int64_t>{2, 0}));
}

TEST_F(GroupJoinTest, CountStarCountsMatchingRowsIncludingNullValues)
{
  Catalog catalog = make_nullable_catalog();
  for (GroupJoinStrategy const strategy :
       {GroupJoinStrategy::generic, GroupJoinStrategy::preaggregate}) {
    for (bool const preserve_left : {true, false}) {
      std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts =
        make_count_plan(/*preserve_left=*/preserve_left,
                        /*count_star=*/true,
                        /*probe_value_nullable=*/true,
                        strategy);
      SortNode const sorted{counts, {{.column_idx = 0}}};
      std::unique_ptr<Table> result = execute(sorted, catalog);

      ASSERT_EQ(result->num_rows(), 3);
      EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
                (std::vector<int32_t>{1, 2, 4}));
      EXPECT_EQ(read_column<int64_t>(result->column(1), 3, stream()),
                (std::vector<int64_t>{2, 0, 1}));
    }
  }
}

TEST_F(GroupJoinTest, CountsOnlyValidProbeValues)
{
  Catalog catalog = make_nullable_catalog();
  std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts =
    make_count_plan(/*preserve_left=*/true,
                    /*count_star=*/false,
                    /*probe_value_nullable=*/true);
  ASSERT_TRUE(contains_group_join(*counts, catalog));
  SortNode const sorted{counts, {{.column_idx = 0}}};
  std::unique_ptr<Table> result = execute(sorted, catalog);

  ASSERT_EQ(result->num_rows(), 3);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()), (std::vector<int32_t>{1, 2, 4}));
  EXPECT_EQ(read_column<int64_t>(result->column(1), 3, stream()), (std::vector<int64_t>{1, 0, 1}));
}

TEST_F(GroupJoinTest, PreaggregationCountsOnlyValidProbeValues)
{
  Catalog catalog = make_nullable_catalog();
  for (bool const preserve_left : {true, false}) {
    std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts =
      make_count_plan(/*preserve_left=*/preserve_left,
                      /*count_star=*/false,
                      /*probe_value_nullable=*/true,
                      GroupJoinStrategy::preaggregate);
    SortNode const sorted{counts, {{.column_idx = 0}}};
    std::unique_ptr<Table> result = execute(sorted, catalog);

    ASSERT_EQ(result->num_rows(), 3);
    EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
              (std::vector<int32_t>{1, 2, 4}));
    EXPECT_EQ(read_column<int64_t>(result->column(1), 3, stream()),
              (std::vector<int64_t>{1, 0, 1}));
  }
}

TEST_F(GroupJoinTest, EmitsZeroForEveryBuildRowWithoutProbeChunks)
{
  Catalog catalog                                       = make_empty_probe_catalog();
  std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts = make_count_plan(/*preserve_left=*/true);
  ASSERT_TRUE(contains_group_join(*counts, catalog));
  SortNode const sorted{counts, {{.column_idx = 0}}};
  std::unique_ptr<Table> result = execute(sorted, catalog);

  ASSERT_EQ(result->num_rows(), 3);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()), (std::vector<int32_t>{1, 2, 4}));
  EXPECT_EQ(read_column<int64_t>(result->column(1), 3, stream()), (std::vector<int64_t>{0, 0, 0}));
}

TEST_F(GroupJoinTest, PreaggregationEmitsZeroWithoutProbeChunks)
{
  Catalog catalog = make_empty_probe_catalog();
  for (bool const preserve_left : {true, false}) {
    std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts =
      make_count_plan(/*preserve_left=*/preserve_left,
                      /*count_star=*/false,
                      /*probe_value_nullable=*/false,
                      GroupJoinStrategy::preaggregate);
    SortNode const sorted{counts, {{.column_idx = 0}}};
    std::unique_ptr<Table> result = execute(sorted, catalog);

    ASSERT_EQ(result->num_rows(), 3);
    EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
              (std::vector<int32_t>{1, 2, 4}));
    EXPECT_EQ(read_column<int64_t>(result->column(1), 3, stream()),
              (std::vector<int64_t>{0, 0, 0}));
  }
}

TEST_F(GroupJoinTest, ProducesEmptyResultForEmptyBuild)
{
  Catalog catalog                                       = make_empty_build_catalog();
  std::shared_ptr<DistinctBuildKeyGroupJoinNode> counts = make_count_plan(/*preserve_left=*/true);
  ASSERT_TRUE(contains_group_join(*counts, catalog));
  std::unique_ptr<Table> result = execute(*counts, catalog);
  EXPECT_EQ(result->num_rows(), 0);
  EXPECT_EQ(result->num_columns(), 2);
}

}  // namespace
