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

#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/anti_join.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/inner_join.hpp>
#include <dbcompiler/plan/outer_join.hpp>
#include <dbcompiler/plan/project.hpp>
#include <dbcompiler/plan/reusable_materialize.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/singleton_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cudf/table/table.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace dbcompiler;
using dbcompiler::test::make_decimal64_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::make_string_column;
using dbcompiler::test::read_column;
using dbcompiler::test::read_strings;
using dbcompiler::test::read_validity;

class DriverJoinTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }

  Catalog make_catalog(bool distinct_right_keys)
  {
    Catalog catalog;
    catalog.register_table("left_input",
                           {{"left_id", DataType{DataType::INT32}},
                            {"left_key", DataType{DataType::INT32}},
                            {"left_value", DataType{DataType::INT32}}});
    catalog.register_table("right_input",
                           {{"right_key", DataType{DataType::INT32}},
                            {"right_value", DataType{DataType::INT32}},
                            {"enabled", DataType{DataType::INT32}}});

    append_partition(catalog, "left_input", {{10, 20, 21}, {1, 2, 2}, {100, 200, 201}});
    append_partition(catalog, "left_input", {{30, 40}, {3, 4}, {300, 400}});
    if (distinct_right_keys) {
      append_partition(catalog, "right_input", {{2, 3, 4}, {220, 330, 440}, {1, 0, 1}});
    } else {
      append_partition(catalog, "right_input", {{2, 2}, {220, 221}, {1, 1}});
      append_partition(catalog, "right_input", {{3, 3, 5}, {330, 331, 550}, {0, 1, 1}});
    }
    return catalog;
  }

  Catalog make_correlated_catalog(bool compress_candidate_key = false)
  {
    Catalog catalog;
    ColumnEncoding const candidate_key_encoding =
      compress_candidate_key ? ColumnEncoding{.value_spec = for_bitpack_spec()} : ColumnEncoding{};
    catalog.register_table("candidate",
                           {{"order_key", DataType{DataType::INT32}, candidate_key_encoding},
                            {"supplier_key", DataType{DataType::INT32}}});
    catalog.register_table(
      "lineitem_alias",
      {{"order_key", DataType{DataType::INT32}}, {"supplier_key", DataType{DataType::INT32}}});
    if (compress_candidate_key) {
      std::vector<std::unique_ptr<Column>> columns;
      columns.push_back(
        dbcompiler::test::make_for_bitpack_int32_column({1, 2, 3, 4}, stream(), mr()));
      columns.push_back(make_int32_column({10, 20, 30, 40}, stream()));
      catalog.append_partition("candidate", dbcompiler::test::make_table(std::move(columns)));
    } else {
      append_partition(catalog, "candidate", {{1, 2, 3, 4}, {10, 20, 30, 40}});
    }
    append_partition(catalog, "lineitem_alias", {{1, 2, 3}, {10, 21, 30}});
    append_partition(catalog, "lineitem_alias", {{3, 5}, {31, 50}});
    return catalog;
  }

  struct JoinInputs {
    std::shared_ptr<TableScanNode> left;
    std::shared_ptr<TableScanNode> right;
    std::shared_ptr<ColumnRefExpression> left_key;
    std::shared_ptr<ColumnRefExpression> right_key;
    std::shared_ptr<Expression const> residual_predicate;
  };

  JoinInputs make_join_inputs()
  {
    std::shared_ptr<TableScanNode> left = std::make_shared<TableScanNode>(
      "left_input", std::vector<std::string>{"left_id", "left_key", "left_value"});
    std::shared_ptr<TableScanNode> right = std::make_shared<TableScanNode>(
      "right_input", std::vector<std::string>{"right_key", "right_value", "enabled"});
    std::shared_ptr<ColumnRefExpression> left_key =
      std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT32});
    std::shared_ptr<ColumnRefExpression> right_key =
      std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
    std::shared_ptr<ColumnRefExpression> enabled = std::make_shared<ColumnRefExpression>(
      2, DataType{DataType::INT32}, ExpressionInputSide::right);
    std::shared_ptr<Expression const> residual_predicate = std::make_shared<BinaryExpression>(
      BinaryOperator::GREATER, enabled, std::make_shared<LiteralExpression>(0));
    return JoinInputs{std::move(left),
                      std::move(right),
                      std::move(left_key),
                      std::move(right_key),
                      residual_predicate};
  }

  std::unique_ptr<Table> execute_sorted(PlanNode const& plan,
                                        Catalog const& catalog,
                                        SizeType num_threads = 1)
  {
    CompiledQuery query = compile_plan(plan, catalog);
    ExecuteOptions options;
    options.num_threads           = num_threads;
    std::unique_ptr<Table> result = query.execute(catalog, stream(), mr(), options);
    stream().synchronize();
    for (SizeType column_idx = 0; column_idx < result->num_columns(); ++column_idx) {
      result->column(column_idx)
        ->materialize(stream(),
                      mr(),
                      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                        dbcompiler::RowLayout::dense});
    }
    stream().synchronize();
    return result;
  }

 private:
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

TEST_F(DriverJoinTest, ExecutesBuildRightSemiJoin)
{
  Catalog catalog   = make_catalog(/*distinct_right_keys=*/false);
  JoinInputs inputs = make_join_inputs();
  std::shared_ptr<SemiJoinNode> join =
    std::make_shared<SemiJoinNode>(inputs.left,
                                   inputs.right,
                                   std::vector<std::shared_ptr<Expression const>>{inputs.left_key},
                                   std::vector<std::shared_ptr<Expression const>>{inputs.right_key},
                                   inputs.residual_predicate,
                                   JoinBuildStrategy::build_right,
                                   TmaPreloadConfig{{1}, 256});
  SortNode const plan{join, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 3);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
            (std::vector<int32_t>{20, 21, 30}));
  EXPECT_EQ(read_column<int32_t>(result->column(1), 3, stream()), (std::vector<int32_t>{2, 2, 3}));
}

class DriverAntiJoinTest : public DriverJoinTest,
                           public testing::WithParamInterface<JoinBuildStrategy> {};

TEST_P(DriverAntiJoinTest, ExecutesBothBuildStrategies)
{
  Catalog catalog   = make_catalog(/*distinct_right_keys=*/false);
  JoinInputs inputs = make_join_inputs();
  std::shared_ptr<AntiJoinNode> join =
    std::make_shared<AntiJoinNode>(inputs.left,
                                   inputs.right,
                                   std::vector<std::shared_ptr<Expression const>>{inputs.left_key},
                                   std::vector<std::shared_ptr<Expression const>>{inputs.right_key},
                                   inputs.residual_predicate,
                                   GetParam());
  SortNode const plan{join, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 2);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 2, stream()), (std::vector<int32_t>{10, 40}));
  EXPECT_EQ(read_column<int32_t>(result->column(2), 2, stream()), (std::vector<int32_t>{100, 400}));
}

INSTANTIATE_TEST_SUITE_P(AllBuildStrategies,
                         DriverAntiJoinTest,
                         testing::Values(JoinBuildStrategy::build_left,
                                         JoinBuildStrategy::build_right));

struct OuterJoinParameter {
  OuterJoinType join_type;
  JoinBuildStrategy build_strategy;
};

class DriverOuterJoinTest : public DriverJoinTest,
                            public testing::WithParamInterface<OuterJoinParameter> {};

TEST_P(DriverOuterJoinTest, ExecutesLogicalAndPhysicalStrategy)
{
  Catalog catalog                      = make_catalog(/*distinct_right_keys=*/false);
  JoinInputs inputs                    = make_join_inputs();
  OuterJoinParameter const parameter   = GetParam();
  TmaPreloadConfig const left_preload  = parameter.build_strategy == JoinBuildStrategy::build_right
                                           ? TmaPreloadConfig{{1}, 256}
                                           : TmaPreloadConfig{};
  TmaPreloadConfig const right_preload = parameter.build_strategy == JoinBuildStrategy::build_left
                                           ? TmaPreloadConfig{{0, 2}, 256}
                                           : TmaPreloadConfig{};
  std::shared_ptr<OuterJoinNode> join  = std::make_shared<OuterJoinNode>(
    inputs.left,
    inputs.right,
    std::vector<std::shared_ptr<Expression const>>{inputs.left_key},
    std::vector<std::shared_ptr<Expression const>>{inputs.right_key},
    inputs.residual_predicate,
    parameter.join_type,
    parameter.build_strategy,
    OuterJoinStrategy::generic,
    left_preload,
    right_preload);
  bool const preserve_left = parameter.join_type == OuterJoinType::left;
  SortNode const plan{
    join, {{.column_idx = preserve_left ? SizeType{0} : SizeType{4}, .ascending = true}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 7u);
  ASSERT_EQ(result->num_columns(), 6u);
  if (preserve_left) {
    EXPECT_EQ(read_column<int32_t>(result->column(0), 7, stream()),
              (std::vector<int32_t>{10, 20, 20, 21, 21, 30, 40}));
    EXPECT_EQ(
      read_column<int32_t>(result->column(4), 7, stream()),
      (std::vector<int32_t>{int32_null_sentinel, 220, 221, 220, 221, 331, int32_null_sentinel}));
    EXPECT_EQ(read_validity(result->column(4), 7, stream()),
              (std::vector<uint8_t>{0, 1, 1, 1, 1, 1, 0}));
    EXPECT_FALSE(result->column(0)->type().nullable());
    EXPECT_TRUE(result->column(4)->type().nullable());
  } else {
    EXPECT_EQ(read_column<int32_t>(result->column(0), 7, stream()),
              (std::vector<int32_t>{20, 21, 20, 21, int32_null_sentinel, 30, int32_null_sentinel}));
    EXPECT_EQ(read_column<int32_t>(result->column(4), 7, stream()),
              (std::vector<int32_t>{220, 220, 221, 221, 330, 331, 550}));
    EXPECT_EQ(read_validity(result->column(0), 7, stream()),
              (std::vector<uint8_t>{1, 1, 1, 1, 0, 1, 0}));
    EXPECT_TRUE(result->column(0)->type().nullable());
    EXPECT_FALSE(result->column(4)->type().nullable());
  }
}

INSTANTIATE_TEST_SUITE_P(
  AllOuterJoinStrategies,
  DriverOuterJoinTest,
  testing::Values(OuterJoinParameter{OuterJoinType::left, JoinBuildStrategy::build_left},
                  OuterJoinParameter{OuterJoinType::left, JoinBuildStrategy::build_right},
                  OuterJoinParameter{OuterJoinType::right, JoinBuildStrategy::build_left},
                  OuterJoinParameter{OuterJoinType::right, JoinBuildStrategy::build_right}));

TEST_F(DriverJoinTest, ExecutesDistinctBuildKeyOuterJoinForEveryLogicalAndBuildSide)
{
  DataType const int32_type{DataType::INT32};
  Catalog catalog;
  catalog.register_table("distinct_outer_left",
                         {{"left_key", int32_type}, {"left_value", int32_type}});
  catalog.register_table(
    "distinct_outer_right",
    {{"right_key", int32_type}, {"right_value", int32_type}, {"right_enabled", int32_type}});
  auto append = [this, &catalog](std::string const& table_name,
                                 std::vector<std::vector<int32_t>> const& host_columns) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.reserve(host_columns.size());
    for (std::vector<int32_t> const& host_column : host_columns) {
      columns.push_back(make_int32_column(host_column, stream()));
    }
    catalog.append_partition(table_name, dbcompiler::test::make_table(std::move(columns)));
  };
  append("distinct_outer_left", {{1, 2}, {10, 20}});
  append("distinct_outer_left", {{3, 4}, {30, 40}});
  append("distinct_outer_right", {{2, 3}, {200, 300}, {1, 0}});
  append("distinct_outer_right", {{4}, {400}, {1}});

  for (OuterJoinType const join_type : {OuterJoinType::left, OuterJoinType::right}) {
    for (JoinBuildStrategy const build_strategy :
         {JoinBuildStrategy::build_left, JoinBuildStrategy::build_right}) {
      TmaPreloadConfig const left_preload  = build_strategy == JoinBuildStrategy::build_right
                                               ? TmaPreloadConfig{{0}, 256}
                                               : TmaPreloadConfig{};
      TmaPreloadConfig const right_preload = build_strategy == JoinBuildStrategy::build_left
                                               ? TmaPreloadConfig{{0, 2}, 256}
                                               : TmaPreloadConfig{};
      std::shared_ptr<TableScanNode> left  = std::make_shared<TableScanNode>(
        "distinct_outer_left", std::vector<std::string>{"left_key", "left_value"});
      std::shared_ptr<TableScanNode> right = std::make_shared<TableScanNode>(
        "distinct_outer_right",
        std::vector<std::string>{"right_key", "right_value", "right_enabled"});
      std::shared_ptr<Expression const> residual = std::make_shared<BinaryExpression>(
        BinaryOperator::GREATER,
        std::make_shared<ColumnRefExpression>(2, int32_type, ExpressionInputSide::right),
        std::make_shared<LiteralExpression>(0));
      std::shared_ptr<OuterJoinNode> join =
        std::make_shared<OuterJoinNode>(left,
                                        right,
                                        std::vector<std::shared_ptr<Expression const>>{
                                          std::make_shared<ColumnRefExpression>(0, int32_type)},
                                        std::vector<std::shared_ptr<Expression const>>{
                                          std::make_shared<ColumnRefExpression>(0, int32_type)},
                                        residual,
                                        join_type,
                                        build_strategy,
                                        OuterJoinStrategy::distinct_build_keys,
                                        left_preload,
                                        right_preload);
      bool const preserve_left = join_type == OuterJoinType::left;
      SortNode const plan{
        join, {{.column_idx = preserve_left ? SizeType{0} : SizeType{2}, .ascending = true}}};

      std::unique_ptr<Table> result = execute_sorted(plan, catalog);
      if (preserve_left) {
        ASSERT_EQ(result->num_rows(), 4);
        EXPECT_EQ(read_column<int32_t>(result->column(0), 4, stream()),
                  (std::vector<int32_t>{1, 2, 3, 4}));
        EXPECT_EQ(read_column<int32_t>(result->column(2), 4, stream()),
                  (std::vector<int32_t>{int32_null_sentinel, 2, int32_null_sentinel, 4}));
        EXPECT_EQ(read_validity(result->column(2), 4, stream()),
                  (std::vector<uint8_t>{0, 1, 0, 1}));
      } else {
        ASSERT_EQ(result->num_rows(), 3);
        EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
                  (std::vector<int32_t>{2, int32_null_sentinel, 4}));
        EXPECT_EQ(read_validity(result->column(0), 3, stream()), (std::vector<uint8_t>{1, 0, 1}));
        EXPECT_EQ(read_column<int32_t>(result->column(2), 3, stream()),
                  (std::vector<int32_t>{2, 3, 4}));
      }
    }
  }
}

TEST_F(DriverJoinTest, CountsNullableOuterJoinColumnThroughTwoPhaseGroupby)
{
  Catalog catalog = make_catalog(/*distinct_right_keys=*/false);
  for (JoinBuildStrategy const build_strategy :
       {JoinBuildStrategy::build_left, JoinBuildStrategy::build_right}) {
    JoinInputs inputs                   = make_join_inputs();
    std::shared_ptr<OuterJoinNode> join = std::make_shared<OuterJoinNode>(
      inputs.left,
      inputs.right,
      std::vector<std::shared_ptr<Expression const>>{inputs.left_key},
      std::vector<std::shared_ptr<Expression const>>{inputs.right_key},
      inputs.residual_predicate,
      OuterJoinType::left,
      build_strategy);
    std::shared_ptr<AggregationNode> counts = std::make_shared<AggregationNode>(
      join,
      /*predicate=*/nullptr,
      std::vector<AggregationNode::Aggregate>{
        {std::make_shared<ColumnRefExpression>(4u, DataType{DataType::INT32, /*nullable=*/true}),
         AggregationNode::AggregateFunction::COUNT}},
      std::vector<std::shared_ptr<Expression const>>{
        std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32})},
      AggregationNode::Tuning{});
    SortNode const plan{counts, {{.column_idx = 0}}};

    std::unique_ptr<Table> result = execute_sorted(plan, catalog);
    ASSERT_EQ(result->num_rows(), 5u);
    EXPECT_EQ(read_column<int32_t>(result->column(0), 5, stream()),
              (std::vector<int32_t>{10, 20, 21, 30, 40}));
    EXPECT_EQ(read_column<int64_t>(result->column(1), 5, stream()),
              (std::vector<int64_t>{0, 2, 2, 1, 0}));
  }
}

TEST_F(DriverJoinTest, OuterJoinDefaultsToBuildingTheNonPreservedSide)
{
  JoinInputs inputs = make_join_inputs();
  std::vector<std::shared_ptr<Expression const>> const left_keys{inputs.left_key};
  std::vector<std::shared_ptr<Expression const>> const right_keys{inputs.right_key};

  OuterJoinNode const left_join{
    inputs.left, inputs.right, left_keys, right_keys, nullptr, OuterJoinType::left};
  OuterJoinNode const right_join{
    inputs.left, inputs.right, left_keys, right_keys, nullptr, OuterJoinType::right};
  EXPECT_EQ(left_join.resolved_build_strategy(), JoinBuildStrategy::build_right);
  EXPECT_EQ(right_join.resolved_build_strategy(), JoinBuildStrategy::build_left);
}

TEST_F(DriverJoinTest, OuterJoinHandlesEitherEmptyInputWithBothBuildStrategies)
{
  DataType const int32_type{DataType::INT32};
  for (bool const empty_left : {false, true}) {
    for (OuterJoinType const join_type : {OuterJoinType::left, OuterJoinType::right}) {
      for (JoinBuildStrategy const build_strategy :
           {JoinBuildStrategy::build_left, JoinBuildStrategy::build_right}) {
        for (OuterJoinStrategy const strategy :
             {OuterJoinStrategy::generic, OuterJoinStrategy::distinct_build_keys}) {
          Catalog catalog;
          catalog.register_table("empty_left_input",
                                 {{"left_key", int32_type}, {"left_value", int32_type}});
          catalog.register_table("empty_right_input",
                                 {{"right_key", int32_type}, {"right_value", int32_type}});
          {
            std::vector<std::unique_ptr<Column>> columns;
            columns.push_back(make_int32_column({1, 2}, stream()));
            columns.push_back(make_int32_column({10, 20}, stream()));
            catalog.append_partition("empty_left_input",
                                     dbcompiler::test::make_table(std::move(columns)));
          }
          {
            std::vector<std::unique_ptr<Column>> columns;
            columns.push_back(make_int32_column({1, 2}, stream()));
            columns.push_back(make_int32_column({100, 200}, stream()));
            catalog.append_partition("empty_right_input",
                                     dbcompiler::test::make_table(std::move(columns)));
          }

          std::shared_ptr<TableScanNode> left = std::make_shared<TableScanNode>(
            "empty_left_input", std::vector<std::string>{"left_key", "left_value"});
          std::shared_ptr<TableScanNode> right = std::make_shared<TableScanNode>(
            "empty_right_input", std::vector<std::string>{"right_key", "right_value"});
          std::shared_ptr<PlanNode const> left_input  = left;
          std::shared_ptr<PlanNode const> right_input = right;
          std::shared_ptr<Expression const> keep_no_rows =
            std::make_shared<BinaryExpression>(BinaryOperator::LESS,
                                               std::make_shared<ColumnRefExpression>(0, int32_type),
                                               std::make_shared<LiteralExpression>(0));
          if (empty_left) {
            left_input = std::make_shared<FilterNode>(left, keep_no_rows);
          } else {
            right_input = std::make_shared<FilterNode>(right, keep_no_rows);
          }
          std::shared_ptr<OuterJoinNode> join =
            std::make_shared<OuterJoinNode>(left_input,
                                            right_input,
                                            std::vector<std::shared_ptr<Expression const>>{
                                              std::make_shared<ColumnRefExpression>(0, int32_type)},
                                            std::vector<std::shared_ptr<Expression const>>{
                                              std::make_shared<ColumnRefExpression>(0, int32_type)},
                                            nullptr,
                                            join_type,
                                            build_strategy,
                                            strategy);
          bool const preserve_left = join_type == OuterJoinType::left;
          SortNode const plan{
            join, {{.column_idx = preserve_left ? SizeType{0} : SizeType{2}, .ascending = true}}};

          std::unique_ptr<Table> result       = execute_sorted(plan, catalog);
          bool const preserved_input_is_empty = preserve_left == empty_left;
          SizeType const expected_rows        = preserved_input_is_empty ? 0 : 2;
          ASSERT_EQ(result->num_rows(), expected_rows)
            << "empty_left=" << empty_left << " preserve_left=" << preserve_left
            << " build_left=" << (build_strategy == JoinBuildStrategy::build_left);
          ASSERT_EQ(result->num_columns(), 4);
          EXPECT_EQ(result->column(0)->type().nullable(), !preserve_left);
          EXPECT_EQ(result->column(2)->type().nullable(), preserve_left);
          if (preserved_input_is_empty) { continue; }

          SizeType const null_column_idx      = preserve_left ? 2 : 0;
          SizeType const preserved_column_idx = preserve_left ? 0 : 2;
          EXPECT_EQ(read_column<int32_t>(result->column(preserved_column_idx), 2, stream()),
                    (std::vector<int32_t>{1, 2}));
          EXPECT_EQ(read_column<int32_t>(result->column(null_column_idx), 2, stream()),
                    (std::vector<int32_t>{int32_null_sentinel, int32_null_sentinel}));
          EXPECT_EQ(read_validity(result->column(null_column_idx), 2, stream()),
                    (std::vector<uint8_t>{0, 0}));
        }
      }
    }
  }
}

TEST_P(DriverOuterJoinTest, PushesProjectionAcrossBothLogicalInputs)
{
  Catalog catalog                     = make_catalog(/*distinct_right_keys=*/false);
  JoinInputs inputs                   = make_join_inputs();
  OuterJoinParameter const parameter  = GetParam();
  std::shared_ptr<OuterJoinNode> join = std::make_shared<OuterJoinNode>(
    inputs.left,
    inputs.right,
    std::vector<std::shared_ptr<Expression const>>{inputs.left_key},
    std::vector<std::shared_ptr<Expression const>>{inputs.right_key},
    inputs.residual_predicate,
    parameter.join_type,
    parameter.build_strategy);
  std::shared_ptr<ProjectNode> projected =
    std::make_shared<ProjectNode>(join, std::vector<SizeType>{2, 4});
  bool const preserve_left = parameter.join_type == OuterJoinType::left;
  SortNode const plan{
    projected, {{.column_idx = preserve_left ? SizeType{0} : SizeType{1}, .ascending = true}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog, /*num_threads=*/2);
  ASSERT_EQ(result->num_rows(), 7);
  ASSERT_EQ(result->num_columns(), 2);
  if (preserve_left) {
    EXPECT_EQ(read_column<int32_t>(result->column(0), 7, stream()),
              (std::vector<int32_t>{100, 200, 200, 201, 201, 300, 400}));
    EXPECT_EQ(
      read_column<int32_t>(result->column(1), 7, stream()),
      (std::vector<int32_t>{int32_null_sentinel, 220, 221, 220, 221, 331, int32_null_sentinel}));
    EXPECT_FALSE(result->column(0)->type().nullable());
    EXPECT_TRUE(result->column(1)->type().nullable());
  } else {
    EXPECT_EQ(
      read_column<int32_t>(result->column(0), 7, stream()),
      (std::vector<int32_t>{200, 201, 200, 201, int32_null_sentinel, 300, int32_null_sentinel}));
    EXPECT_EQ(read_column<int32_t>(result->column(1), 7, stream()),
              (std::vector<int32_t>{220, 220, 221, 221, 330, 331, 550}));
    EXPECT_TRUE(result->column(0)->type().nullable());
    EXPECT_FALSE(result->column(1)->type().nullable());
  }
}

TEST_F(DriverJoinTest, OuterJoinPreservesNullableStringsAndExportsNullsToCudf)
{
  DataType const int32_type{DataType::INT32};
  DataType const nullable_string_type{DataType::STRING, /*nullable=*/true};
  Catalog catalog;
  catalog.register_table("string_left",
                         {{"left_key", int32_type}, {"left_label", nullable_string_type}});
  catalog.register_table("string_right",
                         {{"right_key", int32_type}, {"right_label", nullable_string_type}});

  auto make_nullable_strings = [this](std::vector<std::string> const& strings,
                                      std::vector<uint8_t> const& validity) {
    std::unique_ptr<Column> column = make_string_column(strings, stream(), mr());
    ColumnContents contents        = column->release();
    contents.type                  = contents.type.with_nullability(true);
    contents.validity = Buffer{dbcompiler::test::copy_host_to_device(validity, stream())};
    return std::make_unique<Column>(std::move(contents));
  };
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({1, 2, 3}, stream()));
    columns.push_back(make_nullable_strings({"left-one-long", "", "left-three-long"},
                                            std::vector<uint8_t>{1, 0, 1}));
    catalog.append_partition("string_left", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({1, 2, 4}, stream()));
    columns.push_back(make_nullable_strings({"right-one-long", "", "right-four-long"},
                                            std::vector<uint8_t>{1, 0, 1}));
    catalog.append_partition("string_right", dbcompiler::test::make_table(std::move(columns)));
  }

  for (JoinBuildStrategy const build_strategy :
       {JoinBuildStrategy::build_left, JoinBuildStrategy::build_right}) {
    for (OuterJoinStrategy const strategy :
         {OuterJoinStrategy::generic, OuterJoinStrategy::distinct_build_keys}) {
      std::shared_ptr<TableScanNode> left = std::make_shared<TableScanNode>(
        "string_left", std::vector<std::string>{"left_key", "left_label"});
      std::shared_ptr<TableScanNode> right = std::make_shared<TableScanNode>(
        "string_right", std::vector<std::string>{"right_key", "right_label"});
      std::shared_ptr<OuterJoinNode> join =
        std::make_shared<OuterJoinNode>(left,
                                        right,
                                        std::vector<std::shared_ptr<Expression const>>{
                                          std::make_shared<ColumnRefExpression>(0, int32_type)},
                                        std::vector<std::shared_ptr<Expression const>>{
                                          std::make_shared<ColumnRefExpression>(0, int32_type)},
                                        nullptr,
                                        OuterJoinType::left,
                                        build_strategy,
                                        strategy);
      SortNode const plan{join, {{.column_idx = 0}}};

      std::unique_ptr<Table> result = execute_sorted(plan, catalog);
      ASSERT_EQ(result->num_rows(), 3);
      ASSERT_EQ(result->num_columns(), 4);
      EXPECT_EQ(read_strings(result->column(1), 3, stream(), mr()),
                (std::vector<std::string>{"left-one-long", "", "left-three-long"}));
      EXPECT_EQ(read_validity(result->column(1), 3, stream()), (std::vector<uint8_t>{1, 0, 1}));
      EXPECT_EQ(read_strings(result->column(3), 3, stream(), mr()),
                (std::vector<std::string>{"right-one-long", "", ""}));
      EXPECT_EQ(read_validity(result->column(3), 3, stream()), (std::vector<uint8_t>{1, 0, 0}));

      std::unique_ptr<cudf::table> cudf_result = to_cudf(std::move(result), stream(), mr());
      ASSERT_EQ(cudf_result->num_columns(), 4);
      ASSERT_EQ(cudf_result->view().num_rows(), 3);
      EXPECT_EQ(cudf_result->view().column(1).null_count(), 1);
      EXPECT_EQ(cudf_result->view().column(2).null_count(), 1);
      EXPECT_EQ(cudf_result->view().column(3).null_count(), 2);
    }
  }
}

TEST_F(DriverJoinTest, NestedBuildLeftJoinKeepsOuterJoinNullStorageAlive)
{
  DataType const int32_type{DataType::INT32};
  Catalog catalog;
  catalog.register_table("nested_left", {{"left_key", int32_type}, {"left_value", int32_type}});
  catalog.register_table("nested_right",
                         {{"right_key", int32_type}, {"right_label", DataType{DataType::STRING}}});
  catalog.register_table("nested_probe", {{"probe_key", int32_type}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({1, 2}, stream()));
    columns.push_back(make_int32_column({10, 20}, stream()));
    catalog.append_partition("nested_left", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({1}, stream()));
    columns.push_back(make_string_column({"matched-right-long"}, stream(), mr()));
    catalog.append_partition("nested_right", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({9}, stream()));
    catalog.append_partition("nested_probe", dbcompiler::test::make_table(std::move(columns)));
  }

  for (OuterJoinStrategy const strategy :
       {OuterJoinStrategy::generic, OuterJoinStrategy::distinct_build_keys}) {
    std::shared_ptr<TableScanNode> left = std::make_shared<TableScanNode>(
      "nested_left", std::vector<std::string>{"left_key", "left_value"});
    std::shared_ptr<TableScanNode> right = std::make_shared<TableScanNode>(
      "nested_right", std::vector<std::string>{"right_key", "right_label"});
    std::shared_ptr<OuterJoinNode> outer =
      std::make_shared<OuterJoinNode>(left,
                                      right,
                                      std::vector<std::shared_ptr<Expression const>>{
                                        std::make_shared<ColumnRefExpression>(0, int32_type)},
                                      std::vector<std::shared_ptr<Expression const>>{
                                        std::make_shared<ColumnRefExpression>(0, int32_type)},
                                      nullptr,
                                      OuterJoinType::left,
                                      JoinBuildStrategy::build_left,
                                      strategy);

    std::shared_ptr<TableScanNode> probe =
      std::make_shared<TableScanNode>("nested_probe", std::vector<std::string>{"probe_key"});
    std::shared_ptr<AntiJoinNode> anti =
      std::make_shared<AntiJoinNode>(outer,
                                     probe,
                                     std::vector<std::shared_ptr<Expression const>>{
                                       std::make_shared<ColumnRefExpression>(0, int32_type)},
                                     std::vector<std::shared_ptr<Expression const>>{
                                       std::make_shared<ColumnRefExpression>(0, int32_type)},
                                     nullptr,
                                     JoinBuildStrategy::build_left);
    SortNode const plan{anti, {{.column_idx = 0}}};

    std::unique_ptr<Table> result = execute_sorted(plan, catalog, /*num_threads=*/2);
    ASSERT_EQ(result->num_rows(), 2);
    ASSERT_EQ(result->num_columns(), 4);
    EXPECT_EQ(read_strings(result->column(3), 2, stream(), mr()),
              (std::vector<std::string>{"matched-right-long", ""}));
    EXPECT_EQ(read_validity(result->column(3), 2, stream()), (std::vector<uint8_t>{1, 0}));
  }
}

TEST_F(DriverJoinTest, ExecutesGenericInnerJoinWithDuplicateRightKeys)
{
  Catalog catalog   = make_catalog(/*distinct_right_keys=*/false);
  JoinInputs inputs = make_join_inputs();
  std::shared_ptr<ColumnRefExpression> filter_enabled =
    std::make_shared<ColumnRefExpression>(2, DataType{DataType::INT32});
  std::shared_ptr<Expression const> keep_all = std::make_shared<BinaryExpression>(
    BinaryOperator::GREATER_EQUAL, filter_enabled, std::make_shared<LiteralExpression>(0));
  std::shared_ptr<FilterNode> filtered_right = std::make_shared<FilterNode>(inputs.right, keep_all);
  std::shared_ptr<InnerJoinNode> join        = std::make_shared<InnerJoinNode>(
    inputs.left,
    filtered_right,
    std::vector<std::shared_ptr<Expression const>>{inputs.left_key},
    std::vector<std::shared_ptr<Expression const>>{inputs.right_key},
    inputs.residual_predicate,
    InnerJoinStrategy::generic);
  SortNode const plan{join, {{.column_idx = 0}, {.column_idx = 4}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 5);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 5, stream()),
            (std::vector<int32_t>{20, 20, 21, 21, 30}));
  EXPECT_EQ(read_column<int32_t>(result->column(2), 5, stream()),
            (std::vector<int32_t>{200, 200, 201, 201, 300}));
  EXPECT_EQ(read_column<int32_t>(result->column(4), 5, stream()),
            (std::vector<int32_t>{220, 221, 220, 221, 331}));
}

TEST_F(DriverJoinTest, ExecutesDistinctRightKeyInnerJoin)
{
  Catalog catalog                     = make_catalog(/*distinct_right_keys=*/true);
  JoinInputs inputs                   = make_join_inputs();
  std::shared_ptr<InnerJoinNode> join = std::make_shared<InnerJoinNode>(
    inputs.left,
    inputs.right,
    std::vector<std::shared_ptr<Expression const>>{inputs.left_key},
    std::vector<std::shared_ptr<Expression const>>{inputs.right_key},
    inputs.residual_predicate,
    InnerJoinStrategy::distinct_right_keys);
  SortNode const plan{join, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 3);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
            (std::vector<int32_t>{20, 21, 40}));
  EXPECT_EQ(read_column<int32_t>(result->column(3), 3, stream()), (std::vector<int32_t>{2, 2, 4}));
  EXPECT_EQ(read_column<int32_t>(result->column(4), 3, stream()),
            (std::vector<int32_t>{220, 220, 440}));
}

// The right build concatenates two chunks and therefore owns the merged STRING varlen buffer. The
// probe emits one chunk that borrows it. When the sort's finalize concatenates that lone chunk,
// the concatenate contract (dense, plain, owning on every path) makes the result self-contained,
// so it stays readable after the build endpoint is swept from the execution.
TEST_F(DriverJoinTest, SingleChunkJoinToSortDetachesOperatorOwnedStringVarlen)
{
  Catalog catalog;
  catalog.register_table("probe_input", {{"probe_key", DataType{DataType::INT32}}});
  catalog.register_table(
    "build_input",
    {{"build_key", DataType{DataType::INT32}}, {"build_label", DataType{DataType::STRING}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({2, 1}, stream()));
    catalog.append_partition("probe_input", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({1}, stream()));
    columns.push_back(make_string_column({"apple-long-label"}, stream(), mr()));
    catalog.append_partition("build_input", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({2}, stream()));
    columns.push_back(make_string_column({"zebra-long-label"}, stream(), mr()));
    catalog.append_partition("build_input", dbcompiler::test::make_table(std::move(columns)));
  }

  std::shared_ptr<TableScanNode> probe =
    std::make_shared<TableScanNode>("probe_input", std::vector<std::string>{"probe_key"});
  std::shared_ptr<TableScanNode> build = std::make_shared<TableScanNode>(
    "build_input", std::vector<std::string>{"build_key", "build_label"});
  std::shared_ptr<ColumnRefExpression> probe_key =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  std::shared_ptr<ColumnRefExpression> build_key =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  std::shared_ptr<InnerJoinNode> join =
    std::make_shared<InnerJoinNode>(probe,
                                    build,
                                    std::vector<std::shared_ptr<Expression const>>{probe_key},
                                    std::vector<std::shared_ptr<Expression const>>{build_key},
                                    /*residual_predicate=*/nullptr,
                                    InnerJoinStrategy::distinct_right_keys);
  SortNode const plan{join, {{.column_idx = 2u}}};

  CompiledQuery query           = compile_plan(plan, catalog);
  std::unique_ptr<Table> result = query.execute(catalog, stream(), mr());
  stream().synchronize();

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 2u);
  ASSERT_EQ(result->num_columns(), 3u);
  EXPECT_TRUE(result->column(2)->owns_varlen());
  result->column(2)->materialize(stream(),
                                 mr(),
                                 dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                   dbcompiler::RowLayout::dense});
  EXPECT_EQ(read_strings(result->column(2), 2u, stream(), mr()),
            (std::vector<std::string>{"apple-long-label", "zebra-long-label"}));
}

TEST_F(DriverJoinTest, ProjectsInnerJoinWithoutBuildingUnusedRightColumns)
{
  Catalog catalog                     = make_catalog(/*distinct_right_keys=*/true);
  JoinInputs inputs                   = make_join_inputs();
  std::shared_ptr<InnerJoinNode> join = std::make_shared<InnerJoinNode>(
    inputs.left,
    inputs.right,
    std::vector<std::shared_ptr<Expression const>>{inputs.left_key},
    std::vector<std::shared_ptr<Expression const>>{inputs.right_key},
    inputs.residual_predicate,
    InnerJoinStrategy::distinct_right_keys);
  std::shared_ptr<ProjectNode> projected =
    std::make_shared<ProjectNode>(join, std::vector<SizeType>{0, 2});
  SortNode const plan{projected, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 3);
  ASSERT_EQ(result->num_columns(), 2);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 3, stream()),
            (std::vector<int32_t>{20, 21, 40}));
  EXPECT_EQ(read_column<int32_t>(result->column(1), 3, stream()),
            (std::vector<int32_t>{200, 201, 400}));
}

TEST_F(DriverJoinTest, ExecutesBuildLeftSemiJoinWithCrossInputResidual)
{
  Catalog catalog = make_correlated_catalog(/*compress_candidate_key=*/true);
  auto left       = std::make_shared<TableScanNode>(
    "candidate", std::vector<std::string>{"order_key", "supplier_key"});
  auto right = std::make_shared<TableScanNode>(
    "lineitem_alias", std::vector<std::string>{"order_key", "supplier_key"});
  auto left_order  = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto right_order = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto left_supplier =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT32}, ExpressionInputSide::left);
  auto right_supplier =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT32}, ExpressionInputSide::right);
  auto residual =
    std::make_shared<BinaryExpression>(BinaryOperator::NOT_EQUAL, left_supplier, right_supplier);
  auto join =
    std::make_shared<SemiJoinNode>(left,
                                   right,
                                   std::vector<std::shared_ptr<Expression const>>{left_order},
                                   std::vector<std::shared_ptr<Expression const>>{right_order},
                                   residual,
                                   JoinBuildStrategy::build_left,
                                   TmaPreloadConfig{},
                                   TmaPreloadConfig{{0, 1}, 256});
  SortNode const plan{join, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 2);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 2, stream()), (std::vector<int32_t>{2, 3}));
  EXPECT_EQ(read_column<int32_t>(result->column(1), 2, stream()), (std::vector<int32_t>{20, 30}));
}

TEST_F(DriverJoinTest, PushesProjectIntoBuildLeftSemiJoinOutput)
{
  Catalog catalog                     = make_correlated_catalog();
  std::shared_ptr<TableScanNode> left = std::make_shared<TableScanNode>(
    "candidate", std::vector<std::string>{"order_key", "supplier_key"});
  std::shared_ptr<TableScanNode> right = std::make_shared<TableScanNode>(
    "lineitem_alias", std::vector<std::string>{"order_key", "supplier_key"});
  std::shared_ptr<ColumnRefExpression> left_order =
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  std::shared_ptr<ColumnRefExpression> right_order =
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  std::shared_ptr<ColumnRefExpression> left_supplier =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT32}, ExpressionInputSide::left);
  std::shared_ptr<ColumnRefExpression> right_supplier =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT32}, ExpressionInputSide::right);
  std::shared_ptr<Expression const> residual =
    std::make_shared<BinaryExpression>(BinaryOperator::NOT_EQUAL, left_supplier, right_supplier);
  std::shared_ptr<SemiJoinNode> join =
    std::make_shared<SemiJoinNode>(left,
                                   right,
                                   std::vector<std::shared_ptr<Expression const>>{left_order},
                                   std::vector<std::shared_ptr<Expression const>>{right_order},
                                   residual,
                                   JoinBuildStrategy::build_left);
  std::shared_ptr<ProjectNode> projected =
    std::make_shared<ProjectNode>(join, std::vector<SizeType>{1});
  SortNode const plan{projected, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 2);
  ASSERT_EQ(result->num_columns(), 1);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 2, stream()), (std::vector<int32_t>{20, 30}));
}

TEST_F(DriverJoinTest, ExecutesBuildLeftAntiJoinWithCrossInputResidual)
{
  Catalog catalog = make_correlated_catalog();
  auto left       = std::make_shared<TableScanNode>(
    "candidate", std::vector<std::string>{"order_key", "supplier_key"});
  auto right = std::make_shared<TableScanNode>(
    "lineitem_alias", std::vector<std::string>{"order_key", "supplier_key"});
  auto left_order  = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto right_order = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto left_supplier =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT32}, ExpressionInputSide::left);
  auto right_supplier =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT32}, ExpressionInputSide::right);
  auto residual =
    std::make_shared<BinaryExpression>(BinaryOperator::NOT_EQUAL, left_supplier, right_supplier);
  auto join =
    std::make_shared<AntiJoinNode>(left,
                                   right,
                                   std::vector<std::shared_ptr<Expression const>>{left_order},
                                   std::vector<std::shared_ptr<Expression const>>{right_order},
                                   residual,
                                   JoinBuildStrategy::build_left);
  SortNode const plan{join, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 2);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 2, stream()), (std::vector<int32_t>{1, 4}));
  EXPECT_EQ(read_column<int32_t>(result->column(1), 2, stream()), (std::vector<int32_t>{10, 40}));
}

class DriverRleJoinTest : public DriverJoinTest {
 protected:
  Catalog make_rle_catalog()
  {
    Catalog catalog;
    catalog.register_table(
      "candidate",
      {{"supplier_key", DataType{DataType::INT64}}, {"order_key", DataType{DataType::INT64}}});
    catalog.register_table(
      "lineitem_alias",
      {{"supplier_key", DataType{DataType::INT64}},
       {"order_key",
        DataType{DataType::INT64},
        ColumnEncoding{.value_spec = rle_spec(plain_spec(), delta_bitpack_spec())}}});

    std::vector<std::unique_ptr<Column>> candidate;
    candidate.push_back(dbcompiler::test::make_int64_column({10, 20, 30, 40}, stream()));
    candidate.push_back(dbcompiler::test::make_int64_column({1, 2, 3, 4}, stream()));
    catalog.append_partition("candidate", dbcompiler::test::make_table(std::move(candidate)));

    std::vector<int64_t> order_keys;
    for (int64_t const order_key : {1, 2, 3, 5}) {
      order_keys.insert(order_keys.end(), 6, order_key);
    }
    std::vector<std::unique_ptr<Column>> lineitem;
    lineitem.push_back(dbcompiler::test::make_int64_column({10, 11, 11, 11, 11, 11,  //
                                                            21, 21, 21, 21, 21, 21,  //
                                                            30, 30, 30, 30, 30, 31,  //
                                                            50, 50, 50, 50, 50, 50},
                                                           stream()));
    lineitem.push_back(
      dbcompiler::test::make_rle_int64_column(order_keys, stream(), mr(), /*delta_run_ends=*/true));
    catalog.append_partition("lineitem_alias", dbcompiler::test::make_table(std::move(lineitem)));
    return catalog;
  }

  std::shared_ptr<PlanNode> make_rle_join()
  {
    DataType const int64_type{DataType::INT64};
    auto right = std::make_shared<TableScanNode>(
      "lineitem_alias", std::vector<std::string>{"supplier_key", "order_key"});
    auto left = std::make_shared<TableScanNode>(
      "candidate", std::vector<std::string>{"supplier_key", "order_key"});
    std::vector<std::shared_ptr<Expression const>> left_keys{
      std::make_shared<ColumnRefExpression>(1, int64_type)};
    std::vector<std::shared_ptr<Expression const>> right_keys{
      std::make_shared<ColumnRefExpression>(1, int64_type)};
    std::shared_ptr<Expression const> suppliers_differ = std::make_shared<BinaryExpression>(
      BinaryOperator::NOT_EQUAL,
      std::make_shared<ColumnRefExpression>(0, int64_type, ExpressionInputSide::left),
      std::make_shared<ColumnRefExpression>(0, int64_type, ExpressionInputSide::right));
    std::shared_ptr<Expression const> probe_key_at_least_two = std::make_shared<BinaryExpression>(
      BinaryOperator::GREATER_EQUAL,
      std::make_shared<ColumnRefExpression>(1, int64_type, ExpressionInputSide::right),
      std::make_shared<LiteralExpression>(LiteralExpression::int64(2)));
    std::shared_ptr<Expression const> residual = std::make_shared<BinaryExpression>(
      BinaryOperator::LOGICAL_AND, probe_key_at_least_two, suppliers_differ);
    return std::make_shared<SemiJoinNode>(
      left, right, left_keys, right_keys, residual, JoinBuildStrategy::build_left);
  }
};

TEST_F(DriverRleJoinTest, ExecutesRunOrientedSemiJoin)
{
  Catalog catalog = make_rle_catalog();
  SortNode const plan{make_rle_join(), {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 2);
  EXPECT_EQ(read_column<int64_t>(result->column(0), 2, stream()), (std::vector<int64_t>{20, 30}));
  EXPECT_EQ(read_column<int64_t>(result->column(1), 2, stream()), (std::vector<int64_t>{2, 3}));
}

// The user asks for nothing beyond "the right key is unique": lowering sees that the left key is a
// whole-column RLE column and picks the run-oriented probe on its own. The key's run ends arrive
// delta-bitpacked, so the choice also depends on lowering restoring them to plain (the `searchable`
// materialization) while leaving the run values encoded.
TEST_F(DriverRleJoinTest, ExecutesRunOrientedDistinctKeyInnerJoin)
{
  Catalog catalog = make_rle_catalog();
  DataType const int64_type{DataType::INT64};
  std::shared_ptr<TableScanNode> left = std::make_shared<TableScanNode>(
    "lineitem_alias", std::vector<std::string>{"supplier_key", "order_key"});
  std::shared_ptr<TableScanNode> right = std::make_shared<TableScanNode>(
    "candidate", std::vector<std::string>{"supplier_key", "order_key"});
  // Keeps only keys 2 and above, then only rows whose supplier differs from the matched
  // candidate's.
  std::shared_ptr<Expression const> suppliers_differ = std::make_shared<BinaryExpression>(
    BinaryOperator::NOT_EQUAL,
    std::make_shared<ColumnRefExpression>(0, int64_type, ExpressionInputSide::left),
    std::make_shared<ColumnRefExpression>(0, int64_type, ExpressionInputSide::right));
  std::shared_ptr<Expression const> probe_key_at_least_two = std::make_shared<BinaryExpression>(
    BinaryOperator::GREATER_EQUAL,
    std::make_shared<ColumnRefExpression>(1, int64_type, ExpressionInputSide::left),
    std::make_shared<LiteralExpression>(LiteralExpression::int64(2)));
  std::shared_ptr<Expression const> residual = std::make_shared<BinaryExpression>(
    BinaryOperator::LOGICAL_AND, probe_key_at_least_two, suppliers_differ);
  std::shared_ptr<InnerJoinNode> join =
    std::make_shared<InnerJoinNode>(left,
                                    right,
                                    std::vector<std::shared_ptr<Expression const>>{
                                      std::make_shared<ColumnRefExpression>(1, int64_type)},
                                    std::vector<std::shared_ptr<Expression const>>{
                                      std::make_shared<ColumnRefExpression>(1, int64_type)},
                                    residual,
                                    InnerJoinStrategy::distinct_right_keys);
  SortNode const plan{join, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  // Run 1 is rejected by the key predicate, run 5 has no candidate, and run 3 loses the five rows
  // whose supplier equals the candidate's.
  ASSERT_EQ(result->num_rows(), 7);
  std::vector<int64_t> const expected_lineitem_suppliers{21, 21, 21, 21, 21, 21, 31};
  std::vector<int64_t> const expected_order_keys{2, 2, 2, 2, 2, 2, 3};
  std::vector<int64_t> const expected_candidate_suppliers{20, 20, 20, 20, 20, 20, 30};
  EXPECT_EQ(read_column<int64_t>(result->column(0), 7, stream()), expected_lineitem_suppliers);
  EXPECT_EQ(read_column<int64_t>(result->column(1), 7, stream()), expected_order_keys);
  EXPECT_EQ(read_column<int64_t>(result->column(2), 7, stream()), expected_candidate_suppliers);
  EXPECT_EQ(read_column<int64_t>(result->column(3), 7, stream()), expected_order_keys);
}

// HAVING-style comparison against an uncorrelated scalar: keep the measurements above the average,
// written as amount * count > sum so the comparison stays exact in integer arithmetic.
TEST_F(DriverJoinTest, ExecutesSingletonJoinAgainstKeylessAggregate)
{
  Catalog catalog;
  catalog.register_table(
    "measurement",
    {{"measurement_id", DataType{DataType::INT32}}, {"amount", DataType{DataType::INT64}}});
  for (auto const& [ids, amounts] :
       std::vector<std::pair<std::vector<int32_t>, std::vector<int64_t>>>{{{1, 2}, {10, 20}},
                                                                          {{3, 4}, {30, 40}}}) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column(ids, stream()));
    columns.push_back(make_int64_column(amounts, stream()));
    catalog.append_partition("measurement", dbcompiler::test::make_table(std::move(columns)));
  }

  DataType const int64_type{DataType::INT64};
  std::shared_ptr<TableScanNode> measurements = std::make_shared<TableScanNode>(
    "measurement", std::vector<std::string>{"measurement_id", "amount"});
  std::shared_ptr<TableScanNode> amounts =
    std::make_shared<TableScanNode>("measurement", std::vector<std::string>{"amount"});
  std::shared_ptr<AggregationNode> statistics = std::make_shared<AggregationNode>(
    amounts,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{std::make_shared<ColumnRefExpression>(0u, int64_type),
                                             AggregationNode::AggregateFunction::SUM},
                                            {nullptr, AggregationNode::AggregateFunction::COUNT}},
    std::vector<std::shared_ptr<Expression const>>{},
    AggregationNode::Tuning{});

  auto amount = std::make_shared<ColumnRefExpression>(1u, int64_type, ExpressionInputSide::left);
  auto total  = std::make_shared<ColumnRefExpression>(0u, int64_type, ExpressionInputSide::right);
  auto count  = std::make_shared<ColumnRefExpression>(1u, int64_type, ExpressionInputSide::right);
  std::shared_ptr<Expression const> above_average = std::make_shared<BinaryExpression>(
    BinaryOperator::GREATER,
    std::make_shared<BinaryExpression>(BinaryOperator::MUL, amount, count),
    total);
  std::shared_ptr<SingletonJoinNode> join = std::make_shared<SingletonJoinNode>(
    measurements, statistics, above_average, TmaPreloadConfig{{1}, 256});
  SortNode const plan{join, {{.column_idx = 0}}};

  for (SizeType const num_threads : {SizeType{1}, SizeType{4}}) {
    std::unique_ptr<Table> result = execute_sorted(plan, catalog, num_threads);
    ASSERT_EQ(result->num_rows(), 2u) << "threads " << num_threads;
    ASSERT_EQ(result->num_columns(), 2u) << "threads " << num_threads;
    EXPECT_EQ(read_column<int32_t>(result->column(0), 2u, stream()), (std::vector<int32_t>{3, 4}))
      << "threads " << num_threads;
    EXPECT_EQ(read_column<int64_t>(result->column(1), 2u, stream()), (std::vector<int64_t>{30, 40}))
      << "threads " << num_threads;
  }
}

// The held row may arrive behind a position list when a filter produces it; the predicate must
// still read the right values.
TEST_F(DriverJoinTest, SingletonJoinReadsAFilteredRightRow)
{
  Catalog catalog   = make_catalog(/*distinct_right_keys=*/true);
  JoinInputs inputs = make_join_inputs();
  // Right rows are (2, 220, 1), (3, 330, 0), (4, 440, 1); only the middle one is disabled.
  std::shared_ptr<FilterNode> disabled_right = std::make_shared<FilterNode>(
    inputs.right,
    std::make_shared<BinaryExpression>(
      BinaryOperator::EQUAL,
      std::make_shared<ColumnRefExpression>(2u, DataType{DataType::INT32}),
      std::make_shared<LiteralExpression>(0)));
  std::shared_ptr<Expression const> above_threshold = std::make_shared<BinaryExpression>(
    BinaryOperator::GREATER,
    std::make_shared<ColumnRefExpression>(2u, DataType{DataType::INT32}, ExpressionInputSide::left),
    std::make_shared<ColumnRefExpression>(
      1u, DataType{DataType::INT32}, ExpressionInputSide::right));
  std::shared_ptr<SingletonJoinNode> join =
    std::make_shared<SingletonJoinNode>(inputs.left, disabled_right, above_threshold);
  SortNode const plan{join, {{.column_idx = 0}}};

  std::unique_ptr<Table> result = execute_sorted(plan, catalog);
  ASSERT_EQ(result->num_rows(), 1u);
  EXPECT_EQ(read_column<int32_t>(result->column(0), 1u, stream()), (std::vector<int32_t>{40}));
  EXPECT_EQ(read_column<int32_t>(result->column(2), 1u, stream()), (std::vector<int32_t>{400}));
}

TEST_F(DriverJoinTest, SingletonJoinRejectsARightInputWithMoreThanOneRow)
{
  Catalog catalog   = make_catalog(/*distinct_right_keys=*/true);
  JoinInputs inputs = make_join_inputs();
  // Two right rows are enabled, so the plan's singleton promise is broken at run time.
  std::shared_ptr<FilterNode> enabled_right = std::make_shared<FilterNode>(
    inputs.right,
    std::make_shared<BinaryExpression>(
      BinaryOperator::EQUAL,
      std::make_shared<ColumnRefExpression>(2u, DataType{DataType::INT32}),
      std::make_shared<LiteralExpression>(1)));
  std::shared_ptr<Expression const> above_threshold = std::make_shared<BinaryExpression>(
    BinaryOperator::GREATER,
    std::make_shared<ColumnRefExpression>(2u, DataType{DataType::INT32}, ExpressionInputSide::left),
    std::make_shared<ColumnRefExpression>(
      1u, DataType{DataType::INT32}, ExpressionInputSide::right));
  std::shared_ptr<SingletonJoinNode> join =
    std::make_shared<SingletonJoinNode>(inputs.left, enabled_right, above_threshold);
  SortNode const plan{join, {{.column_idx = 0}}};

  CompiledQuery query = compile_plan(plan, catalog);
  EXPECT_THROW((void)query.execute(catalog, stream(), mr()), LogicError);
}

TEST_F(DriverJoinTest, ReusesMaterializedCandidateRowsForGroupedMinAndFinalJoin)
{
  Catalog catalog;
  DataType const cost_type{DataType::DECIMAL64, /*scale=*/2};
  catalog.register_table("candidate_input",
                         {{"part_key", DataType{DataType::INT32}},
                          {"cost", cost_type},
                          {"label", DataType{DataType::STRING}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({1, 1, 2}, stream()));
    columns.push_back(make_decimal64_column({30, 20, 9}, 2, stream()));
    columns.push_back(
      make_string_column({"p1-high-long", "p1-min-long", "p2-high-long"}, stream(), mr()));
    catalog.append_partition("candidate_input", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({2, 3, 3}, stream()));
    columns.push_back(make_decimal64_column({5, 8, 8}, 2, stream()));
    columns.push_back(
      make_string_column({"p2-min-long", "p3-min-a-long", "p3-min-b-long"}, stream(), mr()));
    catalog.append_partition("candidate_input", dbcompiler::test::make_table(std::move(columns)));
  }

  std::shared_ptr<TableScanNode> scan = std::make_shared<TableScanNode>(
    "candidate_input", std::vector<std::string>{"part_key", "cost", "label"});
  std::shared_ptr<ReusableMaterializeNode> candidates =
    std::make_shared<ReusableMaterializeNode>(scan);
  std::shared_ptr<ColumnRefExpression> candidate_part =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  std::shared_ptr<ColumnRefExpression> candidate_cost =
    std::make_shared<ColumnRefExpression>(1u, cost_type);
  std::shared_ptr<AggregationNode> minimum_cost = std::make_shared<AggregationNode>(
    candidates,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{
      {candidate_cost, AggregationNode::AggregateFunction::MIN}},
    std::vector<std::shared_ptr<Expression const>>{candidate_part},
    AggregationNode::Tuning{});
  std::shared_ptr<ColumnRefExpression> minimum_part =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  std::shared_ptr<ColumnRefExpression> minimum_value =
    std::make_shared<ColumnRefExpression>(1u, cost_type);
  std::shared_ptr<InnerJoinNode> selected = std::make_shared<InnerJoinNode>(
    candidates,
    minimum_cost,
    std::vector<std::shared_ptr<Expression const>>{candidate_part, candidate_cost},
    std::vector<std::shared_ptr<Expression const>>{minimum_part, minimum_value},
    /*residual_predicate=*/nullptr,
    InnerJoinStrategy::distinct_right_keys);
  std::shared_ptr<ProjectNode> projected =
    std::make_shared<ProjectNode>(selected, std::vector<SizeType>{0u, 1u, 2u});
  SortNode const plan{projected, {{.column_idx = 0u}, {.column_idx = 2u}}};

  // The worker threads share the one reusable-materialize sink instance, so the multi-threaded run
  // also covers its concurrent chunk collection.
  for (SizeType const num_threads : {SizeType{1}, SizeType{4}}) {
    std::unique_ptr<Table> result = execute_sorted(plan, catalog, num_threads);
    ASSERT_EQ(result->num_rows(), 4u) << "threads " << num_threads;
    ASSERT_EQ(result->num_columns(), 3u) << "threads " << num_threads;
    EXPECT_EQ(read_column<int32_t>(result->column(0), 4u, stream()),
              (std::vector<int32_t>{1, 2, 3, 3}))
      << "threads " << num_threads;
    EXPECT_EQ(read_column<int64_t>(result->column(1), 4u, stream()),
              (std::vector<int64_t>{20, 5, 8, 8}))
      << "threads " << num_threads;
    EXPECT_TRUE(result->column(2)->owns_varlen()) << "threads " << num_threads;
    EXPECT_EQ(
      read_strings(result->column(2), 4u, stream(), mr()),
      (std::vector<std::string>{"p1-min-long", "p2-min-long", "p3-min-a-long", "p3-min-b-long"}))
      << "threads " << num_threads;
  }
}

TEST_F(DriverJoinTest, JoinNodesValidateLocally)
{
  JoinInputs inputs = make_join_inputs();
  std::vector<std::shared_ptr<Expression const>> const left_keys{inputs.left_key};
  std::vector<std::shared_ptr<Expression const>> const right_keys{inputs.right_key};
  EXPECT_THROW(AntiJoinNode(nullptr, inputs.right, left_keys, right_keys), LogicError);
  EXPECT_THROW(InnerJoinNode(inputs.left, nullptr, left_keys, right_keys), LogicError);
  EXPECT_THROW(InnerJoinNode(inputs.left, inputs.right, {}, {}), LogicError);
  EXPECT_THROW(InnerJoinNode(inputs.left, inputs.right, left_keys, {}), LogicError);
  EXPECT_THROW(
    InnerJoinNode(
      inputs.left, inputs.right, left_keys, right_keys, std::make_shared<LiteralExpression>(1)),
    LogicError);
}

}  // namespace
