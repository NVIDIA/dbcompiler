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

#include "compile_utilities.hpp"
#include "test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/project.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/project.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::ComputedColumnPlan;
using dbcompiler::MovedInputColumn;
using dbcompiler::OperatorState;
using dbcompiler::ProjectCodeContainer;
using dbcompiler::ProjectColumn;
using dbcompiler::ProjectOperator;
using dbcompiler::SizeType;
using dbcompiler::Table;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_pos_list;
using dbcompiler::test::read_int32_column;

class ProjectOperatorTest : public dbcompiler::test::TestWithRmm {
 protected:
  // Builds a 4-column int32 table whose column c holds values c*100 + row.
  std::unique_ptr<Table> make_four_column_table()
  {
    std::vector<std::unique_ptr<Column>> columns;
    for (int32_t col = 0; col < 4; ++col) {
      std::vector<int32_t> data(5);
      std::iota(data.begin(), data.end(), col * 100);
      columns.push_back(make_int32_column(data, stream()));
    }
    return std::make_unique<Table>(5u, std::move(columns));
  }
};

// Keeps the selected columns in the order given (so projection also reorders) and drops the rest.
TEST_F(ProjectOperatorTest, KeepsSelectedColumnsInIndexOrder)
{
  auto table = make_four_column_table();
  // Capture source buffers before the table is consumed to prove the projection is zero-copy.
  void const* col2_data = table->column(2)->data();
  void const* col0_data = table->column(0)->data();

  ProjectOperator op({2u, 0u});
  std::unique_ptr<Table> output;
  OperatorState const state = op.execute(std::move(table), output, stream(), mr());

  EXPECT_EQ(state, OperatorState::finished);
  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->num_columns(), 2);
  EXPECT_EQ(output->num_rows(), 5u);

  // Output column 0 is the source's col2, output column 1 is the source's col0.
  EXPECT_EQ(read_int32_column(output->column(0), 5u, stream()),
            (std::vector<int32_t>{200, 201, 202, 203, 204}));
  EXPECT_EQ(read_int32_column(output->column(1), 5u, stream()),
            (std::vector<int32_t>{0, 1, 2, 3, 4}));

  // The kept columns are moved, not copied: their device buffers are the original ones.
  EXPECT_EQ(output->column(0)->data(), col2_data);
  EXPECT_EQ(output->column(1)->data(), col0_data);
}

// A single-index projection keeps just that column.
TEST_F(ProjectOperatorTest, SingleColumnProjection)
{
  auto table = make_four_column_table();

  ProjectOperator op({3u});
  std::unique_ptr<Table> output;
  op.execute(std::move(table), output, stream(), mr());

  ASSERT_EQ(output->num_columns(), 1);
  EXPECT_EQ(read_int32_column(output->column(0), 5u, stream()),
            (std::vector<int32_t>{300, 301, 302, 303, 304}));
}

// A kept column's position list is carried through unchanged (no materialization / gather).
TEST_F(ProjectOperatorTest, PreservesPositionList)
{
  auto pos_list = make_pos_list({4u, 2u, 0u}, stream(), mr());

  std::vector<std::unique_ptr<Column>> columns;
  auto indexed_column = make_int32_column({10, 20, 30, 40, 50}, stream());
  indexed_column->reindex(pos_list);  // logical rows now {50, 30, 10}
  columns.push_back(std::move(indexed_column));
  columns.push_back(make_int32_column({100, 200, 300}, stream()));
  auto table = std::make_unique<Table>(3u, std::move(columns));

  ProjectOperator op({1u, 0u});
  std::unique_ptr<Table> output;
  op.execute(std::move(table), output, stream(), mr());

  ASSERT_EQ(output->num_columns(), 2);
  EXPECT_EQ(output->num_rows(), 3u);
  // Output column 0 was the dense second column; output column 1 keeps the same position list.
  EXPECT_EQ(output->column(0)->pos_list(), nullptr);
  EXPECT_EQ(output->column(1)->pos_list(), pos_list);
  EXPECT_EQ(read_int32_column(output->column(0), 3u, stream()),
            (std::vector<int32_t>{100, 200, 300}));
}

TEST_F(ProjectOperatorTest, InterleavesMovedAndComputedColumns)
{
  using namespace dbcompiler;

  auto table            = make_four_column_table();
  void const* col2_data = table->column(2)->data();
  void const* col0_data = table->column(0)->data();

  DataType const int32_type{DataType::INT32};
  auto col0 = std::make_shared<ColumnRefExpression>(0u, int32_type);
  auto col1 = std::make_shared<ColumnRefExpression>(1u, int32_type);
  auto sum  = std::make_shared<BinaryExpression>(BinaryOperator::ADD, col0, col1);
  std::vector<ColumnDescriptor> const input_columns = table->column_descriptors();
  ProjectCodeContainer code{emit_project_bitcode({sum}, input_columns)};
  dbcompiler::test::compile(code);

  std::vector<ProjectColumn> const output_columns{
    MovedInputColumn{2u},
    ComputedColumnPlan{int32_type, ComputedColumnPlan::Kind::fixed_width, std::nullopt},
    MovedInputColumn{0u},
  };
  ProjectOperator op{&code, output_columns};
  std::unique_ptr<Table> output;
  OperatorState const state = op.execute(std::move(table), output, stream(), mr());

  EXPECT_EQ(state, OperatorState::finished);
  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->num_columns(), 3u);
  EXPECT_EQ(read_int32_column(output->column(0), 5u, stream()),
            (std::vector<int32_t>{200, 201, 202, 203, 204}));
  EXPECT_EQ(read_int32_column(output->column(1), 5u, stream()),
            (std::vector<int32_t>{100, 102, 104, 106, 108}));
  EXPECT_EQ(read_int32_column(output->column(2), 5u, stream()),
            (std::vector<int32_t>{0, 1, 2, 3, 4}));
  EXPECT_EQ(output->column(0)->data(), col2_data);
  EXPECT_EQ(output->column(2)->data(), col0_data);
  EXPECT_NE(output->column(1)->data(), col0_data);
  EXPECT_NE(output->column(1)->data(), col2_data);
}

TEST_F(ProjectOperatorTest, ComputesFromPositionListBackedInput)
{
  using namespace dbcompiler;

  std::shared_ptr<PositionList> position_list = make_pos_list({4u, 2u, 0u}, stream(), mr());
  std::unique_ptr<Column> indexed_column      = make_int32_column({10, 20, 30, 40, 50}, stream());
  indexed_column->reindex(position_list);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(indexed_column));
  std::unique_ptr<Table> table = std::make_unique<Table>(3u, std::move(columns));

  DataType const int32_type{DataType::INT32};
  auto input_value = std::make_shared<ColumnRefExpression>(0u, int32_type);
  auto doubled_value =
    std::make_shared<BinaryExpression>(BinaryOperator::ADD, input_value, input_value);
  std::vector<ColumnDescriptor> const input_columns = table->column_descriptors();
  ProjectCodeContainer code{emit_project_bitcode({doubled_value}, input_columns)};
  dbcompiler::test::compile(code);

  std::vector<ProjectColumn> const output_columns{
    ComputedColumnPlan{int32_type, ComputedColumnPlan::Kind::fixed_width, std::nullopt}};
  ProjectOperator project{&code, output_columns};
  std::unique_ptr<Table> output;
  OperatorState const state = project.execute(std::move(table), output, stream(), mr());

  EXPECT_EQ(state, OperatorState::finished);
  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->num_columns(), 1u);
  EXPECT_EQ(read_int32_column(output->column(0), 3u, stream()),
            (std::vector<int32_t>{100, 60, 20}));
}

TEST_F(ProjectOperatorTest, TmaPreloadComputedExpressionAcrossMultipleTiles)
{
  using namespace dbcompiler;

  auto run = [&](std::vector<SizeType> preload_columns, SizeType tile_rows) {
    std::vector<int32_t> left_values(300);
    std::vector<int32_t> right_values(300);
    for (int32_t row_idx = 0; row_idx < 300; ++row_idx) {
      left_values[row_idx]  = row_idx;
      right_values[row_idx] = 1000 - 2 * row_idx;
    }
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column(left_values, stream()));
    columns.push_back(make_int32_column(right_values, stream()));
    std::unique_ptr<Table> table = std::make_unique<Table>(300u, std::move(columns));

    DataType const int32_type{DataType::INT32};
    auto left_value  = std::make_shared<ColumnRefExpression>(0u, int32_type);
    auto right_value = std::make_shared<ColumnRefExpression>(1u, int32_type);
    auto sum = std::make_shared<BinaryExpression>(BinaryOperator::ADD, left_value, right_value);
    std::vector<ColumnDescriptor> const input_columns = table->column_descriptors();
    ProjectCodeContainer code{emit_project_bitcode({sum}, input_columns, preload_columns)};
    dbcompiler::test::compile(code);

    std::vector<ProjectColumn> const output_columns{
      ComputedColumnPlan{int32_type, ComputedColumnPlan::Kind::fixed_width, std::nullopt}};
    ProjectOperator project{&code, output_columns, tile_rows};
    std::unique_ptr<Table> output;
    OperatorState const state = project.execute(std::move(table), output, stream(), mr());
    EXPECT_EQ(state, OperatorState::finished);
    return read_int32_column(output->column(0), output->num_rows(), stream());
  };

  auto const no_preload = run({}, dbcompiler::project_default_tma_preload_tile_rows);
  auto const preloaded  = run({0, 1}, 256);
  EXPECT_EQ(preloaded, no_preload);
  ASSERT_EQ(preloaded.size(), 300u);
  for (int32_t row_idx = 0; row_idx < 300; ++row_idx) {
    EXPECT_EQ(preloaded[row_idx], 1000 - row_idx);
  }
}

// An empty projection yields a zero-column table that still carries the input's row count.
TEST_F(ProjectOperatorTest, EmptyProjectionYieldsZeroColumnTable)
{
  auto table = make_four_column_table();

  ProjectOperator op({});
  std::unique_ptr<Table> output;
  OperatorState const state = op.execute(std::move(table), output, stream(), mr());

  EXPECT_EQ(state, OperatorState::finished);
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->num_columns(), 0);
  EXPECT_EQ(output->num_rows(), 5u);
}

// Duplicate (overlapping) indices are rejected at construction.
TEST_F(ProjectOperatorTest, RejectsDuplicateIndices)
{ EXPECT_THROW(ProjectOperator({0u, 1u, 0u}), dbcompiler::LogicError); }

// An index past the input's column count is rejected when the chunk is processed.
TEST_F(ProjectOperatorTest, RejectsOutOfRangeIndex)
{
  auto table = make_four_column_table();

  ProjectOperator op({4u});  // valid indices are 0..3
  std::unique_ptr<Table> output;
  EXPECT_THROW((void)op.execute(std::move(table), output, stream(), mr()), dbcompiler::LogicError);
}

}  // namespace
