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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/project.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::OperatorState;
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
