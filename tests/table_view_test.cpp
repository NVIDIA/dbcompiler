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
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::SizeType;
using dbcompiler::Table;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::make_pos_list;
using dbcompiler::test::read_int32_column;

class TableViewTest : public dbcompiler::test::TestWithRmm {};

TEST_F(TableViewTest, ColumnViewPreservesPositionList)
{
  std::vector<int32_t> data{10, 20, 30, 40, 50};
  auto pos_list = make_pos_list({4u, 2u, 0u}, stream(), mr());

  auto column = make_int32_column(data, stream());
  column->reindex(pos_list);

  auto view = column->view();

  ASSERT_EQ(view->num_rows(), 3u);
  EXPECT_EQ(view->data(), column->data());
  EXPECT_EQ(view->pos_list(), pos_list);
  EXPECT_FALSE(view->owns_data());
}

TEST_F(TableViewTest, RowSliceWithProjection)
{
  // Build a 3-column table: col0 = 0..9, col1 = 100..109, col2 = 1000..1009.
  std::vector<int32_t> col0(10);
  std::iota(col0.begin(), col0.end(), 0);
  std::vector<int64_t> col1(10);
  std::iota(col1.begin(), col1.end(), 100);
  std::vector<int32_t> col2(10);
  std::iota(col2.begin(), col2.end(), 1000);

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(col0, stream()));
  columns.push_back(make_int64_column(col1, stream()));
  columns.push_back(make_int32_column(col2, stream()));
  Table table(10u, std::move(columns));

  // Pick rows [3, 7) projected as {col2, col0}.
  auto view = table.view(3u, 7u, {2u, 0u});

  ASSERT_EQ(view->num_rows(), 4u);
  ASSERT_EQ(view->num_columns(), 2);
  EXPECT_EQ(view->column(0)->type(), DataType{DataType::INT32});
  EXPECT_EQ(view->column(1)->type(), DataType{DataType::INT32});

  // First view column is the source's col2, second is the source's col0.
  EXPECT_EQ(read_int32_column(view->column(0), 4, stream()),
            (std::vector<int32_t>{1003, 1004, 1005, 1006}));
  EXPECT_EQ(read_int32_column(view->column(1), 4, stream()), (std::vector<int32_t>{3, 4, 5, 6}));

  // Confirm the view borrows the source's data buffer (no allocation, no copy).
  auto const* source_col2_data = static_cast<int32_t const*>(table.column(2)->data());
  EXPECT_EQ(view->column(0)->data(), source_col2_data + 3);
}

TEST_F(TableViewTest, EmptySliceIsAllowed)
{
  std::vector<int32_t> data(5);
  std::iota(data.begin(), data.end(), 0);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(data, stream()));
  Table table(5u, std::move(columns));

  auto view = table.view(2u, 2u, {0u});
  ASSERT_NE(view, nullptr);
  EXPECT_EQ(view->num_rows(), 0u);
  ASSERT_EQ(view->num_columns(), 1);
}

TEST_F(TableViewTest, ProjectionOnlyViewPreservesPositionList)
{
  std::vector<int32_t> data{10, 20, 30, 40, 50};
  auto pos_list = make_pos_list({4u, 2u, 0u}, stream(), mr());

  std::vector<std::unique_ptr<Column>> columns;
  auto indexed_column = make_int32_column(data, stream());
  indexed_column->reindex(pos_list);
  columns.push_back(std::move(indexed_column));
  columns.push_back(make_int32_column({100, 200, 300}, stream()));
  Table table(3u, std::move(columns));

  auto view = table.view({1u, 0u});

  ASSERT_EQ(view->num_rows(), 3u);
  ASSERT_EQ(view->num_columns(), 2);
  EXPECT_EQ(view->column(0)->pos_list(), nullptr);
  EXPECT_EQ(view->column(1)->pos_list(), pos_list);
  EXPECT_EQ(view->column(1)->data(), table.column(0)->data());
}

TEST_F(TableViewTest, RejectsInvalidRange)
{
  std::vector<int32_t> data(5);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(data, stream()));
  Table table(5u, std::move(columns));

  EXPECT_THROW((void)table.view(3u, 2u, {0u}), dbcompiler::LogicError);  // start > end
  EXPECT_THROW((void)table.view(0u, 6u, {0u}), dbcompiler::LogicError);  // end > num_rows
}

TEST_F(TableViewTest, RejectsEmptyProjection)
{
  std::vector<int32_t> data(5);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(data, stream()));
  Table table(5u, std::move(columns));
  EXPECT_THROW((void)table.view(0u, 5u, {}), dbcompiler::LogicError);
  EXPECT_THROW((void)table.view({}), dbcompiler::LogicError);
}

TEST_F(TableViewTest, AllowsDuplicateProjection)
{
  std::vector<int32_t> data(5);
  std::iota(data.begin(), data.end(), 0);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(data, stream()));
  columns.push_back(make_int32_column(data, stream()));
  Table table(5u, std::move(columns));

  auto view = table.view(1u, 4u, {0u, 0u});
  ASSERT_EQ(view->num_rows(), 3u);
  ASSERT_EQ(view->num_columns(), 2);
  EXPECT_EQ(read_int32_column(view->column(0), 3u, stream()), (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(read_int32_column(view->column(1), 3u, stream()), (std::vector<int32_t>{1, 2, 3}));
}

TEST_F(TableViewTest, RejectsOutOfRangeProjection)
{
  std::vector<int32_t> data(5);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(data, stream()));
  Table table(5u, std::move(columns));
  EXPECT_THROW((void)table.view(0u, 5u, {1u}), dbcompiler::LogicError);
  EXPECT_THROW((void)table.view({1u}), dbcompiler::LogicError);
}

TEST_F(TableViewTest, RowSliceWithPositionListBorrowsSlicedPositionList)
{
  std::vector<int32_t> data(5);
  std::iota(data.begin(), data.end(), 0);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(data, stream()));
  Table table(5u, std::move(columns));

  std::vector<SizeType> pos_list_host{0u, 2u, 4u};
  auto pos_list = make_pos_list(pos_list_host, stream(), mr());
  table.column(0)->reindex(pos_list);

  auto view = table.view(1u, 3u, {0u});

  ASSERT_EQ(view->num_rows(), 2u);
  ASSERT_EQ(view->num_columns(), 1);
  ASSERT_NE(view->column(0)->pos_list(), nullptr);
  EXPECT_EQ(view->column(0)->data(), table.column(0)->data());
  EXPECT_EQ(view->column(0)->pos_list()->data(), pos_list->data() + 1);
  EXPECT_FALSE(view->column(0)->pos_list()->owns());

  view->column(0)->materialize(stream(), mr());
  EXPECT_EQ(read_int32_column(view->column(0), 2u, stream()), (std::vector<int32_t>{2, 4}));
}

}  // namespace
