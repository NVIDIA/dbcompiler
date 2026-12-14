/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace {

using dbcompiler::AccessClass;
using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::PositionList;
using dbcompiler::SizeType;
using dbcompiler::Table;
using dbcompiler::test::make_dict_delta_bitpack_int32_column;
using dbcompiler::test::make_dict_for_bitpack_int32_column;
using dbcompiler::test::make_for_bitpack_pos_list;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::make_pos_list;
using dbcompiler::test::read_int32_column;

class TableViewTest : public dbcompiler::test::TestWithRmm {};

// Dense pointer and slicing paths reject compressed position lists, while materialize and compose
// read the codes where they lie.

TEST_F(TableViewTest, CompressedPositionListAllowsWholePartitionView)
{
  auto column = make_dict_for_bitpack_int32_column(
    {5, 6, 7, 8}, {0u, 1u, 2u, 3u, 0u, 1u, 2u, 3u}, stream(), mr());
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(column));
  Table table(8u, std::move(columns));

  // A whole-partition view shares the blob through unchanged.
  std::unique_ptr<Table> whole = table.view(0u, 8u, {0u});
  ASSERT_EQ(whole->num_rows(), 8u);
  ASSERT_NE(whole->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(whole->column(0)->pos_list()->is_compressed());
}

TEST_F(TableViewTest, CompressedPositionListRejectsDenseIndices)
{
  auto column = make_dict_for_bitpack_int32_column({5, 6, 7, 8}, {0u, 1u, 2u, 3u}, stream(), mr());

  ASSERT_NE(column->pos_list(), nullptr);
  EXPECT_TRUE(column->pos_list()->is_compressed());
  EXPECT_NE(column->pos_list()->raw_data(), nullptr);
  EXPECT_THROW((void)column->pos_list()->indices(), dbcompiler::LogicError);
}

TEST_F(TableViewTest, CompressedPositionListRejectsRowSlice)
{
  auto column = make_dict_for_bitpack_int32_column(
    {5, 6, 7, 8}, {0u, 1u, 2u, 3u, 0u, 1u, 2u, 3u}, stream(), mr());
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(column));
  Table table(8u, std::move(columns));

  EXPECT_THROW((void)table.view(0u, 4u, {0u}), dbcompiler::NotImplementedError);
}

TEST_F(TableViewTest, CompressedPositionListMaterializeDecodes)
{
  // Dictionary {10, 20, 30, 40} indexed by FOR-bitpacked codes (2-bit). materialize must decode
  // each code and gather its dictionary value, leaving a plain position-list-free column.
  auto column = make_dict_for_bitpack_int32_column(
    {10, 20, 30, 40}, {0u, 1u, 2u, 3u, 3u, 2u, 1u, 0u}, stream(), mr());
  ASSERT_NE(column->pos_list(), nullptr);
  ASSERT_TRUE(column->pos_list()->is_compressed());

  column->materialize(stream(),
                      mr(),
                      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                        dbcompiler::RowLayout::dense});

  EXPECT_EQ(column->pos_list(), nullptr);
  EXPECT_EQ(read_int32_column(column.get(), 8u, stream()),
            (std::vector<int32_t>{10, 20, 30, 40, 40, 30, 20, 10}));
}

TEST_F(TableViewTest, CompressedPositionListMaterializeConstantCodes)
{
  // All codes equal -> bit_width 0 in the FOR-bitpack blob (no packed words). Decode must still
  // return the single referenced dictionary entry for every row.
  auto column = make_dict_for_bitpack_int32_column({7, 8, 9}, {2u, 2u, 2u, 2u}, stream(), mr());

  column->materialize(stream(),
                      mr(),
                      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                        dbcompiler::RowLayout::dense});

  EXPECT_EQ(column->pos_list(), nullptr);
  EXPECT_EQ(read_int32_column(column.get(), 4u, stream()), (std::vector<int32_t>{9, 9, 9, 9}));
}

TEST_F(TableViewTest, ComposingFoldsCompressedCodesIntoADenseList)
{
  // FOR codes are unpacked during the gather and delta codes are restored before it, so either
  // way the fold leaves one dense list over the untouched dictionary.
  using MakeDictColumn = std::unique_ptr<Column> (*)(std::vector<int32_t> const&,
                                                     std::vector<SizeType> const&,
                                                     cuda::stream_ref,
                                                     rmm::device_async_resource_ref);
  for (MakeDictColumn const make_dict_column :
       {&make_dict_for_bitpack_int32_column, &make_dict_delta_bitpack_int32_column}) {
    std::unique_ptr<Column> column =
      make_dict_column({5, 6, 7, 8}, {0u, 1u, 2u, 3u}, stream(), mr());
    void const* const dictionary = column->data();
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(std::move(column));
    auto table = std::make_unique<Table>(4u, std::move(columns));

    std::unique_ptr<Table> composed = dbcompiler::compose_table_pos_list(
      std::move(table), make_pos_list({3u, 1u}, stream(), mr()), stream(), mr());

    ASSERT_EQ(composed->num_rows(), 2u);
    EXPECT_EQ(composed->column(0)->data(), dictionary);
    ASSERT_NE(composed->column(0)->pos_list(), nullptr);
    EXPECT_FALSE(composed->column(0)->pos_list()->is_compressed());

    composed->column(0)->materialize(
      stream(),
      mr(),
      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                        dbcompiler::RowLayout::dense});
    EXPECT_EQ(read_int32_column(composed->column(0), 2u, stream()), (std::vector<int32_t>{8, 6}));
  }
}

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
  ASSERT_NE(view->column(1)->pos_list(), nullptr);
  EXPECT_EQ(view->column(1)->pos_list()->raw_data(), pos_list->raw_data());
  EXPECT_EQ(view->column(1)->data(), table.column(0)->data());
}

// Every whole-table view borrows position lists through descriptors of its own, so decoding one
// leaves the source compressed. Columns that shared a list share one descriptor in the view.
TEST_F(TableViewTest, DecodingViewedPositionListLeavesSourceEncoded)
{
  std::vector<SizeType> const codes{0u, 1u, 2u, 3u, 3u, 2u, 1u, 0u};
  std::shared_ptr<PositionList> const source_codes =
    make_for_bitpack_pos_list(codes, stream(), mr());
  std::vector<std::unique_ptr<Column>> columns;
  for (std::vector<int32_t> const& dictionary :
       {std::vector<int32_t>{10, 20, 30, 40}, std::vector<int32_t>{5, 6, 7, 8}}) {
    columns.push_back(make_int32_column(dictionary, stream()));
    columns.back()->reindex(source_codes);
  }
  Table table(8u, std::move(columns));
  std::size_t const source_bytes = source_codes->byte_size();

  for (int variant_idx = 0; variant_idx < 3; ++variant_idx) {
    SCOPED_TRACE(variant_idx);
    std::unique_ptr<Table> view = variant_idx == 0   ? table.view()
                                  : variant_idx == 1 ? table.view({1u, 0u})
                                                     : table.view(0u, 8u, {0u, 1u});
    std::shared_ptr<PositionList> const view_codes = view->column(0)->pos_list();
    ASSERT_NE(view_codes, nullptr);
    EXPECT_NE(view_codes, source_codes);
    EXPECT_EQ(view->column(1)->pos_list(), view_codes);
    EXPECT_EQ(view_codes->raw_data(), source_codes->raw_data());

    view_codes->decode_indices(stream(), mr());
    EXPECT_FALSE(view_codes->is_compressed());
    EXPECT_TRUE(source_codes->is_compressed());
    EXPECT_EQ(source_codes->byte_size(), source_bytes);
    for (SizeType column_idx = 0; column_idx < table.num_columns(); ++column_idx) {
      EXPECT_EQ(table.column(column_idx)->pos_list(), source_codes);
    }
  }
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
  EXPECT_EQ(view->column(0)->pos_list()->indices(), pos_list->indices() + 1);
  EXPECT_FALSE(view->column(0)->pos_list()->owns());

  view->column(0)->materialize(stream(),
                               mr(),
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense});
  EXPECT_EQ(read_int32_column(view->column(0), 2u, stream()), (std::vector<int32_t>{2, 4}));
}

TEST_F(TableViewTest, RowSliceWithMisalignedPositionListRejectsPreloadLayout)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column({10, 20, 30, 40, 50}, stream()));
  Table table(5u, std::move(columns));

  std::shared_ptr<dbcompiler::PositionList> const pos_list =
    make_pos_list({0u, 1u, 2u, 3u, 4u}, stream(), mr());
  table.column(0)->reindex(pos_list);

  // SizeType is four bytes, so slicing from row 1 moves the otherwise aligned position-list base
  // four bytes forward and violates cp.async.bulk's 16-byte source-alignment requirement.
  std::unique_ptr<Table> view = table.view(1u, 5u, {0u});

  EXPECT_THROW((void)view->column_layout({0u}, 128u, stream()), dbcompiler::LogicError);
}

// Columns that alias one position list (the standard shape after a filter) must share one staged
// slice: the aliasing slot carries the owning slot's offset tagged with column_layout_alias_flag
// and the tile reserves that slice once. A column carrying a different position list still gets
// its own slice.
TEST_F(TableViewTest, PreloadLayoutSharesStagedSliceAcrossPositionListAliases)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column({10, 20, 30, 40, 50}, stream()));
  columns.push_back(make_int32_column({1, 2, 3, 4, 5}, stream()));
  columns.push_back(make_int32_column({7, 8, 9, 10, 11}, stream()));

  std::shared_ptr<dbcompiler::PositionList> const shared_pos_list =
    make_pos_list({0u, 2u, 4u, 1u, 3u, 0u, 2u, 4u}, stream(), mr());
  std::shared_ptr<dbcompiler::PositionList> const other_pos_list =
    make_pos_list({1u, 3u, 0u, 2u, 4u, 1u, 3u, 0u}, stream(), mr());
  columns[0]->reindex(shared_pos_list);
  columns[1]->reindex(shared_pos_list);
  columns[2]->reindex(other_pos_list);
  Table table(8u, std::move(columns));

  dbcompiler::ColumnLayoutResult const layout = table.column_layout({0u, 1u, 2u}, 128u, stream());

  // Three dict columns: each owns a value slot then a position-list slot, so the lists are at
  // slots 1, 3, and 5.
  unsigned int const col0_offset = layout.cols.shared_offset[1];
  unsigned int const col1_offset = layout.cols.shared_offset[3];
  unsigned int const col2_offset = layout.cols.shared_offset[5];
  // Columns 0 and 2 own their slices, so their offsets are plain (alias flag clear) and distinct.
  // Column 1 aliases column 0's buffer: it carries column 0's offset tagged with the alias flag,
  // which tells stage_tile to skip the copy.
  EXPECT_EQ(col0_offset & dbcompiler::column_layout_alias_flag, 0u);
  EXPECT_EQ(col2_offset & dbcompiler::column_layout_alias_flag, 0u);
  EXPECT_NE(col2_offset, col0_offset);
  EXPECT_EQ(col1_offset, col0_offset | dbcompiler::column_layout_alias_flag);

  // One reservation per unique staged buffer: 128 rows * 4B = 512B (16B-aligned already) plus the
  // 16B word-load slack, for two unique position lists.
  EXPECT_EQ(layout.tile_buffer_bytes, 2 * (512u + 16u));
}

}  // namespace
