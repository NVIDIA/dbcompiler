/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::PositionList;
using dbcompiler::SizeType;
using dbcompiler::Table;
using dbcompiler::test::make_for_bitpack_pos_list;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int32_column_with_validity;
using dbcompiler::test::make_int32_partition;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::make_string_column;
using dbcompiler::test::make_table;
using dbcompiler::test::read_int32_column;
using dbcompiler::test::read_strings;
using dbcompiler::test::read_validity;

class TableScanTest : public dbcompiler::test::TestWithRmm {};

TEST_F(TableScanTest, ScanSinglePartition)
{
  constexpr SizeType num_rows = 10'000;
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, num_rows, stream()));

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u});

  std::unique_ptr<Table> chunk;
  EXPECT_EQ(scan.execute(nullptr, chunk, stream(), mr()), dbcompiler::OperatorState::finished);
  ASSERT_NE(chunk, nullptr);
  EXPECT_EQ(chunk->num_rows(), num_rows);
  ASSERT_EQ(chunk->num_columns(), 1);

  auto host_data = read_int32_column(chunk->column(0), num_rows, stream());
  EXPECT_EQ(host_data.front(), 0);
  EXPECT_EQ(host_data.back(), static_cast<int32_t>(num_rows - 1));
}

TEST_F(TableScanTest, ScanEmitsOneChunkPerPartition)
{
  std::vector<SizeType> const partition_rows{500'000u, 300'000u, 700'000u};

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  SizeType value_start = 0;
  for (auto const rows : partition_rows) {
    catalog.append_partition("t", make_int32_partition(value_start, rows, stream()));
    value_start += rows;
  }

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u});

  SizeType value_origin    = 0;
  std::size_t expected_idx = 0;
  while (true) {
    std::unique_ptr<Table> chunk;
    auto const state = scan.execute(nullptr, chunk, stream(), mr());
    if (chunk == nullptr) {
      // Exhausted: must have walked through every partition.
      EXPECT_EQ(expected_idx, partition_rows.size());
      EXPECT_EQ(state, dbcompiler::OperatorState::finished);
      break;
    }
    ASSERT_LT(expected_idx, partition_rows.size());
    SizeType const num_rows = partition_rows[expected_idx];
    EXPECT_EQ(chunk->num_rows(), num_rows);

    auto const host_data = read_int32_column(chunk->column(0), num_rows, stream());
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      ASSERT_EQ(host_data[row_idx], static_cast<int32_t>(value_origin + row_idx));
    }
    value_origin += num_rows;

    ++expected_idx;
    if (expected_idx == partition_rows.size()) {
      EXPECT_EQ(state, dbcompiler::OperatorState::finished);
    } else {
      EXPECT_EQ(state, dbcompiler::OperatorState::has_more_output);
    }
  }
}

TEST_F(TableScanTest, ScanConcurrent)
{
  constexpr SizeType partition_rows = 65'536;
  constexpr SizeType num_partitions = 16;
  constexpr SizeType num_threads    = 4;

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  for (SizeType partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    catalog.append_partition(
      "t", make_int32_partition(partition_idx * partition_rows, partition_rows, stream()));
  }

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u});

  std::mutex claimed_lock;
  std::set<SizeType> claimed_partitions;
  std::atomic<SizeType> total_rows{0};

  auto worker = [&]() {
    while (true) {
      std::unique_ptr<Table> chunk;
      auto const state = scan.execute(nullptr, chunk, this->stream(), this->mr());
      if (chunk == nullptr) {
        EXPECT_EQ(state, dbcompiler::OperatorState::finished);
        break;
      }

      total_rows.fetch_add(chunk->num_rows(), std::memory_order_relaxed);

      // Identify which partition this chunk came from by its first value.
      auto host_data = read_int32_column(chunk->column(0), chunk->num_rows(), this->stream());
      auto const partition_idx = static_cast<SizeType>(host_data.front()) / partition_rows;

      std::lock_guard<std::mutex> guard{claimed_lock};
      auto const inserted = claimed_partitions.emplace(partition_idx).second;
      EXPECT_TRUE(inserted) << "Partition " << partition_idx << " claimed twice";
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (SizeType thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
    threads.emplace_back(worker);
  }
  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(claimed_partitions.size(), static_cast<std::size_t>(num_partitions));
  EXPECT_EQ(total_rows.load(), num_partitions * partition_rows);
}

TEST_F(TableScanTest, ScanProjectionReordersColumns)
{
  constexpr SizeType num_rows = 1'000;
  std::vector<int32_t> col0(num_rows);
  std::iota(col0.begin(), col0.end(), 0);
  std::vector<int64_t> col1(num_rows);
  std::iota(col1.begin(), col1.end(), 1'000'000);
  std::vector<int32_t> col2(num_rows);
  std::iota(col2.begin(), col2.end(), 2'000'000);

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(col0, stream()));
  columns.push_back(make_int64_column(col1, stream()));
  columns.push_back(make_int32_column(col2, stream()));
  auto partition = std::make_unique<Table>(num_rows, std::move(columns));

  dbcompiler::Catalog catalog;
  catalog.register_table("t",
                         {{"a", DataType{DataType::INT32}},
                          {"b", DataType{DataType::INT64}},
                          {"c", DataType{DataType::INT32}}});
  catalog.append_partition("t", std::move(partition));

  dbcompiler::TableScanOperator scan(&catalog, "t", {2u, 0u, 2u});

  std::unique_ptr<Table> chunk;
  scan.execute(nullptr, chunk, stream(), mr());
  ASSERT_NE(chunk, nullptr);
  ASSERT_EQ(chunk->num_columns(), 3);
  EXPECT_EQ(chunk->column(0)->type(), DataType{DataType::INT32});
  EXPECT_EQ(chunk->column(1)->type(), DataType{DataType::INT32});
  EXPECT_EQ(chunk->column(2)->type(), DataType{DataType::INT32});

  auto host_first  = read_int32_column(chunk->column(0), num_rows, stream());
  auto host_second = read_int32_column(chunk->column(1), num_rows, stream());
  auto host_third  = read_int32_column(chunk->column(2), num_rows, stream());
  EXPECT_EQ(host_first.front(), 2'000'000);
  EXPECT_EQ(host_second.front(), 0);
  EXPECT_EQ(host_third.front(), 2'000'000);
}

TEST_F(TableScanTest, ScanNullableColumnEmitsValidityPerPartition)
{
  constexpr SizeType partition_rows = 400;
  constexpr SizeType num_partitions = 2;

  std::vector<int32_t> data(num_partitions * partition_rows);
  std::iota(data.begin(), data.end(), 0);
  std::vector<uint8_t> validity(num_partitions * partition_rows, 1);
  for (SizeType row_idx = 1; row_idx < num_partitions * partition_rows; row_idx += 3) {
    validity[row_idx] = 0;
    data[row_idx]     = dbcompiler::int32_null_sentinel;
  }

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32, /*nullable=*/true}}});
  for (SizeType partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    auto const row_begin = partition_idx * partition_rows;
    std::vector<int32_t> const partition_data(data.begin() + row_begin,
                                              data.begin() + row_begin + partition_rows);
    std::vector<uint8_t> const partition_validity(validity.begin() + row_begin,
                                                  validity.begin() + row_begin + partition_rows);
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(
      make_int32_column_with_validity(partition_data, partition_validity, stream()));
    catalog.append_partition("t", std::make_unique<Table>(partition_rows, std::move(columns)));
  }

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u});

  SizeType cursor = 0;
  while (true) {
    std::unique_ptr<Table> chunk;
    auto const state = scan.execute(nullptr, chunk, stream(), mr());
    if (chunk == nullptr) {
      EXPECT_EQ(state, dbcompiler::OperatorState::finished);
      EXPECT_EQ(cursor, num_partitions * partition_rows);
      break;
    }
    auto const num_rows_chunk = chunk->num_rows();
    auto const host_data      = read_int32_column(chunk->column(0), num_rows_chunk, stream());
    auto const host_validity  = read_validity(chunk->column(0), num_rows_chunk, stream());
    ASSERT_EQ(host_data.size(), num_rows_chunk);
    ASSERT_EQ(host_validity.size(), num_rows_chunk);
    for (SizeType row_idx = 0; row_idx < num_rows_chunk; ++row_idx) {
      ASSERT_EQ(host_data[row_idx], data[cursor + row_idx]);
      ASSERT_EQ(host_validity[row_idx], validity[cursor + row_idx]);
    }
    cursor += num_rows_chunk;
  }
}

TEST_F(TableScanTest, ScanRegisteredEmptyTableReturnsFinishedImmediately)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  dbcompiler::TableScanOperator scan(&catalog, "t", {0u});

  std::unique_ptr<Table> chunk;
  EXPECT_EQ(scan.execute(nullptr, chunk, stream(), mr()), dbcompiler::OperatorState::finished);
  EXPECT_EQ(chunk, nullptr);
}

TEST_F(TableScanTest, ScanPostExhaustionReturnsFinished)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, 10, stream()));
  dbcompiler::TableScanOperator scan(&catalog, "t", {0u});

  std::unique_ptr<Table> chunk;
  EXPECT_EQ(scan.execute(nullptr, chunk, stream(), mr()), dbcompiler::OperatorState::finished);
  ASSERT_NE(chunk, nullptr);

  chunk.reset();
  EXPECT_EQ(scan.execute(nullptr, chunk, stream(), mr()), dbcompiler::OperatorState::finished);
  EXPECT_EQ(chunk, nullptr);

  EXPECT_EQ(scan.execute(nullptr, chunk, stream(), mr()), dbcompiler::OperatorState::finished);
  EXPECT_EQ(chunk, nullptr);
}

TEST_F(TableScanTest, ScanConstructionRejectsBadInputs)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, 4, stream()));

  EXPECT_THROW(dbcompiler::TableScanOperator(&catalog, "missing", {0u}), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::TableScanOperator(&catalog, "t", {}), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::TableScanOperator(&catalog, "t", {1u}), dbcompiler::LogicError);
}

TEST_F(TableScanTest, ScanRejectsNonNullInput)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, 4, stream()));
  dbcompiler::TableScanOperator scan(&catalog, "t", {0u});

  std::unique_ptr<Table> chunk;
  EXPECT_THROW(scan.execute(make_int32_partition(0, 4, stream()), chunk, stream(), mr()),
               dbcompiler::LogicError);
}

// Later queries are compiled against the catalog's encoding, so decoding a scanned position list
// must leave the catalog's list compressed. Columns that shared the list share its view, so the
// one decode serves both of them.
TEST_F(TableScanTest, DecodingScannedPositionListLeavesCatalogEncoded)
{
  std::vector<std::string> const dictionary{"short", "a string longer than the inline limit", ""};
  std::vector<SizeType> const codes{1u, 0u, 2u, 1u, 1u, 0u, 2u, 0u};
  std::vector<std::string> expected_names;
  std::vector<int32_t> expected_ids;
  for (SizeType const code : codes) {
    expected_names.push_back(dictionary[code]);
    expected_ids.push_back(10 * static_cast<int32_t>(code));
  }

  std::shared_ptr<PositionList> const stored_codes =
    make_for_bitpack_pos_list(codes, stream(), mr());
  std::unique_ptr<Column> names = make_string_column(dictionary, stream(), mr());
  names->reindex(stored_codes);
  std::unique_ptr<Column> ids = make_int32_column({0, 10, 20}, stream());
  ids->reindex(stored_codes);

  dbcompiler::Catalog catalog;
  catalog.register_table("t",
                         {{"name", DataType{DataType::STRING}, names->encoding()},
                          {"id", DataType{DataType::INT32}, ids->encoding()}});
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(names));
  columns.push_back(std::move(ids));
  catalog.append_partition("t", make_table(std::move(columns)));
  Table const& stored            = *catalog.get_partitions("t")[0];
  std::size_t const stored_bytes = stored_codes->byte_size();

  for (int scan_idx = 0; scan_idx < 2; ++scan_idx) {
    SCOPED_TRACE(scan_idx);
    dbcompiler::TableScanOperator scan(&catalog, "t", {0u, 1u});
    std::unique_ptr<Table> chunk;
    ASSERT_EQ(scan.execute(nullptr, chunk, stream(), mr()), dbcompiler::OperatorState::finished);
    ASSERT_NE(chunk, nullptr);

    std::shared_ptr<PositionList> const scanned_codes = chunk->column(0)->pos_list();
    ASSERT_NE(scanned_codes, nullptr);
    EXPECT_NE(scanned_codes, stored_codes);
    EXPECT_EQ(chunk->column(1)->pos_list(), scanned_codes);
    EXPECT_EQ(scanned_codes->raw_data(), stored_codes->raw_data());
    ASSERT_TRUE(scanned_codes->is_compressed());

    chunk->column(0)->gather_varlen(stream(), mr());
    EXPECT_FALSE(scanned_codes->is_compressed());
    EXPECT_EQ(chunk->column(1)->pos_list(), scanned_codes);
    chunk->column(1)->materialize(stream(),
                                  mr(),
                                  dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                    dbcompiler::RowLayout::dense});
    EXPECT_EQ(read_strings(chunk->column(0), chunk->num_rows(), stream(), mr()), expected_names);
    EXPECT_EQ(read_int32_column(chunk->column(1), chunk->num_rows(), stream()), expected_ids);

    for (SizeType column_idx = 0; column_idx < stored.num_columns(); ++column_idx) {
      EXPECT_EQ(stored.column(column_idx)->pos_list(), stored_codes);
      EXPECT_EQ(stored.column(column_idx)->encoding(),
                catalog.get_schema("t")[column_idx].encoding);
    }
    EXPECT_TRUE(stored_codes->is_compressed());
    EXPECT_EQ(stored_codes->byte_size(), stored_bytes);
  }
}

}  // namespace
