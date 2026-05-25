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
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::SizeType;
using dbcompiler::Table;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int32_column_with_validity;
using dbcompiler::test::make_int32_partition;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::read_int32_column;
using dbcompiler::test::read_validity;

class TableScanTest : public dbcompiler::test::TestWithRmm {};

TEST_F(TableScanTest, ScanSinglePartitionSingleChunk)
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

TEST_F(TableScanTest, ScanSinglePartitionMultiChunk)
{
  constexpr SizeType num_rows   = 1'000'000;
  constexpr SizeType chunk_size = 256 * 1024;
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, num_rows, stream()));

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u}, chunk_size);

  std::vector<int32_t> all_data;
  all_data.reserve(num_rows);
  dbcompiler::OperatorState state = dbcompiler::OperatorState::has_more_output;
  int has_more_count              = 0;
  int finished_count              = 0;
  while (true) {
    std::unique_ptr<Table> chunk;
    state = scan.execute(nullptr, chunk, stream(), mr());
    if (chunk == nullptr) { break; }
    auto rows = read_int32_column(chunk->column(0), chunk->num_rows(), stream());
    all_data.insert(all_data.end(), rows.begin(), rows.end());
    if (state == dbcompiler::OperatorState::has_more_output) {
      ++has_more_count;
    } else {
      ++finished_count;
      break;
    }
  }
  EXPECT_EQ(has_more_count, 3);
  EXPECT_EQ(finished_count, 1);
  EXPECT_EQ(all_data.size(), num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    ASSERT_EQ(all_data[row_idx], static_cast<int32_t>(row_idx));
  }
}

TEST_F(TableScanTest, ScanMultiPartitionRespectsBoundaries)
{
  constexpr SizeType chunk_size = 256 * 1024;
  std::vector<SizeType> const partition_rows{500'000u, 300'000u, 700'000u};

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  SizeType value_start = 0;
  for (auto const rows : partition_rows) {
    catalog.append_partition("t", make_int32_partition(value_start, rows, stream()));
    value_start += rows;
  }

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u}, chunk_size);

  // Expected chunks (partition_idx, row_start, num_rows):
  std::vector<std::tuple<SizeType, SizeType, SizeType>> expected = {
    {0u, 0u, 256u * 1024u},
    {0u, 256u * 1024u, 500'000u - 256u * 1024u},
    {1u, 0u, 256u * 1024u},
    {1u, 256u * 1024u, 300'000u - 256u * 1024u},
    {2u, 0u, 256u * 1024u},
    {2u, 256u * 1024u, 256u * 1024u},
    {2u, 512u * 1024u, 700'000u - 512u * 1024u},
  };

  SizeType global_offset_per_partition[3]{0u, 500'000u, 800'000u};

  std::size_t expected_idx = 0;
  while (true) {
    std::unique_ptr<Table> chunk;
    auto const state = scan.execute(nullptr, chunk, stream(), mr());
    if (chunk == nullptr) {
      // Exhausted: must have walked through every expected chunk.
      EXPECT_EQ(expected_idx, expected.size());
      EXPECT_EQ(state, dbcompiler::OperatorState::finished);
      break;
    }
    ASSERT_LT(expected_idx, expected.size());
    auto const [partition_idx, row_start, num_rows] = expected[expected_idx];
    EXPECT_EQ(chunk->num_rows(), num_rows);

    auto const host_data    = read_int32_column(chunk->column(0), num_rows, stream());
    auto const value_origin = global_offset_per_partition[partition_idx] + row_start;
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      ASSERT_EQ(host_data[row_idx], static_cast<int32_t>(value_origin + row_idx));
    }

    ++expected_idx;
    if (expected_idx == expected.size()) {
      EXPECT_EQ(state, dbcompiler::OperatorState::finished);
    } else {
      EXPECT_EQ(state, dbcompiler::OperatorState::has_more_output);
    }
  }
}

TEST_F(TableScanTest, ScanPartitionSmallerThanChunkSize)
{
  constexpr SizeType partition_rows = 100'000;
  constexpr SizeType chunk_size     = 256 * 1024;

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, partition_rows, stream()));

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u}, chunk_size);

  std::unique_ptr<Table> chunk;
  auto const state = scan.execute(nullptr, chunk, stream(), mr());
  EXPECT_EQ(state, dbcompiler::OperatorState::finished);
  ASSERT_NE(chunk, nullptr);
  EXPECT_EQ(chunk->num_rows(), partition_rows);
}

TEST_F(TableScanTest, ScanConcurrent)
{
  constexpr SizeType partition_rows = 250'000;
  constexpr SizeType num_partitions = 4;
  constexpr SizeType chunk_size     = 64 * 1024;
  // 250'000 / 65'536 -> 4 chunks per partition * 4 partitions = 16 chunks total.
  constexpr SizeType expected_chunks_per_partition = 4;

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  for (SizeType partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    catalog.append_partition(
      "t", make_int32_partition(partition_idx * partition_rows, partition_rows, stream()));
  }

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u}, chunk_size);

  std::mutex claimed_lock;
  std::set<std::pair<SizeType, SizeType>> claimed_descriptors;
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

      // Identify which partition and row_start this chunk came from by its first value.
      auto host_data = read_int32_column(chunk->column(0), chunk->num_rows(), this->stream());
      auto const first_value   = static_cast<SizeType>(host_data.front());
      auto const partition_idx = first_value / partition_rows;
      auto const row_start     = first_value - partition_idx * partition_rows;

      std::lock_guard<std::mutex> guard{claimed_lock};
      auto const inserted = claimed_descriptors.emplace(partition_idx, row_start).second;
      EXPECT_TRUE(inserted) << "Descriptor (" << partition_idx << ", " << row_start
                            << ") claimed twice";
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(num_partitions);
  for (SizeType thread_idx = 0; thread_idx < num_partitions; ++thread_idx) {
    threads.emplace_back(worker);
  }
  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(claimed_descriptors.size(),
            static_cast<std::size_t>(num_partitions * expected_chunks_per_partition));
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

TEST_F(TableScanTest, ScanNullableColumnSlicesValidity)
{
  constexpr SizeType num_rows   = 800;
  constexpr SizeType chunk_size = 256;

  std::vector<int32_t> data(num_rows);
  std::iota(data.begin(), data.end(), 0);
  std::vector<uint8_t> validity(num_rows, 1);
  for (SizeType row_idx = 1; row_idx < num_rows; row_idx += 3) {
    validity[row_idx] = 0;
    data[row_idx]     = dbcompiler::int32_null_sentinel;
  }

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column_with_validity(data, validity, stream()));
  auto partition = std::make_unique<Table>(num_rows, std::move(columns));

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32, /*nullable=*/true}}});
  catalog.append_partition("t", std::move(partition));

  dbcompiler::TableScanOperator scan(&catalog, "t", {0u}, chunk_size);

  SizeType cursor = 0;
  while (true) {
    std::unique_ptr<Table> chunk;
    auto const state = scan.execute(nullptr, chunk, stream(), mr());
    if (chunk == nullptr) {
      EXPECT_EQ(state, dbcompiler::OperatorState::finished);
      EXPECT_EQ(cursor, num_rows);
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
  EXPECT_THROW(dbcompiler::TableScanOperator(&catalog, "t", {0u}, 0u), dbcompiler::LogicError);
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

}  // namespace
