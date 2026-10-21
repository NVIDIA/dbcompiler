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
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <rmm/device_buffer.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace {

using dbcompiler::CatalogColumnSchema;
using dbcompiler::CatalogTableStorageStats;
using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::Table;
using dbcompiler::test::make_int32_partition;
using dbcompiler::test::read_int32_column;

class CatalogTest : public dbcompiler::test::TestWithRmm {
 protected:
  std::unique_ptr<Column> dict_column()
  {
    return dbcompiler::test::make_dict_int32_column(
      {10, 20}, {0, 1, 1, 0}, /*bitpack_codes=*/true, stream(), mr());
  }

  static std::unique_ptr<Table> make_partition(std::unique_ptr<Column> column)
  {
    dbcompiler::SizeType const num_rows = column->num_rows();
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(std::move(column));
    return std::make_unique<Table>(num_rows, std::move(columns));
  }
};

TEST_F(CatalogTest, RegisterWithoutAppendHasEmptyPartitions)
{
  dbcompiler::Catalog catalog;
  std::vector<CatalogColumnSchema> schema{{"a", DataType{DataType::INT32}},
                                          {"b", DataType{DataType::INT64}}};
  catalog.register_table("t", schema);

  EXPECT_TRUE(catalog.has_table("t"));
  EXPECT_EQ(catalog.num_rows("t"), 0u);
  EXPECT_TRUE(catalog.get_partitions("t").empty());

  auto const& read_schema = catalog.get_schema("t");
  ASSERT_EQ(read_schema.size(), 2u);
  EXPECT_EQ(read_schema[0].name, "a");
  EXPECT_EQ(read_schema[0].type, DataType{DataType::INT32});
  EXPECT_EQ(read_schema[1].name, "b");
  EXPECT_EQ(read_schema[1].type, DataType{DataType::INT64});

  CatalogTableStorageStats const stats = catalog.storage_stats("t");
  EXPECT_EQ(stats.num_rows, 0u);
  EXPECT_EQ(stats.num_partitions, 0u);
  ASSERT_EQ(stats.columns.size(), 2u);
  EXPECT_EQ(stats.columns[0].total_bytes(), 0u);
  EXPECT_EQ(stats.columns[1].total_bytes(), 0u);
}

TEST_F(CatalogTest, AppendSinglePartition)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, 10, stream()));

  EXPECT_EQ(catalog.num_rows("t"), 10u);
  ASSERT_EQ(catalog.get_partitions("t").size(), 1u);
  EXPECT_EQ(catalog.get_partitions("t")[0]->num_rows(), 10u);
}

TEST_F(CatalogTest, AppendMultiplePartitionsPreservesOrder)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, 5, stream()));
  catalog.append_partition("t", make_int32_partition(100, 7, stream()));
  catalog.append_partition("t", make_int32_partition(1000, 3, stream()));

  EXPECT_EQ(catalog.num_rows("t"), 15u);
  auto const& partitions = catalog.get_partitions("t");
  ASSERT_EQ(partitions.size(), 3u);
  EXPECT_EQ(partitions[0]->num_rows(), 5u);
  EXPECT_EQ(partitions[1]->num_rows(), 7u);
  EXPECT_EQ(partitions[2]->num_rows(), 3u);
  EXPECT_EQ(read_int32_column(partitions[0]->column(0), 5, stream())[0], 0);
  EXPECT_EQ(read_int32_column(partitions[1]->column(0), 7, stream())[0], 100);
  EXPECT_EQ(read_int32_column(partitions[2]->column(0), 3, stream())[0], 1000);
}

TEST_F(CatalogTest, StorageStatsAggregateAllPartitions)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, 5, stream()));
  catalog.append_partition("t", make_int32_partition(100, 7, stream()));

  CatalogTableStorageStats const stats = catalog.storage_stats("t");
  EXPECT_EQ(stats.num_rows, 12u);
  EXPECT_EQ(stats.num_partitions, 2u);
  ASSERT_EQ(stats.columns.size(), 1u);
  EXPECT_EQ(stats.columns[0].name, "a");
  EXPECT_EQ(stats.columns[0].value_bytes, 12 * sizeof(int32_t));
  EXPECT_EQ(stats.columns[0].varlen_bytes, 0u);
  EXPECT_EQ(stats.columns[0].position_list_bytes, 0u);
  EXPECT_EQ(stats.columns[0].validity_bytes, 0u);
  EXPECT_EQ(stats.columns[0].total_bytes(), 12 * sizeof(int32_t));
}

TEST_F(CatalogTest, StorageStatsIncludeNestedValueAndPositionListSlots)
{
  dbcompiler::Catalog catalog;
  catalog.register_table(
    "t",
    {{"rle",
      DataType{DataType::INT64},
      {dbcompiler::rle_spec(dbcompiler::plain_spec(), dbcompiler::plain_spec())}},
     {"dictionary",
      DataType{DataType::INT32},
      {dbcompiler::plain_spec(),
       /*has_pos_list=*/true,
       dbcompiler::for_bitpack_spec()}}});

  std::unique_ptr<Column> rle_column =
    dbcompiler::test::make_rle_int64_column(std::vector<int64_t>(128, 7), stream(), mr());
  ASSERT_EQ(rle_column->data_size(), 0u);
  std::uint64_t const expected_rle_bytes = rle_column->data_sequence().slot(1).buffer.size() +
                                           rle_column->data_sequence().slot(2).buffer.size();

  std::vector<dbcompiler::SizeType> dictionary_codes(128);
  for (std::size_t row_idx = 0; row_idx < dictionary_codes.size(); ++row_idx) {
    dictionary_codes[row_idx] = static_cast<dbcompiler::SizeType>(row_idx % 2);
  }
  std::unique_ptr<Column> dictionary_column = dbcompiler::test::make_dict_int32_column(
    {10, 20}, dictionary_codes, /*bitpack_codes=*/true, stream(), mr());
  std::uint64_t const expected_dictionary_values = dictionary_column->data_size();
  ASSERT_NE(dictionary_column->pos_list(), nullptr);
  std::uint64_t const expected_dictionary_codes =
    dictionary_column->pos_list()->sequence().slot(0).buffer.size();

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(rle_column));
  columns.push_back(std::move(dictionary_column));
  catalog.append_partition("t", std::make_unique<Table>(128, std::move(columns)));

  CatalogTableStorageStats const stats = catalog.storage_stats("t");
  ASSERT_EQ(stats.columns.size(), 2u);
  EXPECT_EQ(stats.columns[0].value_bytes, expected_rle_bytes);
  EXPECT_EQ(stats.columns[0].total_bytes(), expected_rle_bytes);
  EXPECT_EQ(stats.columns[1].value_bytes, expected_dictionary_values);
  EXPECT_EQ(stats.columns[1].position_list_bytes, expected_dictionary_codes);
  EXPECT_EQ(stats.columns[1].total_bytes(), expected_dictionary_values + expected_dictionary_codes);
}

TEST_F(CatalogTest, RegisterTwiceThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  EXPECT_THROW(catalog.register_table("t", {{"b", DataType{DataType::INT64}}}),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, UnregisterReleasesNameForReuse)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", make_int32_partition(0, 4, stream()));

  catalog.unregister_table("t");
  EXPECT_FALSE(catalog.has_table("t"));
  catalog.register_table("t", {{"b", DataType{DataType::INT64}}});
  ASSERT_EQ(catalog.get_schema("t").size(), 1u);
  EXPECT_EQ(catalog.get_schema("t")[0].name, "b");
}

TEST_F(CatalogTest, RegisterCodesEncodingWithoutADictionaryThrows)
{
  // Dictionary encoding is `has_pos_list`, and the codes' encoding is a separate field. Setting
  // only the second is a declaration that reads as an intent nothing will carry out: the column
  // would load dense with no error at all.
  dbcompiler::Catalog catalog;
  EXPECT_THROW(catalog.register_table("t",
                                      {{"a",
                                        DataType{DataType::INT32},
                                        {dbcompiler::plain_spec(),
                                         /*has_pos_list=*/false,
                                         dbcompiler::for_bitpack_spec()}}}),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendMatchingEncodedPartition)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t",
                         {{"a",
                           DataType{DataType::INT32},
                           {dbcompiler::plain_spec(),
                            /*has_pos_list=*/true,
                            dbcompiler::for_bitpack_spec()}}});

  catalog.append_partition("t", make_partition(dict_column()));
  EXPECT_EQ(catalog.get_partitions("t").size(), 1u);
}

TEST_F(CatalogTest, AppendValueCodecMismatchThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}, {dbcompiler::for_bitpack_spec()}}});
  EXPECT_THROW(catalog.append_partition("t", make_int32_partition(0, 4, stream())),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendMissingPositionListThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table(
    "t", {{"a", DataType{DataType::INT32}, {dbcompiler::plain_spec(), /*has_pos_list=*/true}}});
  EXPECT_THROW(catalog.append_partition("t", make_int32_partition(0, 4, stream())),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendPositionListCodecMismatchThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table(
    "t", {{"a", DataType{DataType::INT32}, {dbcompiler::plain_spec(), /*has_pos_list=*/true}}});
  EXPECT_THROW(catalog.append_partition("t", make_partition(dict_column())),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, RegisterEmptySchemaThrows)
{
  dbcompiler::Catalog catalog;
  EXPECT_THROW(catalog.register_table("t", {}), dbcompiler::LogicError);
}

TEST_F(CatalogTest, RegisterEmptyColumnNameThrows)
{
  dbcompiler::Catalog catalog;
  EXPECT_THROW(catalog.register_table("t", {{"", DataType{DataType::INT32}}}),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, RegisterDuplicateColumnNameThrows)
{
  dbcompiler::Catalog catalog;
  std::vector<CatalogColumnSchema> schema{{"a", DataType{DataType::INT32}},
                                          {"a", DataType{DataType::INT64}}};
  EXPECT_THROW(catalog.register_table("t", schema), dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendUnregisteredThrows)
{
  dbcompiler::Catalog catalog;
  EXPECT_THROW(catalog.append_partition("missing", make_int32_partition(0, 4, stream())),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendMismatchedColumnCountThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}, {"b", DataType{DataType::INT64}}});
  EXPECT_THROW(catalog.append_partition("t", make_int32_partition(0, 4, stream())),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendMismatchedTypeIdThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT64}}});
  EXPECT_THROW(catalog.append_partition("t", make_int32_partition(0, 4, stream())),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendMismatchedNullabilityThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32, /*nullable=*/true}}});
  EXPECT_THROW(catalog.append_partition("t", make_int32_partition(0, 4, stream())),
               dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendMismatchedDecimalScaleThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::DECIMAL64, /*scale=*/2}}});

  // Build a DECIMAL64 partition with a different scale.
  std::vector<int64_t> data{1, 2, 3, 4};
  auto buffer =
    std::make_unique<rmm::device_buffer>(data.data(), data.size() * sizeof(int64_t), stream());
  stream().synchronize();
  auto col = std::make_unique<Column>(
    DataType{DataType::DECIMAL64, /*scale=*/3}, 4u, dbcompiler::Buffer{std::move(buffer)});
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(col));
  auto partition = std::make_unique<Table>(4u, std::move(columns));

  EXPECT_THROW(catalog.append_partition("t", std::move(partition)), dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendNullPartitionThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  EXPECT_THROW(catalog.append_partition("t", nullptr), dbcompiler::LogicError);
}

TEST_F(CatalogTest, AppendZeroRowPartitionThrows)
{
  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::make_unique<Column>(DataType{DataType::INT32}, 0u, dbcompiler::Buffer{}));
  auto empty_partition = std::make_unique<Table>(0u, std::move(columns));
  EXPECT_THROW(catalog.append_partition("t", std::move(empty_partition)), dbcompiler::LogicError);
}

TEST_F(CatalogTest, QueriesForMissingTableThrow)
{
  dbcompiler::Catalog catalog;
  EXPECT_THROW((void)catalog.get_schema("missing"), dbcompiler::LogicError);
  EXPECT_THROW((void)catalog.get_partitions("missing"), dbcompiler::LogicError);
  EXPECT_THROW((void)catalog.num_rows("missing"), dbcompiler::LogicError);
  EXPECT_THROW((void)catalog.storage_stats("missing"), dbcompiler::LogicError);
  EXPECT_THROW(catalog.unregister_table("missing"), dbcompiler::LogicError);
}

}  // namespace

TEST_F(CatalogTest, MaintenanceReusesOnlyExclusiveCodesThatFit)
{
  struct TestCase {
    char const* name;
    bool compressed;
    bool shared_codes;
    std::vector<std::string> dictionary;
    bool reuse_codes;
  };
  std::vector<TestCase> const cases{
    {"plain overwrite", false, false, {"z", "a"}, true},
    {"FOR minimum changes", true, false, {"z", "y"}, true},
    {"FOR buffer grows", true, false, {"z", "a"}, false},
    {"shared codes stay unchanged", false, true, {"z", "a"}, false},
  };
  for (TestCase const& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    dbcompiler::Catalog catalog;
    std::vector<dbcompiler::SizeType> codes(256);
    std::vector<std::string> expected;
    for (std::size_t row_idx = 0; row_idx < codes.size(); ++row_idx) {
      codes[row_idx] = row_idx % 2;
      expected.push_back(test_case.dictionary[codes[row_idx]]);
    }
    auto column = dbcompiler::test::make_string_column(test_case.dictionary, stream(), mr());
    column->reindex(test_case.compressed
                      ? dbcompiler::test::make_for_bitpack_pos_list(codes, stream(), mr())
                      : dbcompiler::test::make_pos_list(codes, stream(), mr()));
    void const* original_address = column->pos_list()->raw_data();
    std::shared_ptr<dbcompiler::PositionList> shared;
    if (test_case.shared_codes) { shared = column->pos_list(); }
    catalog.register_table("t", {{"label", column->type(), column->encoding()}});
    catalog.append_partition("t", make_partition(std::move(column)));
    auto other = dbcompiler::test::make_string_column({"a", "b"}, stream(), mr());
    other->reindex(test_case.compressed
                     ? dbcompiler::test::make_for_bitpack_pos_list(codes, stream(), mr())
                     : dbcompiler::test::make_pos_list(codes, stream(), mr()));
    catalog.append_partition("t", make_partition(std::move(other)));
    catalog.maintain_dictionaries({{dbcompiler::GPUDeviceId{0}, stream(), mr(), mr()}}, 10);
    Column const& result = *catalog.get_partitions("t")[0]->column(0);
    EXPECT_EQ(result.pos_list()->raw_data() == original_address, test_case.reuse_codes);
    EXPECT_TRUE(catalog.get_schema("t")[0].dict_is_global);
    auto materialized = result.view();
    materialized->materialize(stream(),
                              mr(),
                              dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                dbcompiler::RowLayout::dense});
    EXPECT_EQ(
      dbcompiler::test::read_strings(materialized.get(), materialized->num_rows(), stream(), mr()),
      expected);
    if (shared) {
      std::vector<dbcompiler::SizeType> actual(codes.size());
      DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(actual.data(),
                                          shared->indices(),
                                          actual.size() * sizeof(dbcompiler::SizeType),
                                          cudaMemcpyDeviceToHost,
                                          stream()));
      stream().synchronize();
      EXPECT_EQ(actual, codes);
    }
  }
}
