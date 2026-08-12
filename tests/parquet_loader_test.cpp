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
#include <dbcompiler/compression/dictionary.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using dbcompiler::CatalogColumnSchema;
using dbcompiler::DataType;
using dbcompiler::SizeType;

class ParquetLoaderTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    std::random_device rd;
    std::mt19937 gen{rd()};
    std::uniform_int_distribution<uint64_t> dist;
    tmp_dir_ =
      std::filesystem::temp_directory_path() / ("parquet_loader_test_" + std::to_string(dist(gen)));
    std::filesystem::create_directories(tmp_dir_);
  }

  void TearDown() override
  {
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir_, ec);
  }

  std::string make_path(std::string const& filename) const
  { return (tmp_dir_ / filename).string(); }

  std::filesystem::path tmp_dir_;
};

template <typename T>
std::unique_ptr<cudf::column> make_cudf_column_from_host(std::vector<T> const& host_data,
                                                         cudf::data_type type,
                                                         rmm::cuda_stream_view stream)
{
  auto column = cudf::make_fixed_width_column(
    type, static_cast<cudf::size_type>(host_data.size()), cudf::mask_state::UNALLOCATED, stream);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().head(),
                                      host_data.data(),
                                      host_data.size() * sizeof(T),
                                      cudaMemcpyHostToDevice,
                                      stream.value()));
  stream.synchronize();
  return column;
}

void write_table_parquet(std::string const& path,
                         cudf::table_view const& table_view,
                         std::string const& column_name,
                         cudf::size_type row_group_size_rows,
                         rmm::cuda_stream_view stream)
{
  cudf::io::table_input_metadata input_metadata{table_view};
  input_metadata.column_metadata[0].set_name(column_name);

  auto options = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path}, table_view)
                   .metadata(std::move(input_metadata))
                   .row_group_size_rows(row_group_size_rows)
                   .build();
  cudf::io::write_parquet(options, stream);
}

template <typename T>
void write_single_column_parquet(std::string const& path,
                                 std::string const& column_name,
                                 cudf::data_type column_type,
                                 std::vector<T> const& host_data,
                                 cudf::size_type row_group_size_rows,
                                 rmm::cuda_stream_view stream)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_cudf_column_from_host(host_data, column_type, stream));
  auto cudf_table = std::make_unique<cudf::table>(std::move(columns));
  write_table_parquet(path, cudf_table->view(), column_name, row_group_size_rows, stream);
}

// Writes a single-column parquet whose column is annotated as nullable (OPTIONAL) in the file,
// with a null mask matching `host_validity` (1 = valid, 0 = null). Underlying data is written for
// every row; cudf masks out null rows during read.
template <typename T>
void write_single_nullable_column_parquet(std::string const& path,
                                          std::string const& column_name,
                                          cudf::data_type column_type,
                                          std::vector<T> const& host_data,
                                          std::vector<uint8_t> const& host_validity,
                                          cudf::size_type row_group_size_rows,
                                          rmm::cuda_stream_view stream)
{
  auto const num_rows = static_cast<cudf::size_type>(host_data.size());

  // Build cudf bitmask from host validity bytes.
  auto const num_words = cudf::num_bitmask_words(num_rows);
  std::vector<cudf::bitmask_type> host_bitmask(num_words, 0);
  cudf::size_type null_count = 0;
  for (cudf::size_type row_idx = 0; row_idx < num_rows; ++row_idx) {
    if (host_validity[row_idx]) {
      host_bitmask[row_idx / 32] |= (cudf::bitmask_type{1} << (row_idx % 32));
    } else {
      ++null_count;
    }
  }
  rmm::device_buffer mask_buffer{
    host_bitmask.data(), host_bitmask.size() * sizeof(cudf::bitmask_type), stream};
  stream.synchronize();

  auto column = cudf::make_fixed_width_column(
    column_type, num_rows, std::move(mask_buffer), null_count, stream);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().head(),
                                      host_data.data(),
                                      host_data.size() * sizeof(T),
                                      cudaMemcpyHostToDevice,
                                      stream.value()));
  stream.synchronize();

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  auto cudf_table = std::make_unique<cudf::table>(std::move(columns));
  write_table_parquet(path, cudf_table->view(), column_name, row_group_size_rows, stream);
}

template <typename T>
std::vector<T> read_all_partition_values(dbcompiler::Catalog const& catalog,
                                         std::string const& table_name,
                                         SizeType column_idx,
                                         rmm::cuda_stream_view stream)
{
  std::vector<T> all_values;
  for (auto const& partition : catalog.get_partitions(table_name)) {
    auto const* column = partition->column(column_idx);
    auto chunk         = dbcompiler::test::read_column<T>(column, partition->num_rows(), stream);
    all_values.insert(all_values.end(), chunk.begin(), chunk.end());
  }
  return all_values;
}

SizeType total_rows(dbcompiler::Catalog const& catalog, std::string const& table_name)
{
  SizeType sum = 0;
  for (auto const& partition : catalog.get_partitions(table_name)) {
    sum += partition->num_rows();
  }
  return sum;
}

TEST_F(ParquetLoaderTest, HappyPathSingleFile)
{
  std::vector<int32_t> input_values(500);
  for (std::size_t row_idx = 0; row_idx < input_values.size(); ++row_idx) {
    input_values[row_idx] = static_cast<int32_t>(row_idx);
  }
  std::string const path = make_path("single.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              input_values,
                              /*row_group_size_rows=*/100,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});

  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/150, stream(), mr(), mr());

  EXPECT_EQ(total_rows(catalog, "t"), input_values.size());
  auto const loaded = read_all_partition_values<int32_t>(catalog, "t", 0, stream());
  EXPECT_EQ(loaded, input_values);
}

TEST_F(ParquetLoaderTest, HappyPathMultiFile)
{
  std::vector<int32_t> first_values(200);
  std::vector<int32_t> second_values(300);
  for (std::size_t row_idx = 0; row_idx < first_values.size(); ++row_idx) {
    first_values[row_idx] = static_cast<int32_t>(row_idx);
  }
  for (std::size_t row_idx = 0; row_idx < second_values.size(); ++row_idx) {
    second_values[row_idx] = static_cast<int32_t>(1000 + row_idx);
  }

  std::string const first_path  = make_path("first.parquet");
  std::string const second_path = make_path("second.parquet");
  write_single_column_parquet(first_path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              first_values,
                              /*row_group_size_rows=*/50,
                              stream());
  write_single_column_parquet(second_path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              second_values,
                              /*row_group_size_rows=*/75,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});

  dbcompiler::load_parquet_to_catalog(catalog,
                                      "t",
                                      {first_path, second_path},
                                      {"col"},
                                      /*soft_row_limit=*/175,
                                      stream(),
                                      mr(),
                                      mr());

  EXPECT_EQ(total_rows(catalog, "t"), first_values.size() + second_values.size());
  auto const loaded = read_all_partition_values<int32_t>(catalog, "t", 0, stream());

  std::vector<int32_t> expected;
  expected.reserve(first_values.size() + second_values.size());
  expected.insert(expected.end(), first_values.begin(), first_values.end());
  expected.insert(expected.end(), second_values.begin(), second_values.end());
  EXPECT_EQ(loaded, expected);
}

TEST_F(ParquetLoaderTest, OversizedRowGroup)
{
  std::vector<int32_t> input_values(1000);
  for (std::size_t row_idx = 0; row_idx < input_values.size(); ++row_idx) {
    input_values[row_idx] = static_cast<int32_t>(row_idx);
  }
  std::string const path = make_path("big.parquet");
  // Single row group of 1000 rows.
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              input_values,
                              /*row_group_size_rows=*/10'000,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});

  // Soft limit smaller than the single row group.
  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr());

  EXPECT_EQ(total_rows(catalog, "t"), input_values.size());
  auto const loaded = read_all_partition_values<int32_t>(catalog, "t", 0, stream());
  EXPECT_EQ(loaded, input_values);
}

TEST_F(ParquetLoaderTest, CastDecimalScaleRebase)
{
  // Parquet column is DECIMAL64 at cudf scale -3 (dbcompiler scale 3). Catalog target is
  // DECIMAL64 at dbcompiler scale 2 (cudf scale -2). Cast rebases by dividing the underlying
  // integer by 10.
  std::vector<int64_t> source_values = {123'000, 456'000, -789'000, 0, 1'000};
  std::string const path             = make_path("decimal.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::DECIMAL64, -3},
                              source_values,
                              /*row_group_size_rows=*/10,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::DECIMAL64, /*scale=*/2}}});

  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr());

  EXPECT_EQ(total_rows(catalog, "t"), source_values.size());
  auto const loaded = read_all_partition_values<int64_t>(catalog, "t", 0, stream());
  std::vector<int64_t> expected;
  expected.reserve(source_values.size());
  for (auto v : source_values) {
    expected.push_back(v / 10);
  }
  EXPECT_EQ(loaded, expected);
}

TEST_F(ParquetLoaderTest, CastWidening)
{
  std::vector<int32_t> source_values = {1, 2, -3, 4, 5, 6, -7, 8};
  std::string const path             = make_path("widen.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              source_values,
                              /*row_group_size_rows=*/4,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT64}}});

  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr());

  EXPECT_EQ(total_rows(catalog, "t"), source_values.size());
  auto const loaded = read_all_partition_values<int64_t>(catalog, "t", 0, stream());
  std::vector<int64_t> expected;
  expected.reserve(source_values.size());
  for (auto v : source_values) {
    expected.push_back(static_cast<int64_t>(v));
  }
  EXPECT_EQ(loaded, expected);
}

TEST_F(ParquetLoaderTest, RejectsMixedParquetTypesAcrossFiles)
{
  std::vector<int32_t> first_values  = {1, 2, 3};
  std::vector<int64_t> second_values = {4, 5, 6};
  std::string const first_path       = make_path("mixed_first.parquet");
  std::string const second_path      = make_path("mixed_second.parquet");
  write_single_column_parquet(first_path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              first_values,
                              /*row_group_size_rows=*/10,
                              stream());
  write_single_column_parquet(second_path,
                              "col",
                              cudf::data_type{cudf::type_id::INT64},
                              second_values,
                              /*row_group_size_rows=*/10,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT64}}});

  EXPECT_THROW(dbcompiler::load_parquet_to_catalog(catalog,
                                                   "t",
                                                   {first_path, second_path},
                                                   {"col"},
                                                   /*soft_row_limit=*/100,
                                                   stream(),
                                                   mr(),
                                                   mr()),
               dbcompiler::LogicError);
}

TEST_F(ParquetLoaderTest, RejectsUnknownColumn)
{
  std::vector<int32_t> values = {1, 2, 3};
  std::string const path      = make_path("unknown.parquet");
  write_single_column_parquet(path,
                              "actual",
                              cudf::data_type{cudf::type_id::INT32},
                              values,
                              /*row_group_size_rows=*/10,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});

  EXPECT_THROW(dbcompiler::load_parquet_to_catalog(
                 catalog, "t", {path}, {"missing"}, /*soft_row_limit=*/100, stream(), mr(), mr()),
               dbcompiler::LogicError);
}

TEST_F(ParquetLoaderTest, RejectsUnsupportedCast)
{
  std::vector<int32_t> values = {1, 2, 3};
  std::string const path      = make_path("unsupported_cast.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              values,
                              /*row_group_size_rows=*/10,
                              stream());

  dbcompiler::Catalog catalog;
  // INT32 -> STRING is not a supported cudf::cast (is_supported_cast reports false).
  catalog.register_table("t", {{"a", DataType{DataType::STRING}}});

  EXPECT_THROW(dbcompiler::load_parquet_to_catalog(
                 catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr()),
               dbcompiler::LogicError);
}

TEST_F(ParquetLoaderTest, RejectsColumnCountMismatch)
{
  std::vector<int32_t> values = {1, 2, 3};
  std::string const path      = make_path("mismatch.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              values,
                              /*row_group_size_rows=*/10,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}, {"b", DataType{DataType::INT32}}});

  EXPECT_THROW(dbcompiler::load_parquet_to_catalog(
                 catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr()),
               dbcompiler::LogicError);
}

TEST_F(ParquetLoaderTest, NullableCatalogAcceptsRequiredParquetColumn)
{
  // Parquet column is written without a null mask (REQUIRED); catalog declares the column
  // nullable. The loader should accept the chunk and produce a column whose DataType is nullable
  // but with no validity mask materialized (a legal dbcompiler state).
  std::vector<int32_t> values = {10, 20, 30, 40, 50};
  std::string const path      = make_path("required_to_nullable.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              values,
                              /*row_group_size_rows=*/10,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32, /*nullable=*/true}}});

  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr());

  EXPECT_EQ(total_rows(catalog, "t"), values.size());
  for (auto const& partition : catalog.get_partitions("t")) {
    auto const* column = partition->column(0);
    EXPECT_TRUE(column->type().nullable());
    EXPECT_FALSE(column->has_validity_mask());
  }
  auto const loaded = read_all_partition_values<int32_t>(catalog, "t", 0, stream());
  EXPECT_EQ(loaded, values);
}

TEST_F(ParquetLoaderTest, NonNullableCatalogAcceptsOptionalParquetWithNoActualNulls)
{
  // Parquet column is written with an all-valid null mask (OPTIONAL but zero nulls). Catalog
  // declares the column non-nullable. The loader should strip the mask and accept.
  std::vector<int32_t> values    = {1, 2, 3, 4};
  std::vector<uint8_t> all_valid = {1, 1, 1, 1};
  std::string const path         = make_path("optional_no_nulls.parquet");
  write_single_nullable_column_parquet(path,
                                       "col",
                                       cudf::data_type{cudf::type_id::INT32},
                                       values,
                                       all_valid,
                                       /*row_group_size_rows=*/10,
                                       stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32, /*nullable=*/false}}});

  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr());

  EXPECT_EQ(total_rows(catalog, "t"), values.size());
  for (auto const& partition : catalog.get_partitions("t")) {
    EXPECT_FALSE(partition->column(0)->has_validity_mask());
  }
  auto const loaded = read_all_partition_values<int32_t>(catalog, "t", 0, stream());
  EXPECT_EQ(loaded, values);
}

TEST_F(ParquetLoaderTest, NonNullableCatalogRejectsActualNulls)
{
  // Parquet column has at least one actual null; catalog declares non-nullable -> LogicError.
  std::vector<int32_t> values   = {1, 2, 3, 4};
  std::vector<uint8_t> validity = {1, 0, 1, 1};
  std::string const path        = make_path("optional_with_nulls.parquet");
  write_single_nullable_column_parquet(path,
                                       "col",
                                       cudf::data_type{cudf::type_id::INT32},
                                       values,
                                       validity,
                                       /*row_group_size_rows=*/10,
                                       stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32, /*nullable=*/false}}});

  EXPECT_THROW(dbcompiler::load_parquet_to_catalog(
                 catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr()),
               dbcompiler::LogicError);
}

TEST_F(ParquetLoaderTest, AppendsToExistingPartitions)
{
  std::vector<int32_t> existing_values = {100, 101, 102};
  std::vector<int32_t> new_values      = {200, 201, 202, 203};
  std::string const path               = make_path("append.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              new_values,
                              /*row_group_size_rows=*/10,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});
  catalog.append_partition("t", dbcompiler::test::make_int32_table(existing_values, stream()));

  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), mr());

  EXPECT_EQ(total_rows(catalog, "t"), existing_values.size() + new_values.size());
  auto const loaded = read_all_partition_values<int32_t>(catalog, "t", 0, stream());
  std::vector<int32_t> expected;
  expected.reserve(existing_values.size() + new_values.size());
  expected.insert(expected.end(), existing_values.begin(), existing_values.end());
  expected.insert(expected.end(), new_values.begin(), new_values.end());
  EXPECT_EQ(loaded, expected);
}

TEST_F(ParquetLoaderTest, RelocatesToDistinctStorageResource)
{
  // A storage resource distinct from the scratch resource flips the relocation gate: each finished
  // partition is copied into storage_mr (host, THP-backed where available) and the device scratch
  // is freed. Loaded values must match a same-resource load. Declared before the catalog so it
  // outlives the column buffers it owns.
  dbcompiler::THPHostMemoryResource storage_mr;

  std::vector<int32_t> input_values(500);
  for (std::size_t row_idx = 0; row_idx < input_values.size(); ++row_idx) {
    input_values[row_idx] = static_cast<int32_t>(row_idx) * 7 - 3;
  }
  std::string const path = make_path("relocate.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              input_values,
                              /*row_group_size_rows=*/64,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}}});

  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), storage_mr);

  EXPECT_EQ(total_rows(catalog, "t"), input_values.size());
  auto const loaded = read_all_partition_values<int32_t>(catalog, "t", 0, stream());
  EXPECT_EQ(loaded, input_values);
}

TEST_F(ParquetLoaderTest, RelocatesForBitpackToDistinctStorageResource)
{
  dbcompiler::THPHostMemoryResource storage_mr;

  std::vector<int32_t> input_values(500);
  for (std::size_t row_idx = 0; row_idx < input_values.size(); ++row_idx) {
    input_values[row_idx] = static_cast<int32_t>(row_idx) * 7 - 3;
  }
  std::string const path = make_path("relocate_for_bitpack.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              input_values,
                              /*row_group_size_rows=*/64,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t", {{"a", DataType{DataType::INT32}, dbcompiler::for_bitpack_spec()}});

  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/100, stream(), mr(), storage_mr);
  stream().synchronize();

  std::vector<int32_t> round_tripped;
  for (auto const& partition : catalog.get_partitions("t")) {
    dbcompiler::Column const* column = partition->column(0);
    EXPECT_TRUE(column->data_memory_resource() == storage_mr);
    EXPECT_EQ(column->data_spec().kind(), dbcompiler::CodecKind::for_bitpack);

    std::vector<unsigned char> blob(column->data_size());
    std::memcpy(blob.data(), column->data(), blob.size());
    std::vector<int32_t> const decoded = dbcompiler::test::host_decode_for_bitpack<int32_t>(
      blob, column->data_metadata(), partition->num_rows());
    round_tripped.insert(round_tripped.end(), decoded.begin(), decoded.end());
  }
  EXPECT_EQ(round_tripped, input_values);
}

TEST_F(ParquetLoaderTest, EncodeDictionaryReturnsIndependentBuffersWithoutModifyingSource)
{
  std::vector<int32_t> const input_values = {30, 10, 30, 20, 10, 30};
  std::unique_ptr<dbcompiler::Column> source =
    dbcompiler::test::make_int32_column(input_values, stream());
  void const* source_data = source->data();

  dbcompiler::DictionaryEncoding encoding = dbcompiler::encode_dictionary(*source, stream(), mr());
  stream().synchronize();

  EXPECT_EQ(source->data(), source_data);
  EXPECT_EQ(source->pos_list(), nullptr);
  EXPECT_EQ(dbcompiler::test::read_column<int32_t>(
              source.get(), static_cast<SizeType>(input_values.size()), stream()),
            input_values);
  ASSERT_EQ(encoding.cardinality, 3);
  ASSERT_EQ(encoding.codes.size(), input_values.size());
  EXPECT_EQ(encoding.dictionary_varlen->size(), 0);

  std::vector<int32_t> dictionary(encoding.cardinality);
  std::vector<SizeType> codes(encoding.codes.size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(dictionary.data(),
                                      encoding.dictionary_values->data(),
                                      dictionary.size() * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost,
                                      stream().value()));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(codes.data(),
                                      encoding.codes.data(),
                                      codes.size() * sizeof(SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream().value()));
  stream().synchronize();

  std::vector<int32_t> reconstructed(input_values.size());
  for (std::size_t row_idx = 0; row_idx < input_values.size(); ++row_idx) {
    ASSERT_LT(codes[row_idx], encoding.cardinality);
    reconstructed[row_idx] = dictionary[codes[row_idx]];
  }
  EXPECT_EQ(reconstructed, input_values);
}

TEST_F(ParquetLoaderTest, DictForBitpackEncodesAndRoundTrips)
{
  // A low-cardinality column: 3 distinct values cycling across many rows. build_dict yields a
  // 3-entry dictionary and the codes pack into 2 bits.
  std::vector<int32_t> const distinct = {10, 20, 30};
  std::vector<int32_t> input_values(300);
  for (std::size_t row_idx = 0; row_idx < input_values.size(); ++row_idx) {
    input_values[row_idx] = distinct[row_idx % distinct.size()];
  }
  std::string const path = make_path("dict_for_bitpack.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT32},
                              input_values,
                              /*row_group_size_rows=*/128,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table("t",
                         {{"a",
                           DataType{DataType::INT32},
                           dbcompiler::plain_spec(),
                           /*has_pos_list=*/true,
                           dbcompiler::for_bitpack_spec()}});
  dbcompiler::load_parquet_to_catalog(
    catalog, "t", {path}, {"col"}, /*soft_row_limit=*/10'000, stream(), mr(), mr());

  EXPECT_EQ(total_rows(catalog, "t"), input_values.size());

  std::vector<int32_t> round_tripped;
  for (auto const& partition : catalog.get_partitions("t")) {
    auto const* column      = partition->column(0);
    SizeType const num_rows = partition->num_rows();

    // The dictionary stays uncompressed; only the codes (position list) are FOR-bitpacked.
    EXPECT_FALSE(column->is_data_compressed());
    ASSERT_NE(column->pos_list(), nullptr);
    EXPECT_TRUE(column->pos_list()->is_compressed());
    EXPECT_EQ(column->pos_list()->spec().kind(), dbcompiler::CodecKind::for_bitpack);

    // The dictionary holds exactly the distinct values (order is build_dict's first-seen race, so
    // the round-trip gather below — not the order — is what verifies correctness).
    SizeType const cardinality = static_cast<SizeType>(column->data_size() / sizeof(int32_t));
    EXPECT_EQ(cardinality, distinct.size());
    auto const dictionary = dbcompiler::test::read_column<int32_t>(column, cardinality, stream());

    // Decode the FOR-bitpacked codes on the host and gather the dictionary to reconstruct values.
    std::vector<unsigned char> blob(column->pos_list()->byte_size());
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(blob.data(),
                                        column->pos_list()->raw_data(),
                                        blob.size(),
                                        cudaMemcpyDeviceToHost,
                                        stream().value()));
    stream().synchronize();
    auto const codes = dbcompiler::test::host_decode_for_bitpack<int32_t>(
      blob, column->pos_list()->metadata(), num_rows);
    for (SizeType row = 0; row < num_rows; ++row) {
      ASSERT_GE(codes[row], 0);
      ASSERT_LT(static_cast<SizeType>(codes[row]), cardinality);
      round_tripped.push_back(dictionary[static_cast<SizeType>(codes[row])]);
    }
  }
  EXPECT_EQ(round_tripped, input_values);
}

// The three places a catalog can ask for the delta codec: a value stream, a dictionary's codes, and
// an RLE tree's run boundaries. Nothing here chooses it -- the loader applies the shape the schema
// names -- so what this pins down is that the request reaches each of the three.
TEST_F(ParquetLoaderTest, DeltaBitpackAppliesWhereverTheCatalogAsksForIt)
{
  // Long runs of a slowly rising value: run-rich enough for RLE, and small enough between rows that
  // the deltas are narrow either way.
  std::vector<int64_t> input_values(600);
  for (std::size_t row_idx = 0; row_idx < input_values.size(); ++row_idx) {
    input_values[row_idx] = static_cast<int64_t>(row_idx / 20) * 3;
  }
  std::string const path = make_path("delta_bitpack.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT64},
                              input_values,
                              /*row_group_size_rows=*/128,
                              stream());

  auto const load_and_check = [&](CatalogColumnSchema schema, auto&& check) {
    dbcompiler::Catalog catalog;
    catalog.register_table("t", {std::move(schema)});
    dbcompiler::load_parquet_to_catalog(
      catalog, "t", {path}, {"col"}, /*soft_row_limit=*/10'000, stream(), mr(), mr());
    stream().synchronize();
    ASSERT_EQ(total_rows(catalog, "t"), input_values.size());
    for (auto const& partition : catalog.get_partitions("t")) {
      check(partition->column(0), partition->num_rows());
    }
  };

  std::vector<int64_t> round_tripped;
  load_and_check({"a", DataType{DataType::INT64}, dbcompiler::delta_bitpack_spec()},
                 [&](dbcompiler::Column const* column, SizeType num_rows) {
                   ASSERT_EQ(column->data_spec().kind(), dbcompiler::CodecKind::delta_bitpack);
                   dbcompiler::Buffer const decoded =
                     dbcompiler::decode_delta_bitpack(column->data(),
                                                      column->data_metadata().delta_bitpack,
                                                      column->type(),
                                                      num_rows,
                                                      stream(),
                                                      mr());
                   std::vector<int64_t> chunk(num_rows);
                   DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(chunk.data(),
                                                       decoded.data(),
                                                       chunk.size() * sizeof(int64_t),
                                                       cudaMemcpyDeviceToHost,
                                                       stream().value()));
                   stream().synchronize();
                   round_tripped.insert(round_tripped.end(), chunk.begin(), chunk.end());
                 });
  EXPECT_EQ(round_tripped, input_values);

  load_and_check({"a",
                  DataType{DataType::INT64},
                  dbcompiler::plain_spec(),
                  /*has_pos_list=*/true,
                  dbcompiler::delta_bitpack_spec()},
                 [](dbcompiler::Column const* column, SizeType) {
                   EXPECT_FALSE(column->is_data_compressed());
                   ASSERT_NE(column->pos_list(), nullptr);
                   EXPECT_EQ(column->pos_list()->spec().kind(),
                             dbcompiler::CodecKind::delta_bitpack);
                 });

  load_and_check({"a",
                  DataType{DataType::INT64},
                  dbcompiler::rle_spec(dbcompiler::plain_spec(), dbcompiler::delta_bitpack_spec())},
                 [](dbcompiler::Column const* column, SizeType) {
                   EXPECT_EQ(column->data_spec().serialize(), "rle(plain,delta_bitpack)");
                 });

  load_and_check(
    {"a",
     DataType{DataType::INT64},
     dbcompiler::rle_spec(dbcompiler::linear_spec(), dbcompiler::delta_bitpack_spec())},
    [](dbcompiler::Column const* column, SizeType) {
      EXPECT_EQ(column->data_spec().serialize(), "rle(linear,delta_bitpack)");
    });
}

// An RLE tree's run values get one codec node, so a schema that stacks another codec tree under
// them is refused rather than half-applied.
TEST_F(ParquetLoaderTest, CascadingUnderRleRunValuesIsRejected)
{
  std::vector<int64_t> input_values(128);
  for (std::size_t row_idx = 0; row_idx < input_values.size(); ++row_idx) {
    input_values[row_idx] = static_cast<int64_t>(row_idx / 8);
  }
  std::string const path = make_path("rle_run_values_cascade.parquet");
  write_single_column_parquet(path,
                              "col",
                              cudf::data_type{cudf::type_id::INT64},
                              input_values,
                              /*row_group_size_rows=*/128,
                              stream());

  dbcompiler::Catalog catalog;
  catalog.register_table(
    "t",
    {{"a",
      DataType{DataType::INT64},
      dbcompiler::rle_spec(dbcompiler::rle_spec(dbcompiler::plain_spec(), dbcompiler::plain_spec()),
                           dbcompiler::delta_bitpack_spec())}});
  EXPECT_THROW(dbcompiler::load_parquet_to_catalog(
                 catalog, "t", {path}, {"col"}, /*soft_row_limit=*/10'000, stream(), mr(), mr()),
               dbcompiler::NotImplementedError);
}

}  // namespace
