/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compile_utilities.hpp"
#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/operator/parquet_scan.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace dbcompiler;
using dbcompiler::test::compile_plan;
using dbcompiler::test::read_column;
using dbcompiler::test::read_strings;

class DriverParquetTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
    // This test supplies a deliberately small staging pool. Disabling the process-wide cache
    // avoids reserving its production-sized pinned pool in a unit-test process.
    ASSERT_EQ(::setenv("DBCOMPILER_IO_CACHE", "0", 1), 0);
    temp_dir_ = std::filesystem::temp_directory_path() /
                ("driver_parquet_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(temp_dir_);
  }

  void TearDown() override
  {
    std::error_code error;
    std::filesystem::remove_all(temp_dir_, error);
  }

  [[nodiscard]] std::string path(std::string const& filename) const
  { return (temp_dir_ / filename).string(); }

  std::filesystem::path temp_dir_;
};

template <typename ValueType>
void write_standard_parquet(std::string const& path,
                            std::vector<ValueType> const& values,
                            cuda::stream_ref stream,
                            cudf::data_type type           = cudf::data_type{cudf::type_id::INT32},
                            cudf::size_type row_group_rows = 512,
                            std::map<std::string, std::string> user_metadata = {})
{
  std::unique_ptr<cudf::column> column = cudf::make_fixed_width_column(
    type, static_cast<cudf::size_type>(values.size()), cudf::mask_state::UNALLOCATED, stream);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().head(),
                                      values.data(),
                                      values.size() * sizeof(ValueType),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
  stream.sync();

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  cudf::table table{std::move(columns)};
  cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("value");
  auto options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path}, table.view())
      .metadata(std::move(metadata))
      .key_value_metadata({std::move(user_metadata)})
      .row_group_size_bytes(static_cast<std::size_t>(row_group_rows) * sizeof(ValueType))
      .row_group_size_rows(row_group_rows)
      .build();
  cudf::io::write_parquet(options, stream);
}

void write_standard_string_parquet(std::string const& path,
                                   std::vector<std::string> const& values,
                                   cuda::stream_ref stream)
{
  cudf::size_type const num_rows = static_cast<cudf::size_type>(values.size());
  std::vector<int32_t> offsets(values.size() + 1, 0);
  std::vector<char> chars;
  for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
    chars.insert(chars.end(), values[row_idx].begin(), values[row_idx].end());
    offsets[row_idx + 1] = static_cast<int32_t>(chars.size());
  }

  rmm::device_buffer offsets_buffer(offsets.data(), offsets.size() * sizeof(int32_t), stream);
  rmm::device_buffer chars_buffer(chars.data(), chars.size(), stream);
  std::unique_ptr<cudf::column> offsets_column =
    std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
                                   num_rows + 1,
                                   std::move(offsets_buffer),
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
                                   0);
  std::unique_ptr<cudf::column> column =
    cudf::make_strings_column(num_rows,
                              std::move(offsets_column),
                              std::move(chars_buffer),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream));
  stream.sync();

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  cudf::table table{std::move(columns)};
  cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("value");
  auto options = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path}, table.view())
                   .metadata(std::move(metadata))
                   .row_group_size_bytes(std::size_t{1} << 20)
                   .row_group_size_rows(512)
                   .build();
  cudf::io::write_parquet(options, stream);
}

void convert_to_custom_parquet(std::string const& input_path,
                               std::string const& output_path,
                               std::size_t data_page_bytes = std::size_t{1} << 20)
{
  std::string const parquet_writer_path{DBCOMPILER_PARQUET_WRITER_PATH};
  std::string const command = '"' + parquet_writer_path + "\" \"" + input_path + "\" \"" +
                              output_path + "\" " + std::to_string(data_page_bytes);
  ASSERT_EQ(std::system(command.c_str()), 0);
}

TEST_F(DriverParquetTest, RoundTripsFixedWidthBitsAcrossCascadedChunksAndPages)
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  auto const home = MachineTopology::discover().host_node(GPUDeviceId{device});
  ASSERT_TRUE(home.has_value());
  THPHostMemoryResource pinned_mr{*home, std::size_t{2} << 20, true};
  HostDevicePoolMemoryResource staging_pool{pinned_mr, std::size_t{1} << 20};

  auto check_round_trip = [&]<typename WordType>(std::vector<WordType> const& edge_bits,
                                                 cudf::type_id cudf_type,
                                                 DataType type) {
    SCOPED_TRACE(static_cast<int>(cudf_type));
    // More than two 64 KiB chunks and an odd tail exercise chunk and page boundaries. Most values
    // are distinct so the writer uses dense pages, preserving NaN payloads and both signed zeros.
    std::vector<WordType> values(32771);
    for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
      values[row_idx] = static_cast<WordType>((row_idx + 1) * std::uint64_t{0x9e3779b97f4a7c15});
    }
    std::copy(edge_bits.begin(), edge_bits.end(), values.begin());
    std::string const standard_path = path("bits.parquet");
    std::string const custom_path   = path("bits.custom.parquet");
    write_standard_parquet(standard_path,
                           values,
                           stream(),
                           cudf::data_type{cudf_type},
                           static_cast<cudf::size_type>(values.size()));
    ASSERT_NO_FATAL_FAILURE(convert_to_custom_parquet(standard_path, custom_path, 128 * 1024));

    Catalog catalog;
    catalog.register_file_table("values", {{"value", type}}, {custom_path});
    io::FileTableMetadata const& metadata = catalog.get_file_metadata("values");
    ASSERT_EQ(metadata.row_groups.size(), 1);
    ASSERT_FALSE(metadata.row_groups[0].column_chunks[0].has_dictionary);
    ParquetScanOperator scan{&catalog, "values", {0}, staging_pool};
    std::unique_ptr<Table> output;
    ASSERT_EQ(scan.execute(nullptr, output, stream(), mr()), OperatorState::finished);
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->num_rows(), values.size());
    EXPECT_EQ(read_column<WordType>(output->column(0), output->num_rows(), stream()), values);
  };

  check_round_trip(std::vector<std::uint32_t>{0, 1, 0x7fffffff, 0x80000000, 0xffffffff},
                   cudf::type_id::INT32,
                   DataType{DataType::INT32});
  check_round_trip(
    std::vector<std::uint64_t>{0, 1, 0x7fffffffffffffff, 0x8000000000000000, 0xffffffffffffffff},
    cudf::type_id::INT64,
    DataType{DataType::INT64});
  // Positive/negative zero, subnormals, infinities, and quiet/signaling NaN payloads.
  check_round_trip(
    std::vector<std::uint32_t>{
      0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000, 0x7fc01234, 0x7f801234},
    cudf::type_id::FLOAT32,
    DataType{DataType::FLOAT32});
  check_round_trip(std::vector<std::uint64_t>{0,
                                              0x8000000000000000,
                                              1,
                                              0x8000000000000001,
                                              0x7ff0000000000000,
                                              0xfff0000000000000,
                                              0x7ff8000000001234,
                                              0x7ff0000000001234},
                   cudf::type_id::FLOAT64,
                   DataType{DataType::FLOAT64});
}

TEST_F(DriverParquetTest, RejectsPreviousCustomVersionBeforeReadingPages)
{
  std::string const legacy_path = path("legacy.parquet");
  write_standard_parquet(legacy_path,
                         std::vector<int32_t>{1, 2, 3},
                         stream(),
                         cudf::data_type{cudf::type_id::INT32},
                         512,
                         {{"dbcompiler.parquet_profile", "custom-5"}});
  Catalog catalog;
  try {
    catalog.register_file_table("values", {{"value", DataType{DataType::INT32}}}, {legacy_path});
    FAIL() << "Expected the previous custom Parquet version to be rejected";
  } catch (LogicError const& error) {
    EXPECT_NE(std::string{error.what()}.find("re-encode the file with the current parquet_writer"),
              std::string::npos);
  }
}

TEST_F(DriverParquetTest, DispatchesFileScanAtExecutionAndUsesMultipleWorkers)
{
  std::vector<int32_t> values(4096);
  std::iota(values.begin(), values.end(), int32_t{-2048});
  int64_t const expected_sum = std::accumulate(values.begin(), values.end(), int64_t{0});

  std::string const standard_path = path("values.parquet");
  std::string const custom_path   = path("values.custom.parquet");
  write_standard_parquet(standard_path, values, stream());
  convert_to_custom_parquet(standard_path, custom_path);

  std::vector<CatalogColumnSchema> const schema{{"value", DataType{DataType::INT32}}};
  Catalog compile_catalog;
  compile_catalog.register_table("values", schema);
  Catalog execution_catalog;
  execution_catalog.register_file_table("values", schema, {custom_path});

  auto scan  = std::make_shared<TableScanNode>("values", std::vector<std::string>{"value"});
  auto value = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  AggregationNode plan{scan,
                       /*predicate=*/nullptr,
                       {{value, AggregationNode::AggregateFunction::SUM}},
                       /*key_expressions=*/{},
                       AggregationNode::Tuning{}};
  CompiledQuery query = compile_plan(plan, compile_catalog);

  ExecuteOptions missing_staging;
  EXPECT_THROW((void)query.execute(execution_catalog, stream(), mr(), missing_staging), LogicError);

  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  auto const home = MachineTopology::discover().host_node(GPUDeviceId{device});
  ASSERT_TRUE(home.has_value());
  THPHostMemoryResource pinned_mr{*home, std::size_t{2} << 20, true};
  HostDevicePoolMemoryResource staging_pool{pinned_mr, std::size_t{1} << 20};
  ExecuteOptions options;
  options.num_threads = 4;
  options.staging_mr.emplace(staging_pool);

  for (int run_idx = 0; run_idx < 2; ++run_idx) {
    std::unique_ptr<Table> result = query.execute(execution_catalog, stream(), mr(), options);
    stream().sync();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_rows(), 1u);
    ASSERT_EQ(result->num_columns(), 1u);
    EXPECT_EQ(read_column<int64_t>(result->column(0), 1, stream()),
              (std::vector<int64_t>{expected_sum}));
  }
}

TEST_F(DriverParquetTest, UsesStrictTenPercentDictionaryThresholdAndGathersFixedWidthValues)
{
  std::vector<int32_t> below_threshold(100);
  std::vector<int32_t> at_threshold(100);
  for (std::size_t row_idx = 0; row_idx < below_threshold.size(); ++row_idx) {
    below_threshold[row_idx] = static_cast<int32_t>(row_idx % 9);
    at_threshold[row_idx]    = static_cast<int32_t>(row_idx % 10);
  }

  std::string const below_standard_path = path("below_threshold.parquet");
  std::string const below_custom_path   = path("below_threshold.custom.parquet");
  std::string const at_standard_path    = path("at_threshold.parquet");
  std::string const at_custom_path      = path("at_threshold.custom.parquet");
  write_standard_parquet(below_standard_path, below_threshold, stream());
  write_standard_parquet(at_standard_path, at_threshold, stream());
  convert_to_custom_parquet(below_standard_path, below_custom_path);
  convert_to_custom_parquet(at_standard_path, at_custom_path);

  std::vector<CatalogColumnSchema> const schema{{"value", DataType{DataType::INT32}}};
  Catalog below_catalog;
  below_catalog.register_file_table("values", schema, {below_custom_path});
  EXPECT_EQ(below_catalog.num_rows("values"), below_threshold.size());
  io::FileTableMetadata const& below_metadata = below_catalog.get_file_metadata("values");
  ASSERT_EQ(below_metadata.row_groups.size(), 1);
  ASSERT_EQ(below_metadata.row_groups[0].column_chunks.size(), 1);
  EXPECT_TRUE(below_metadata.row_groups[0].column_chunks[0].has_dictionary);

  Catalog at_catalog;
  at_catalog.register_file_table("values", schema, {at_custom_path});
  EXPECT_EQ(at_catalog.num_rows("values"), at_threshold.size());
  io::FileTableMetadata const& at_metadata = at_catalog.get_file_metadata("values");
  ASSERT_EQ(at_metadata.row_groups.size(), 1);
  ASSERT_EQ(at_metadata.row_groups[0].column_chunks.size(), 1);
  EXPECT_FALSE(at_metadata.row_groups[0].column_chunks[0].has_dictionary);

  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  auto const home = MachineTopology::discover().host_node(GPUDeviceId{device});
  ASSERT_TRUE(home.has_value());
  THPHostMemoryResource pinned_mr{*home, std::size_t{2} << 20, true};
  HostDevicePoolMemoryResource staging_pool{pinned_mr, std::size_t{1} << 20};
  ParquetScanOperator scan{&below_catalog, "values", {0}, staging_pool};
  std::unique_ptr<Table> output;
  EXPECT_EQ(scan.execute(nullptr, output, stream(), mr()), OperatorState::finished);
  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->num_rows(), below_threshold.size());
  ASSERT_EQ(output->num_columns(), 1);
  EXPECT_EQ(output->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_column<int32_t>(output->column(0), output->num_rows(), stream()), below_threshold);
}

TEST_F(DriverParquetTest, DictionaryStringCharsUseSnappyAndScanReturnsGatheredValues)
{
  std::vector<std::string> const distinct = {
    "", "short", "a deliberately long dictionary string value"};
  std::vector<std::string> values(1024);
  for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
    values[row_idx] = distinct[row_idx % distinct.size()];
  }

  std::string const standard_path = path("strings.parquet");
  std::string const custom_path   = path("strings.custom.parquet");
  write_standard_string_parquet(standard_path, values, stream());
  convert_to_custom_parquet(standard_path, custom_path);

  std::vector<CatalogColumnSchema> const schema{{"value", DataType{DataType::STRING}}};
  Catalog catalog;
  catalog.register_file_table("strings", schema, {custom_path});
  io::FileTableMetadata const& file_metadata = catalog.get_file_metadata("strings");
  ASSERT_FALSE(file_metadata.row_groups.empty());
  for (io::FileRowGroupMetadata const& row_group : file_metadata.row_groups) {
    ASSERT_EQ(row_group.column_chunks.size(), 1);
    EXPECT_TRUE(row_group.column_chunks[0].has_dictionary);
  }

  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  auto const home = MachineTopology::discover().host_node(GPUDeviceId{device});
  ASSERT_TRUE(home.has_value());
  THPHostMemoryResource pinned_mr{*home, std::size_t{2} << 20, true};
  HostDevicePoolMemoryResource staging_pool{pinned_mr, std::size_t{1} << 20};
  ParquetScanOperator scan{&catalog, "strings", {0}, staging_pool};
  std::vector<std::string> decoded;
  while (true) {
    std::unique_ptr<Table> output;
    OperatorState const state = scan.execute(nullptr, output, stream(), mr());
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->num_columns(), 1);
    EXPECT_EQ(output->column(0)->pos_list(), nullptr);
    std::vector<std::string> const chunk =
      read_strings(output->column(0), output->num_rows(), stream(), mr());
    decoded.insert(decoded.end(), chunk.begin(), chunk.end());
    if (state == OperatorState::finished) { break; }
  }
  EXPECT_EQ(decoded, values);
}

TEST_F(DriverParquetTest, StringsLongerThanAStringViewSkipTheDictionaryAndFailTheScan)
{
  // Two distinct values in 40 rows pass the cardinality threshold, but the long one does not fit a
  // StringView, which the dictionary is built from. The chunk is written densely instead, with
  // every string in full, and the scan must reject it rather than wrap the length to 16 bits.
  std::string const long_string(70000, 'x');
  std::vector<std::string> values(40);
  for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
    values[row_idx] = row_idx % 10 == 0 ? long_string : "short";
  }

  std::string const standard_path = path("long_strings.parquet");
  std::string const custom_path   = path("long_strings.custom.parquet");
  write_standard_string_parquet(standard_path, values, stream());
  convert_to_custom_parquet(standard_path, custom_path);

  std::vector<CatalogColumnSchema> const schema{{"value", DataType{DataType::STRING}}};
  Catalog catalog;
  catalog.register_file_table("strings", schema, {custom_path});
  io::FileTableMetadata const& file_metadata = catalog.get_file_metadata("strings");
  ASSERT_EQ(file_metadata.row_groups.size(), 1);
  ASSERT_EQ(file_metadata.row_groups[0].column_chunks.size(), 1);
  EXPECT_FALSE(file_metadata.row_groups[0].column_chunks[0].has_dictionary);

  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  auto const home = MachineTopology::discover().host_node(GPUDeviceId{device});
  ASSERT_TRUE(home.has_value());
  THPHostMemoryResource pinned_mr{*home, std::size_t{2} << 20, true};
  HostDevicePoolMemoryResource staging_pool{pinned_mr, std::size_t{1} << 20};
  ParquetScanOperator scan{&catalog, "strings", {0}, staging_pool};
  std::unique_ptr<Table> output;
  EXPECT_THROW(static_cast<void>(scan.execute(nullptr, output, stream(), mr())), LogicError);
}

}  // namespace
