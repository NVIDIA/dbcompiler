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
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/types.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/table.hpp>

#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace dbcompiler;
using dbcompiler::test::read_column;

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

void write_standard_parquet(std::string const& path,
                            std::vector<int32_t> const& values,
                            rmm::cuda_stream_view stream)
{
  std::unique_ptr<cudf::column> column =
    cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT32},
                                  static_cast<cudf::size_type>(values.size()),
                                  cudf::mask_state::UNALLOCATED,
                                  stream);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().head(),
                                      values.data(),
                                      values.size() * sizeof(int32_t),
                                      cudaMemcpyHostToDevice,
                                      stream.value()));
  stream.synchronize();

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  cudf::table table{std::move(columns)};
  cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("value");
  auto options = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path}, table.view())
                   .metadata(std::move(metadata))
                   .row_group_size_bytes(2048)
                   .row_group_size_rows(512)
                   .build();
  cudf::io::write_parquet(options, stream);
}

void convert_to_nvcomp_parquet(std::string const& input_path, std::string const& output_path)
{
  std::string const parquet_writer_path{DBCOMPILER_PARQUET_WRITER_PATH};
  std::string const command =
    '"' + parquet_writer_path + "\" \"" + input_path + "\" \"" + output_path + '"';
  ASSERT_EQ(std::system(command.c_str()), 0);
}

TEST_F(DriverParquetTest, DispatchesFileScanAtExecutionAndUsesMultipleWorkers)
{
  std::vector<int32_t> values(4096);
  std::iota(values.begin(), values.end(), int32_t{-2048});
  int64_t const expected_sum = std::accumulate(values.begin(), values.end(), int64_t{0});

  std::string const standard_path = path("values.parquet");
  std::string const nvcomp_path   = path("values.nvcomp.parquet");
  write_standard_parquet(standard_path, values, stream());
  convert_to_nvcomp_parquet(standard_path, nvcomp_path);

  std::vector<CatalogColumnSchema> const schema{{"value", DataType{DataType::INT32}}};
  Catalog compile_catalog;
  compile_catalog.register_table("values", schema);
  Catalog execution_catalog;
  execution_catalog.register_file_table("values", schema, {nvcomp_path});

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

  rmm::mr::pinned_host_memory_resource pinned_mr;
  rmm::mr::pool_memory_resource<rmm::mr::pinned_host_memory_resource> staging_pool{
    &pinned_mr, std::size_t{1} << 20};
  ExecuteOptions options;
  options.num_threads = 4;
  options.staging_mr.emplace(staging_pool);

  for (int run_idx = 0; run_idx < 2; ++run_idx) {
    std::unique_ptr<Table> result = query.execute(execution_catalog, stream(), mr(), options);
    stream().synchronize();
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->num_rows(), 1u);
    ASSERT_EQ(result->num_columns(), 1u);
    EXPECT_EQ(read_column<int64_t>(result->column(0), 1, stream()),
              (std::vector<int64_t>{expected_sum}));
  }
}

}  // namespace
