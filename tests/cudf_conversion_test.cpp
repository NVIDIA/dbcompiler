/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/buffer>
#include <cuda/stream_ref>
#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using dbcompiler::DataType;
using dbcompiler::SizeType;

std::vector<int8_t> read_validity(dbcompiler::Column const* col,
                                  SizeType num_rows,
                                  cuda::stream_ref stream)
{
  if (!col->has_validity_mask() || num_rows == 0) { return {}; }
  std::vector<int8_t> host(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    host.data(), col->validity(), num_rows * sizeof(int8_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return host;
}

template <typename T>
std::vector<T> read_column(dbcompiler::Column const* col,
                           SizeType num_rows,
                           cuda::stream_ref stream)
{
  if (num_rows == 0) { return {}; }
  std::vector<T> host(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    host.data(), col->data(), num_rows * sizeof(T), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return host;
}

template <typename T>
std::unique_ptr<dbcompiler::Column> make_nullable_column(DataType type,
                                                         std::vector<T> const& data,
                                                         std::vector<int8_t> const& validity,
                                                         cuda::stream_ref stream)
{
  auto data_buf =
    std::make_unique<rmm::device_buffer>(data.data(), data.size() * sizeof(T), stream);
  auto validity_buf =
    std::make_unique<rmm::device_buffer>(validity.data(), validity.size() * sizeof(int8_t), stream);
  stream.sync();
  return std::make_unique<dbcompiler::Column>(type,
                                              static_cast<SizeType>(data.size()),
                                              dbcompiler::Buffer{std::move(data_buf)},
                                              dbcompiler::Buffer{std::move(validity_buf)});
}

template <typename T>
std::unique_ptr<dbcompiler::Column> make_column(DataType type,
                                                std::vector<T> const& data,
                                                cuda::stream_ref stream)
{
  auto data_buf =
    std::make_unique<rmm::device_buffer>(data.data(), data.size() * sizeof(T), stream);
  stream.sync();
  return std::make_unique<dbcompiler::Column>(
    type, static_cast<SizeType>(data.size()), dbcompiler::Buffer{std::move(data_buf)});
}

std::pair<cuda::device_buffer<cudf::bitmask_type>, cudf::size_type> make_cudf_null_mask(
  std::vector<bool> const& valid, cuda::stream_ref stream)
{
  auto const num_rows = static_cast<cudf::size_type>(valid.size());
  std::vector<cudf::bitmask_type> h_bitmask(cudf::bitmask_allocation_size_words(num_rows), 0);
  cudf::size_type null_count = 0;
  for (cudf::size_type row_idx = 0; row_idx < num_rows; ++row_idx) {
    if (valid[row_idx]) {
      h_bitmask[row_idx / 32] |= (cudf::bitmask_type{1} << (row_idx % 32));
    } else {
      ++null_count;
    }
  }
  cuda::device_buffer<cudf::bitmask_type> mask{
    stream, cudf::get_current_device_resource_ref(), h_bitmask};
  stream.sync();
  return {std::move(mask), null_count};
}

template <typename T>
std::unique_ptr<cudf::column> make_cudf_column_with_nulls(cudf::data_type cudf_type,
                                                          std::vector<T> const& data,
                                                          std::vector<bool> const& valid)
{
  cuda::stream_ref const stream{cudaStream_t{nullptr}};
  auto const num_rows = static_cast<cudf::size_type>(data.size());
  rmm::device_buffer data_buf{data.data(), data.size() * sizeof(T), stream};
  auto [bitmask_buf, null_count] = make_cudf_null_mask(valid, stream);
  return std::make_unique<cudf::column>(
    cudf_type, num_rows, std::move(data_buf), std::move(bitmask_buf), null_count);
}

template <typename T>
std::unique_ptr<cudf::column> make_cudf_column(cudf::data_type cudf_type,
                                               std::vector<T> const& data)
{
  cuda::stream_ref const stream{cudaStream_t{nullptr}};
  rmm::device_buffer data_buf{data.data(), data.size() * sizeof(T), stream};
  return std::make_unique<cudf::column>(
    cudf_type,
    static_cast<cudf::size_type>(data.size()),
    std::move(data_buf),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
    0);
}

}  // namespace

class CudfConversionTest : public ::testing::Test {
 protected:
  cuda::stream_ref stream{cudaStream_t{nullptr}};

  auto mr() const { return rmm::mr::get_current_device_resource_ref(); }
};

TEST_F(CudfConversionTest, ColumnAllowsEmptyDataForZeroRows)
{
  dbcompiler::Column col(DataType{DataType::INT32}, 0, dbcompiler::Buffer{});
  EXPECT_EQ(col.num_rows(), 0u);
  EXPECT_EQ(col.data_size(), 0u);
  EXPECT_EQ(col.data(), nullptr);
}

TEST_F(CudfConversionTest, ColumnRejectsEmptyDataForNonEmptyRows)
{
  EXPECT_THROW(dbcompiler::Column(DataType{DataType::INT32}, 1, dbcompiler::Buffer{}),
               dbcompiler::LogicError);
}

TEST_F(CudfConversionTest, ToCudfInt32WithNulls)
{
  std::vector<int32_t> data = {
    10, dbcompiler::int32_null_sentinel, 30, dbcompiler::int32_null_sentinel, 50};
  std::vector<int8_t> validity = {1, 0, 1, 0, 1};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_nullable_column(DataType{DataType::INT32, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table       = dbcompiler::to_cudf(std::move(table), stream, mr());
  auto const& cudf_view = cudf_table->view();

  ASSERT_EQ(cudf_view.num_columns(), 1);
  ASSERT_EQ(cudf_view.num_rows(), 5);

  auto const& col_view = cudf_view.column(0);
  EXPECT_EQ(col_view.null_count(), 2);
  EXPECT_TRUE(col_view.nullable());

  std::vector<cudf::bitmask_type> h_bitmask(1);
  cudaMemcpy(
    h_bitmask.data(), col_view.null_mask(), sizeof(cudf::bitmask_type), cudaMemcpyDeviceToHost);
  EXPECT_TRUE(h_bitmask[0] & (1u << 0));
  EXPECT_FALSE(h_bitmask[0] & (1u << 1));
  EXPECT_TRUE(h_bitmask[0] & (1u << 2));
  EXPECT_FALSE(h_bitmask[0] & (1u << 3));
  EXPECT_TRUE(h_bitmask[0] & (1u << 4));
}

TEST_F(CudfConversionTest, ToCudfBoolWithNulls)
{
  std::vector<uint8_t> data = {
    uint8_t{0}, dbcompiler::bool_null_sentinel, uint8_t{1}, dbcompiler::bool_null_sentinel};
  std::vector<int8_t> validity = {1, 0, 1, 0};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_nullable_column(DataType{DataType::BOOL, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table       = dbcompiler::to_cudf(std::move(table), stream, mr());
  auto const& cudf_view = cudf_table->view();

  ASSERT_EQ(cudf_view.num_columns(), 1);
  ASSERT_EQ(cudf_view.num_rows(), static_cast<cudf::size_type>(num_rows));

  auto const& col_view = cudf_view.column(0);
  EXPECT_EQ(col_view.type().id(), cudf::type_id::BOOL8);
  EXPECT_EQ(col_view.null_count(), 2);
  EXPECT_TRUE(col_view.nullable());

  std::vector<uint8_t> host_data(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpy(
    host_data.data(), col_view.head(), num_rows * sizeof(uint8_t), cudaMemcpyDeviceToHost));
  EXPECT_EQ(static_cast<int>(host_data[0]), 0);
  EXPECT_EQ(static_cast<int>(host_data[1]), static_cast<int>(dbcompiler::bool_null_sentinel));
  EXPECT_EQ(static_cast<int>(host_data[2]), 1);
  EXPECT_EQ(static_cast<int>(host_data[3]), static_cast<int>(dbcompiler::bool_null_sentinel));
}

TEST_F(CudfConversionTest, ToCudfNonNullableColumn)
{
  std::vector<int32_t> data = {1, 2, 3};
  auto col                  = make_column(DataType{DataType::INT32}, data, stream);
  auto const num_rows       = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(std::move(col));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table     = dbcompiler::to_cudf(std::move(table), stream, mr());
  auto const col_view = cudf_table->view().column(0);
  EXPECT_EQ(col_view.null_count(), 0);
  EXPECT_EQ(col_view.type().id(), cudf::type_id::INT32);
}

TEST_F(CudfConversionTest, ToCudfCopiesNonOwningFixedWidthBuffers)
{
  std::vector<int32_t> data    = {11, dbcompiler::int32_null_sentinel, 33};
  std::vector<int8_t> validity = {1, 0, 1};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_nullable_column(DataType{DataType::INT32, true}, data, validity, stream));
  auto table      = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));
  auto table_view = table->view();

  auto cudf_table     = dbcompiler::to_cudf(std::move(table_view), stream, mr());
  auto const col_view = cudf_table->view().column(0);
  EXPECT_EQ(col_view.null_count(), 1);

  std::vector<int32_t> host_data(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpy(
    host_data.data(), col_view.head(), num_rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
  EXPECT_EQ(host_data[0], data[0]);
  EXPECT_EQ(host_data[1], data[1]);
  EXPECT_EQ(host_data[2], data[2]);
}

TEST_F(CudfConversionTest, ToCudfAcceptsEmptyFixedWidthDataBuffer)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    std::make_unique<dbcompiler::Column>(DataType{DataType::INT32}, 0, dbcompiler::Buffer{}));
  auto table = std::make_unique<dbcompiler::Table>(0, std::move(columns));

  auto cudf_table = dbcompiler::to_cudf(std::move(table), stream, mr());
  ASSERT_EQ(cudf_table->num_columns(), 1);
  EXPECT_EQ(cudf_table->view().num_rows(), 0);
  EXPECT_EQ(cudf_table->view().column(0).type().id(), cudf::type_id::INT32);
}

TEST_F(CudfConversionTest, ToCudfAllNull)
{
  std::vector<int32_t> data    = {dbcompiler::int32_null_sentinel,
                                  dbcompiler::int32_null_sentinel,
                                  dbcompiler::int32_null_sentinel};
  std::vector<int8_t> validity = {0, 0, 0};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_nullable_column(DataType{DataType::INT32, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table     = dbcompiler::to_cudf(std::move(table), stream, mr());
  auto const col_view = cudf_table->view().column(0);
  EXPECT_EQ(col_view.null_count(), 3);
}

TEST_F(CudfConversionTest, ToCudfPreservesAnAllValidMask)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    make_nullable_column<int32_t>(DataType{DataType::INT32, true}, {10, 20}, {1, 1}, stream));
  auto table = std::make_unique<dbcompiler::Table>(2, std::move(columns));

  auto cudf_table                = dbcompiler::to_cudf(std::move(table), stream, mr());
  cudf::column_view const column = cudf_table->view().column(0);
  EXPECT_TRUE(column.nullable());
  EXPECT_EQ(column.null_count(), 0);
}

TEST_F(CudfConversionTest, FromCudfInt32WithNulls)
{
  auto cudf_col = make_cudf_column_with_nulls<int32_t>(
    cudf::data_type{cudf::type_id::INT32}, {100, 0, 300}, {true, false, true});

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(std::move(cudf_col));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());

  ASSERT_EQ(dbc_table->num_rows(), 3u);
  ASSERT_EQ(dbc_table->num_columns(), 1u);

  auto const* col = dbc_table->column(0);
  EXPECT_TRUE(col->has_validity_mask());
  EXPECT_TRUE(col->type().nullable());
  EXPECT_EQ(col->type().type_id(), DataType::INT32);

  auto host_data     = read_column<int32_t>(col, 3, stream);
  auto host_validity = read_validity(col, 3, stream);

  EXPECT_EQ(host_data[0], 100);
  EXPECT_EQ(host_data[2], 300);

  EXPECT_EQ(host_validity[0], 1);
  EXPECT_EQ(host_validity[1], 0);
  EXPECT_EQ(host_validity[2], 1);
}

TEST_F(CudfConversionTest, FromCudfEnforcesSentinelInvariant)
{
  // cudf null rows can have arbitrary data values. from_cudf must fill sentinels.
  auto cudf_col = make_cudf_column_with_nulls<int32_t>(
    cudf::data_type{cudf::type_id::INT32}, {10, 999, 30}, {true, false, true});

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(std::move(cudf_col));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table  = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  auto const* col = dbc_table->column(0);

  auto host_data     = read_column<int32_t>(col, 3, stream);
  auto host_validity = read_validity(col, 3, stream);

  EXPECT_EQ(host_validity[0], 1);
  EXPECT_EQ(host_validity[1], 0);
  EXPECT_EQ(host_validity[2], 1);
  EXPECT_EQ(host_data[0], 10);
  EXPECT_EQ(host_data[1], dbcompiler::int32_null_sentinel);
  EXPECT_EQ(host_data[2], 30);
}

TEST_F(CudfConversionTest, FromCudfBoolWithNullsEnforcesSentinel)
{
  auto cudf_col = make_cudf_column_with_nulls<uint8_t>(
    cudf::data_type{cudf::type_id::BOOL8}, {1, 0, 0, 1}, {true, false, true, false});

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(std::move(cudf_col));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table  = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  auto const* col = dbc_table->column(0);

  ASSERT_EQ(dbc_table->num_rows(), 4u);
  ASSERT_EQ(dbc_table->num_columns(), 1u);
  EXPECT_TRUE(col->has_validity_mask());
  EXPECT_TRUE(col->type().nullable());
  EXPECT_EQ(col->type().type_id(), DataType::BOOL);

  auto host_data     = read_column<uint8_t>(col, 4, stream);
  auto host_validity = read_validity(col, 4, stream);

  EXPECT_EQ(static_cast<int>(host_validity[0]), 1);
  EXPECT_EQ(static_cast<int>(host_validity[1]), 0);
  EXPECT_EQ(static_cast<int>(host_validity[2]), 1);
  EXPECT_EQ(static_cast<int>(host_validity[3]), 0);

  EXPECT_EQ(static_cast<int>(host_data[0]), 1);
  EXPECT_EQ(static_cast<int>(host_data[1]), static_cast<int>(dbcompiler::bool_null_sentinel));
  EXPECT_EQ(static_cast<int>(host_data[2]), 0);
  EXPECT_EQ(static_cast<int>(host_data[3]), static_cast<int>(dbcompiler::bool_null_sentinel));
}

TEST_F(CudfConversionTest, FromCudfNoNulls)
{
  auto cudf_col = make_cudf_column<int32_t>(cudf::data_type{cudf::type_id::INT32}, {7, 8, 9});

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(std::move(cudf_col));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table  = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  auto const* col = dbc_table->column(0);

  EXPECT_FALSE(col->has_validity_mask());
  EXPECT_FALSE(col->type().nullable());

  auto host_data = read_column<int32_t>(col, 3, stream);
  EXPECT_EQ(host_data[0], 7);
  EXPECT_EQ(host_data[1], 8);
  EXPECT_EQ(host_data[2], 9);
}

TEST_F(CudfConversionTest, RoundTripEmptyInt32)
{
  auto cudf_col = make_cudf_column<int32_t>(cudf::data_type{cudf::type_id::INT32}, {});

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(std::move(cudf_col));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  ASSERT_EQ(dbc_table->num_rows(), 0u);
  ASSERT_EQ(dbc_table->num_columns(), 1u);
  EXPECT_EQ(dbc_table->column(0)->data_size(), 0u);

  auto cudf_again = dbcompiler::to_cudf(std::move(dbc_table), stream, mr());
  ASSERT_EQ(cudf_again->num_columns(), 1);
  EXPECT_EQ(cudf_again->view().num_rows(), 0);
  EXPECT_EQ(cudf_again->view().column(0).type().id(), cudf::type_id::INT32);
}

TEST_F(CudfConversionTest, RoundTripInt32)
{
  std::vector<int32_t> data = {
    42, dbcompiler::int32_null_sentinel, 99, 0, dbcompiler::int32_null_sentinel};
  std::vector<int8_t> validity = {1, 0, 1, 1, 0};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_nullable_column(DataType{DataType::INT32, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  rmm::device_async_resource_ref const mr = rmm::mr::get_current_device_resource_ref();
  auto cudf_table    = dbcompiler::to_cudf(std::move(table), stream, mr);
  auto round_tripped = dbcompiler::from_cudf(std::move(cudf_table), stream, mr);

  ASSERT_EQ(round_tripped->num_rows(), num_rows);
  ASSERT_EQ(round_tripped->num_columns(), 1u);

  auto const* col    = round_tripped->column(0);
  auto host_data     = read_column<int32_t>(col, num_rows, stream);
  auto host_validity = read_validity(col, num_rows, stream);

  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    EXPECT_EQ(host_validity[row_idx], validity[row_idx]) << "row " << row_idx;
    if (validity[row_idx] != 0) {
      EXPECT_EQ(host_data[row_idx], data[row_idx]) << "row " << row_idx;
    }
  }
}

TEST_F(CudfConversionTest, RoundTripBool)
{
  std::vector<uint8_t> data    = {uint8_t{0},
                                  dbcompiler::bool_null_sentinel,
                                  uint8_t{1},
                                  uint8_t{0},
                                  dbcompiler::bool_null_sentinel};
  std::vector<int8_t> validity = {1, 0, 1, 1, 0};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_nullable_column(DataType{DataType::BOOL, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table = dbcompiler::to_cudf(std::move(table), stream, mr());
  EXPECT_EQ(cudf_table->view().column(0).type().id(), cudf::type_id::BOOL8);

  auto round_tripped = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  auto const* col    = round_tripped->column(0);
  EXPECT_EQ(col->type().type_id(), DataType::BOOL);

  auto host_data     = read_column<uint8_t>(col, num_rows, stream);
  auto host_validity = read_validity(col, num_rows, stream);

  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    EXPECT_EQ(host_validity[row_idx], validity[row_idx]) << "row " << row_idx;
    if (validity[row_idx] != 0) {
      EXPECT_EQ(static_cast<int>(host_data[row_idx]), static_cast<int>(data[row_idx]))
        << "row " << row_idx;
    } else {
      EXPECT_EQ(static_cast<int>(host_data[row_idx]),
                static_cast<int>(dbcompiler::bool_null_sentinel))
        << "row " << row_idx;
    }
  }
}

TEST_F(CudfConversionTest, RoundTripFloat64)
{
  std::vector<double> data     = {1.5, dbcompiler::float64_null_sentinel, 3.14};
  std::vector<int8_t> validity = {1, 0, 1};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    make_nullable_column(DataType{DataType::FLOAT64, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table    = dbcompiler::to_cudf(std::move(table), stream, mr());
  auto round_tripped = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());

  auto const* col    = round_tripped->column(0);
  auto host_data     = read_column<double>(col, num_rows, stream);
  auto host_validity = read_validity(col, num_rows, stream);

  EXPECT_EQ(host_validity[0], 1);
  EXPECT_EQ(host_validity[1], 0);
  EXPECT_EQ(host_validity[2], 1);
  EXPECT_DOUBLE_EQ(host_data[0], 1.5);
  EXPECT_DOUBLE_EQ(host_data[2], 3.14);
}

TEST_F(CudfConversionTest, RoundTripDate)
{
  // DATE maps to cudf::TIMESTAMP_DAYS (int32 storage).
  std::vector<int32_t> data    = {19000, dbcompiler::date_null_sentinel, 19500};
  std::vector<int8_t> validity = {1, 0, 1};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_nullable_column(DataType{DataType::DATE, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table       = dbcompiler::to_cudf(std::move(table), stream, mr());
  auto const& cudf_view = cudf_table->view();
  EXPECT_EQ(cudf_view.column(0).type().id(), cudf::type_id::TIMESTAMP_DAYS);
  EXPECT_EQ(cudf_view.column(0).null_count(), 1);

  auto round_tripped = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  auto const* col    = round_tripped->column(0);
  EXPECT_EQ(col->type().type_id(), DataType::DATE);

  auto host_data     = read_column<int32_t>(col, num_rows, stream);
  auto host_validity = read_validity(col, num_rows, stream);
  EXPECT_EQ(host_data[0], 19000);
  EXPECT_EQ(host_data[1], dbcompiler::date_null_sentinel);
  EXPECT_EQ(host_data[2], 19500);
  EXPECT_EQ(host_validity[1], 0);
}

TEST_F(CudfConversionTest, RoundTripDecimal64)
{
  // dbcompiler scale = 2 means value = underlying * 10^-2.
  // cudf stores this as scale = -2 (value = underlying * 10^scale).
  std::vector<int64_t> data    = {12345, dbcompiler::decimal64_null_sentinel, 67890};
  std::vector<int8_t> validity = {1, 0, 1};
  auto const num_rows          = static_cast<SizeType>(data.size());

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    make_nullable_column(DataType{DataType::DECIMAL64, 2, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table = dbcompiler::to_cudf(std::move(table), stream, mr());
  EXPECT_EQ(cudf_table->view().column(0).type().scale(), -2);

  auto round_tripped = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  auto const* col    = round_tripped->column(0);
  EXPECT_EQ(col->type().type_id(), DataType::DECIMAL64);
  EXPECT_EQ(col->type().scale(), 2);

  auto host_data     = read_column<int64_t>(col, num_rows, stream);
  auto host_validity = read_validity(col, num_rows, stream);
  EXPECT_EQ(host_data[0], 12345);
  EXPECT_EQ(host_data[2], 67890);
  EXPECT_EQ(host_validity[0], 1);
  EXPECT_EQ(host_validity[1], 0);
}

TEST_F(CudfConversionTest, LargeColumnRoundTrip)
{
  constexpr SizeType num_rows = 100;
  std::vector<int32_t> data(num_rows);
  std::vector<int8_t> validity(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    bool is_null      = (row_idx % 3 == 1);
    validity[row_idx] = is_null ? int8_t{0} : int8_t{1};
    data[row_idx] = is_null ? dbcompiler::int32_null_sentinel : static_cast<int32_t>(row_idx * 10);
  }

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_nullable_column(DataType{DataType::INT32, true}, data, validity, stream));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table    = dbcompiler::to_cudf(std::move(table), stream, mr());
  auto round_tripped = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());

  auto const* col    = round_tripped->column(0);
  auto host_data     = read_column<int32_t>(col, num_rows, stream);
  auto host_validity = read_validity(col, num_rows, stream);

  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    EXPECT_EQ(host_validity[row_idx], validity[row_idx]) << "row " << row_idx;
    if (validity[row_idx] != 0) {
      EXPECT_EQ(host_data[row_idx], data[row_idx]) << "row " << row_idx;
    }
  }
}

namespace {

// Build a cudf STRING column from host strings using the public factory and the requested offset
// width.
template <typename OffsetType>
std::unique_ptr<cudf::column> make_cudf_strings_column_with_offsets(
  std::vector<std::string> const& strings,
  cudf::type_id offsets_type,
  std::vector<bool> const& valid = {})
{
  auto const num_rows = static_cast<cudf::size_type>(strings.size());

  std::vector<OffsetType> h_offsets(num_rows + 1, 0);
  for (cudf::size_type row_idx = 0; row_idx < num_rows; ++row_idx) {
    h_offsets[row_idx + 1] = h_offsets[row_idx] + static_cast<OffsetType>(strings[row_idx].size());
  }
  std::vector<char> h_chars(static_cast<std::size_t>(h_offsets.back()));
  for (cudf::size_type row_idx = 0; row_idx < num_rows; ++row_idx) {
    std::memcpy(h_chars.data() + static_cast<std::size_t>(h_offsets[row_idx]),
                strings[row_idx].data(),
                strings[row_idx].size());
  }

  cuda::stream_ref const stream{cudaStream_t{nullptr}};
  rmm::device_buffer offsets_buf{h_offsets.data(), h_offsets.size() * sizeof(OffsetType), stream};
  rmm::device_buffer chars_buf{h_chars.data(), h_chars.size(), stream};
  auto offsets_col =
    std::make_unique<cudf::column>(cudf::data_type{offsets_type},
                                   num_rows + 1,
                                   std::move(offsets_buf),
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
                                   0);
  auto [null_mask, null_count] = make_cudf_null_mask(valid, stream);
  return cudf::make_strings_column(
    num_rows, std::move(offsets_col), std::move(chars_buf), null_count, std::move(null_mask));
}

std::unique_ptr<cudf::column> make_cudf_strings_column(std::vector<std::string> const& strings,
                                                       std::vector<bool> const& valid = {})
{ return make_cudf_strings_column_with_offsets<int32_t>(strings, cudf::type_id::INT32, valid); }

}  // namespace

TEST_F(CudfConversionTest, RoundTripStringsNoNulls)
{
  std::vector<std::string> strings = {"hi", "hello", "long string payload here", "x"};
  auto const num_rows              = static_cast<SizeType>(strings.size());

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(make_cudf_strings_column(strings));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  ASSERT_EQ(dbc_table->num_rows(), num_rows);
  ASSERT_EQ(dbc_table->num_columns(), 1u);
  EXPECT_EQ(dbc_table->column(0)->type().type_id(), DataType::STRING);
  EXPECT_FALSE(dbc_table->column(0)->type().nullable());

  // dbcompiler -> cudf round trip.
  auto cudf_again = dbcompiler::to_cudf(std::move(dbc_table), stream, mr());
  ASSERT_EQ(cudf_again->num_columns(), 1);
  auto const& cudf_view = cudf_again->view();
  EXPECT_EQ(cudf_view.column(0).type().id(), cudf::type_id::STRING);
  EXPECT_EQ(cudf_view.column(0).size(), static_cast<cudf::size_type>(num_rows));
  EXPECT_FALSE(cudf_view.column(0).nullable());
  EXPECT_EQ(cudf_view.column(0).null_count(), 0);

  // Verify roundtripped chars match original.
  cudf::strings_column_view strs_view(cudf_view.column(0));
  auto const offsets = strs_view.offsets();
  std::vector<int32_t> h_offsets(num_rows + 1);
  cudaMemcpy(
    h_offsets.data(), offsets.head(), (num_rows + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost);
  std::vector<char> h_chars(h_offsets.back());
  cudaMemcpy(h_chars.data(), strs_view.chars_begin(stream), h_chars.size(), cudaMemcpyDeviceToHost);

  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    std::string actual(h_chars.data() + h_offsets[row_idx],
                       h_offsets[row_idx + 1] - h_offsets[row_idx]);
    EXPECT_EQ(actual, strings[row_idx]) << "row " << row_idx;
  }
}

TEST_F(CudfConversionTest, FromCudfSupportsInt64StringOffsets)
{
  std::vector<std::string> const strings = {
    "hi", "", "long string payload using int64 offsets", "green forest"};
  auto const num_rows = static_cast<SizeType>(strings.size());

  std::vector<std::unique_ptr<cudf::column>> cudf_columns;
  cudf_columns.push_back(
    make_cudf_strings_column_with_offsets<int64_t>(strings, cudf::type_id::INT64));
  cudf::strings_column_view const strings_view{cudf_columns.front()->view()};
  ASSERT_EQ(strings_view.offsets().type().id(), cudf::type_id::INT64);

  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_columns));
  auto dbc_table  = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());

  ASSERT_EQ(dbc_table->num_rows(), num_rows);
  EXPECT_EQ(dbcompiler::test::read_strings(dbc_table->column(0), num_rows, stream, mr()), strings);
}

TEST_F(CudfConversionTest, RoundTripEmptyStrings)
{
  std::vector<std::string> strings;

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(make_cudf_strings_column(strings));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  ASSERT_EQ(dbc_table->num_rows(), 0u);
  ASSERT_EQ(dbc_table->num_columns(), 1u);
  EXPECT_EQ(dbc_table->column(0)->type().type_id(), DataType::STRING);
  EXPECT_EQ(dbc_table->column(0)->data_size(), 0u);

  auto cudf_again = dbcompiler::to_cudf(std::move(dbc_table), stream, mr());
  ASSERT_EQ(cudf_again->num_columns(), 1);
  EXPECT_EQ(cudf_again->view().num_rows(), 0);
  EXPECT_EQ(cudf_again->view().column(0).type().id(), cudf::type_id::STRING);
}

TEST_F(CudfConversionTest, RoundTripStringsWithNulls)
{
  std::vector<std::string> strings = {"alpha", "", "gamma_long_string_value", "delta"};
  std::vector<bool> valid          = {true, false, true, false};
  auto const num_rows              = static_cast<SizeType>(strings.size());

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(make_cudf_strings_column(strings, valid));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table  = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  auto const* col = dbc_table->column(0);
  EXPECT_TRUE(col->has_validity_mask());
  EXPECT_TRUE(col->type().nullable());

  // Validity is set correctly.
  auto host_validity = read_validity(col, num_rows, stream);
  EXPECT_EQ(host_validity[0], 1);
  EXPECT_EQ(host_validity[1], 0);
  EXPECT_EQ(host_validity[2], 1);
  EXPECT_EQ(host_validity[3], 0);

  // Null rows' StringView words are zeroed by fill_sentinels.
  auto host_views = read_column<uint64_t>(col, num_rows, stream);
  EXPECT_EQ(host_views[1], 0u);
  EXPECT_EQ(host_views[3], 0u);

  auto cudf_again = dbcompiler::to_cudf(std::move(dbc_table), stream, mr());
  EXPECT_EQ(cudf_again->view().column(0).null_count(), 2);
}

TEST_F(CudfConversionTest, StringExportAcceptsAnUnpaddedNullMask)
{
  auto column = dbcompiler::test::make_string_column({"a", "", "a longer string"}, stream, mr());
  SizeType const num_rows             = column->num_rows();
  auto contents                       = column->release();
  cudf::bitmask_type const valid_bits = 0b101;
  auto mask = std::make_unique<rmm::device_buffer>(&valid_bits, sizeof(valid_bits), stream, mr());

  auto result =
    dbcompiler::convert_dbcompiler_string_to_cudf_column(num_rows,
                                                         contents.data.slot(0).buffer.release(),
                                                         contents.varlen.release(),
                                                         std::move(mask),
                                                         1,
                                                         stream,
                                                         mr());
  ASSERT_EQ(result->null_count(), 1);
  auto buffers = result->release();
  ASSERT_EQ(buffers.null_mask->size(), cudf::bitmask_allocation_size_words(num_rows));
  cudf::bitmask_type result_bits;
  DBCOMPILER_CUDA_TRY(cudaMemcpy(
    &result_bits, buffers.null_mask->data(), sizeof(result_bits), cudaMemcpyDeviceToHost));
  EXPECT_EQ(result_bits, valid_bits);
}

TEST_F(CudfConversionTest, ToCudfCopiesNonOwningStringBuffers)
{
  std::vector<std::string> strings = {"alpha", "beta_long_string_value", "", "delta"};
  std::vector<bool> valid          = {true, true, false, true};
  auto const num_rows              = static_cast<SizeType>(strings.size());

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(make_cudf_strings_column(strings, valid));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));
  auto dbc_table  = dbcompiler::from_cudf(std::move(cudf_table), stream, mr());
  auto table_view = dbc_table->view();

  auto cudf_again       = dbcompiler::to_cudf(std::move(table_view), stream, mr());
  auto const& cudf_view = cudf_again->view();
  auto const col_view   = cudf_view.column(0);
  EXPECT_EQ(col_view.null_count(), 1);

  cudf::strings_column_view strs_view(col_view);
  auto const offsets = strs_view.offsets();
  std::vector<int32_t> h_offsets(num_rows + 1);
  DBCOMPILER_CUDA_TRY(cudaMemcpy(
    h_offsets.data(), offsets.head(), (num_rows + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
  std::vector<char> h_chars(h_offsets.back());
  DBCOMPILER_CUDA_TRY(cudaMemcpy(
    h_chars.data(), strs_view.chars_begin(stream), h_chars.size(), cudaMemcpyDeviceToHost));

  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    std::string actual(h_chars.data() + h_offsets[row_idx],
                       h_offsets[row_idx + 1] - h_offsets[row_idx]);
    EXPECT_EQ(actual, strings[row_idx]) << "row " << row_idx;
  }
}

TEST_F(CudfConversionTest, FromCudfZeroesLongStringPadding)
{
  // For each long string (length > 6) the kernel reserves aligned_len = (length + 3) & ~3 bytes
  // in varlen but copies only `length` bytes of content. The (length .. aligned_len) tail must
  // be zeroed so JIT code performing wide aligned loads sees deterministic bytes
  // (see docs/strings.md "Varlen buffer alignment"). To detect missing zero-fill regardless of
  // allocator zero-init behavior, use a local pool resource pre-stained with 0xFF.
  dbcompiler::CudaAsyncMemoryResource pool_mr{1 << 20};
  {
    rmm::device_buffer scratch(1 << 16, stream, pool_mr);
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(scratch.data(), 0xFF, scratch.size(), stream.get()));
    stream.sync();
  }  // scratch freed back to pool with 0xFF bytes still present

  std::vector<std::string> strings = {
    std::string(7, 'a'),   // padding: 1 byte
    std::string(9, 'b'),   // padding: 3 bytes
    std::string(13, 'c'),  // padding: 3 bytes
    std::string(16, 'd'),  // padding: 0 bytes
  };
  auto const num_rows = static_cast<SizeType>(strings.size());

  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(make_cudf_strings_column(strings));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table  = dbcompiler::from_cudf(std::move(cudf_table), stream, pool_mr);
  auto const* col = dbc_table->column(0);

  std::vector<uint64_t> host_views(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpy(
    host_views.data(), col->data(), num_rows * sizeof(uint64_t), cudaMemcpyDeviceToHost));

  auto const varlen_size = col->varlen_size();
  std::vector<uint8_t> host_varlen(varlen_size);
  if (varlen_size > 0) {
    DBCOMPILER_CUDA_TRY(
      cudaMemcpy(host_varlen.data(), col->varlen(), varlen_size, cudaMemcpyDeviceToHost));
  }

  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    auto const word        = host_views[row_idx];
    auto const length      = static_cast<std::uint16_t>(word & 0xFFFFu);
    auto const offset      = static_cast<std::uint64_t>(word >> 16);
    auto const aligned_len = (length + 3u) & ~3u;
    ASSERT_GT(length, 6) << "row " << row_idx;
    ASSERT_LE(offset + aligned_len, varlen_size) << "row " << row_idx;

    // Content bytes match the source string.
    EXPECT_EQ(std::string(reinterpret_cast<char const*>(host_varlen.data() + offset), length),
              strings[row_idx])
      << "row " << row_idx;

    // Padding bytes are zero.
    for (std::uint32_t pad_idx = length; pad_idx < aligned_len; ++pad_idx) {
      EXPECT_EQ(host_varlen[offset + pad_idx], std::uint8_t{0})
        << "row " << row_idx << " padding byte index " << pad_idx;
    }
  }
}

TEST_F(CudfConversionTest, FromCudfZeroesPaddingAtMaxStringLength)
{
  // Lengths 65533, 65534, 65535 all align up to 65536. If the padding loop bound narrows
  // aligned_len to unsigned short it wraps to 0 and the tail bytes are left uninitialized.
  // Use the largest case (length 65535, 1 padding byte at slot index 65535).
  dbcompiler::CudaAsyncMemoryResource pool_mr{1 << 22};
  {
    // Pre-stain a slab large enough for a 65536-byte varlen so the reused slot starts with 0xFF.
    rmm::device_buffer scratch(1 << 17, stream, pool_mr);
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(scratch.data(), 0xFF, scratch.size(), stream.get()));
    stream.sync();
  }

  std::vector<std::string> strings = {std::string(65535, 'x')};
  std::vector<std::unique_ptr<cudf::column>> cudf_cols;
  cudf_cols.push_back(make_cudf_strings_column(strings));
  auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_cols));

  auto dbc_table  = dbcompiler::from_cudf(std::move(cudf_table), stream, pool_mr);
  auto const* col = dbc_table->column(0);

  uint64_t host_view = 0;
  DBCOMPILER_CUDA_TRY(
    cudaMemcpy(&host_view, col->data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
  auto const length = static_cast<std::uint16_t>(host_view & 0xFFFFu);
  auto const offset = static_cast<std::uint64_t>(host_view >> 16);
  ASSERT_EQ(length, 65535u);

  auto const varlen_size = col->varlen_size();
  ASSERT_GE(varlen_size, offset + 65536u);
  std::vector<uint8_t> host_varlen(varlen_size);
  DBCOMPILER_CUDA_TRY(
    cudaMemcpy(host_varlen.data(), col->varlen(), varlen_size, cudaMemcpyDeviceToHost));

  EXPECT_EQ(host_varlen[offset + 65535], std::uint8_t{0}) << "padding byte at slot index 65535";
}

TEST_F(CudfConversionTest, FromCudfRejectsStringsLongerThanAStringView)
{
  // 65535 bytes is the longest string a StringView holds (see the test above). One more byte would
  // wrap the 16-bit length to 0, so the conversion must throw instead, for both offset widths.
  std::vector<std::string> const strings = {"a", std::string(65536, 'x'), "b"};

  auto convert = [&](std::unique_ptr<cudf::column> column) {
    std::vector<std::unique_ptr<cudf::column>> cudf_columns;
    cudf_columns.push_back(std::move(column));
    auto cudf_table = std::make_unique<cudf::table>(std::move(cudf_columns));
    static_cast<void>(dbcompiler::from_cudf(std::move(cudf_table), stream, mr()));
  };
  EXPECT_THROW(convert(make_cudf_strings_column(strings)), dbcompiler::LogicError);
  EXPECT_THROW(
    convert(make_cudf_strings_column_with_offsets<int64_t>(strings, cudf::type_id::INT64)),
    dbcompiler::LogicError);
}

TEST_F(CudfConversionTest, OffsetConversionRejectsDecreasingOffsets)
{
  // Corrupt offsets that step backwards give a negative length. Without the check, the scatter
  // pass would read it as about 4 GiB and write far past the varlen buffer.
  std::vector<int64_t> const offsets = {0, 8, 4, 12};
  std::vector<char> const chars(12, 'x');
  rmm::device_buffer const device_offsets(
    offsets.data(), offsets.size() * sizeof(int64_t), stream, mr());
  rmm::device_buffer const device_chars(chars.data(), chars.size(), stream, mr());
  EXPECT_THROW(static_cast<void>(dbcompiler::convert_offsets_to_string_column<int64_t>(
                 static_cast<int64_t const*>(device_offsets.data()),
                 static_cast<char const*>(device_chars.data()),
                 static_cast<SizeType>(offsets.size() - 1),
                 stream,
                 mr())),
               dbcompiler::LogicError);
}

TEST_F(CudfConversionTest, ToCudfMaterializesPositionList)
{
  std::vector<int32_t> data = {1, 2, 3};
  auto col                  = make_column(DataType{DataType::INT32}, data, stream);

  // Reindex to logical rows [data[0], data[2]] = {1, 3} via a position list. to_cudf must resolve
  // the position list (materialize) rather than reject it.
  std::vector<SizeType> indices_h = {0, 2};
  col->reindex(dbcompiler::test::make_pos_list(indices_h, stream, mr()));

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(std::move(col));
  auto const num_rows = static_cast<SizeType>(indices_h.size());
  auto table          = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  auto cudf_table     = dbcompiler::to_cudf(std::move(table), stream, mr());
  auto const col_view = cudf_table->view().column(0);
  ASSERT_EQ(col_view.size(), static_cast<cudf::size_type>(num_rows));
  EXPECT_EQ(col_view.type().id(), cudf::type_id::INT32);

  std::vector<int32_t> host_data(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpy(
    host_data.data(), col_view.head(), num_rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
  EXPECT_EQ(host_data[0], 1);
  EXPECT_EQ(host_data[1], 3);
}

TEST_F(CudfConversionTest, ToCudfSlicesPositionListBeforeStringExport)
{
  std::vector<std::string> const strings = {
    "zero long payload", "one long payload", "two long payload", "three long payload"};
  std::unique_ptr<dbcompiler::Column> column =
    dbcompiler::test::make_string_column(strings, stream, mr());

  std::vector<SizeType> const indices = {3, 1, 2, 0};
  column->reindex(dbcompiler::test::make_pos_list(indices, stream, mr()));

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(std::move(column));
  auto table =
    std::make_unique<dbcompiler::Table>(static_cast<SizeType>(indices.size()), std::move(columns));

  constexpr SizeType row_limit = 2;
  std::unique_ptr<cudf::table> cudf_table =
    dbcompiler::to_cudf(std::move(table), stream, mr(), row_limit);
  cudf::column_view const column_view = cudf_table->view().column(0);
  ASSERT_EQ(column_view.size(), static_cast<cudf::size_type>(row_limit));

  cudf::strings_column_view const strings_view(column_view);
  cudf::column_view const offsets_view = strings_view.offsets();
  std::vector<int32_t> host_offsets(row_limit + 1);
  DBCOMPILER_CUDA_TRY(cudaMemcpy(host_offsets.data(),
                                 offsets_view.head<int32_t>(),
                                 host_offsets.size() * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost));
  std::vector<char> host_chars(static_cast<std::size_t>(host_offsets.back()));
  DBCOMPILER_CUDA_TRY(cudaMemcpy(host_chars.data(),
                                 strings_view.chars_begin(stream),
                                 host_chars.size(),
                                 cudaMemcpyDeviceToHost));

  for (SizeType row_idx = 0; row_idx < row_limit; ++row_idx) {
    std::string const actual(host_chars.data() + host_offsets[row_idx],
                             host_offsets[row_idx + 1] - host_offsets[row_idx]);
    EXPECT_EQ(actual, strings[indices[row_idx]]) << "row " << row_idx;
  }
}

TEST_F(CudfConversionTest, ToCudfSlicesPositionListForLimitedFixedWidthExport)
{
  std::vector<int32_t> data    = {10, dbcompiler::int32_null_sentinel, 30, 40, 50};
  std::vector<int8_t> validity = {1, 0, 1, 1, 1};
  std::unique_ptr<dbcompiler::Column> column =
    make_nullable_column(DataType{DataType::INT32, true}, data, validity, stream);

  // Reorder the rows to {50, null, 10, 30, 40} through a position list. The limited conversion
  // slices that list in place instead of gathering the full column first, so the exported prefix
  // must still follow the position-list order, including the null in the middle.
  std::vector<SizeType> const indices = {4, 1, 0, 2, 3};
  column->reindex(dbcompiler::test::make_pos_list(indices, stream, mr()));

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(std::move(column));
  auto table =
    std::make_unique<dbcompiler::Table>(static_cast<SizeType>(indices.size()), std::move(columns));

  constexpr SizeType row_limit = 3;
  std::unique_ptr<cudf::table> cudf_table =
    dbcompiler::to_cudf(std::move(table), stream, mr(), row_limit);
  cudf::column_view const column_view = cudf_table->view().column(0);
  ASSERT_EQ(column_view.size(), static_cast<cudf::size_type>(row_limit));
  EXPECT_EQ(column_view.null_count(), 1);

  std::vector<int32_t> host_data(row_limit);
  DBCOMPILER_CUDA_TRY(cudaMemcpy(
    host_data.data(), column_view.head(), row_limit * sizeof(int32_t), cudaMemcpyDeviceToHost));
  EXPECT_EQ(host_data[0], 50);
  EXPECT_EQ(host_data[1], dbcompiler::int32_null_sentinel);
  EXPECT_EQ(host_data[2], 10);
}
