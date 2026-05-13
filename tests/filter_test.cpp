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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

/// Wraps a predicate body in the `filter_predicate` signature that the filter kernel expects.
std::string make_predicate(std::string const& body)
{
  return "extern \"C\" __device__ bool filter_predicate(\n"
         "    void const* const* columns, unsigned int row_idx) {\n"
         "  " +
         body + "\n}\n";
}

/// Builds an owning int32 Column from a host vector.
std::unique_ptr<dbcompiler::Column> make_int32_column(std::vector<int32_t> const& host_data,
                                                      rmm::cuda_stream_view stream)
{
  auto buffer = std::make_unique<rmm::device_buffer>(
    host_data.data(), host_data.size() * sizeof(int32_t), stream);
  stream.synchronize();
  return std::make_unique<dbcompiler::Column>(dbcompiler::DataType{dbcompiler::DataType::INT32},
                                              static_cast<dbcompiler::SizeType>(host_data.size()),
                                              std::move(buffer));
}

/// Copies a column's position list to host. Returns an empty vector when no list is attached.
std::vector<dbcompiler::SizeType> get_pos_list(dbcompiler::Column const* column,
                                               rmm::cuda_stream_view stream)
{
  auto const& pos_list = column->pos_list();
  if (!pos_list || pos_list->size() == 0) { return {}; }
  std::vector<dbcompiler::SizeType> host_pos_list(pos_list->size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_pos_list.data(),
                                      pos_list->data(),
                                      pos_list->size() * sizeof(dbcompiler::SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();
  return host_pos_list;
}

class FilterTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    // Force the CUDA runtime to initialize the primary context so the driver API calls inside
    // LTOIRModule (cuModuleLoadData, etc.) find a current context.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }

  rmm::cuda_stream_view stream() const { return rmm::cuda_stream_default; }
  rmm::device_async_resource_ref mr() const { return rmm::mr::get_current_device_resource_ref(); }
};

TEST_F(FilterTest, AllRowsPass)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  dbcompiler::FilterCodeContainer code(make_predicate("return true;"));
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  auto const state = filter.execute(std::move(table), result, stream(), mr());

  EXPECT_EQ(state, dbcompiler::OperatorState::finished);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), num_rows);
  ASSERT_EQ(result->num_columns(), 1);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), num_rows);
  std::sort(pos_list.begin(), pos_list.end());
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    EXPECT_EQ(pos_list[row_idx], row_idx);
  }
}

TEST_F(FilterTest, NoRowsPass)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  dbcompiler::FilterCodeContainer code(make_predicate("return false;"));
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 0u);
  EXPECT_TRUE(get_pos_list(result->column(0), stream()).empty());
}

TEST_F(FilterTest, EvenRows)
{
  constexpr dbcompiler::SizeType num_rows     = 1000;
  constexpr dbcompiler::SizeType num_expected = 500;
  // Read column 0's int32 data through the interleaved column pointer array (slot `4 * col_idx`).
  dbcompiler::FilterCodeContainer code(
    make_predicate("auto const* col0 = static_cast<int const*>(columns[0]);\n"
                   "  return col0[row_idx] % 2 == 0;"));
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), num_expected);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), num_expected);
  std::sort(pos_list.begin(), pos_list.end());
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_expected; ++row_idx) {
    EXPECT_EQ(pos_list[row_idx], row_idx * 2);
  }
}

}  // namespace
