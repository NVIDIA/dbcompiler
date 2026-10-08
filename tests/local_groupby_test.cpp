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

#include "compile_utilities.hpp"
#include "groupby_test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/types.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace groupby_test = dbcompiler::test::groupby;

class LocalGroupbyTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

TEST_F(LocalGroupbyTest, SumInt32KeySingleChunk)
{
  auto code = groupby_test::make_local_code();
  dbcompiler::test::compile(code);
  dbcompiler::LocalGroupbyOperator local(&code,
                                         groupby_test::agg_state_size,
                                         groupby_test::key_input_column_indices(),
                                         groupby_test::key_types(),
                                         groupby_test::output_agg_types());

  std::vector<int32_t> const keys   = {1, 2, 1, 2, 1};
  std::vector<int64_t> const values = {10, 20, 30, 40, 50};

  std::unique_ptr<dbcompiler::Table> output;
  auto const state = local.execute(
    groupby_test::make_key_value_table(keys, values, stream()), output, stream(), mr());

  EXPECT_EQ(state, dbcompiler::OperatorState::finished);
  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->num_rows(), 2u);
  ASSERT_EQ(output->num_columns(), 3u);

  auto const results = groupby_test::read_results(*output, stream());
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].key, 1);
  EXPECT_EQ(results[0].sum, 90);
  EXPECT_EQ(results[0].count, 3);
  EXPECT_EQ(results[1].key, 2);
  EXPECT_EQ(results[1].sum, 60);
  EXPECT_EQ(results[1].count, 2);
}

TEST_F(LocalGroupbyTest, EmptyInputReturnsEmptySchema)
{
  auto code = groupby_test::make_local_code();
  dbcompiler::test::compile(code);
  dbcompiler::LocalGroupbyOperator local(&code,
                                         groupby_test::agg_state_size,
                                         groupby_test::key_input_column_indices(),
                                         groupby_test::key_types(),
                                         groupby_test::output_agg_types());

  std::unique_ptr<dbcompiler::Table> output;
  auto const state =
    local.execute(groupby_test::make_key_value_table({}, {}, stream()), output, stream(), mr());

  EXPECT_EQ(state, dbcompiler::OperatorState::finished);
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->num_rows(), 0u);
  EXPECT_EQ(output->num_columns(), 3u);
}

TEST_F(LocalGroupbyTest, RequiresKeyInputColumnMapping)
{
  auto code = groupby_test::make_local_code();
  dbcompiler::test::compile(code);
  EXPECT_THROW(dbcompiler::LocalGroupbyOperator(&code,
                                                groupby_test::agg_state_size,
                                                {},
                                                groupby_test::key_types(),
                                                groupby_test::output_agg_types()),
               dbcompiler::LogicError);
}

TEST_F(LocalGroupbyTest, RejectsMismatchedKeyInputColumnType)
{
  auto code = groupby_test::make_local_code();
  dbcompiler::test::compile(code);
  dbcompiler::LocalGroupbyOperator local(&code,
                                         groupby_test::agg_state_size,
                                         {1},
                                         groupby_test::key_types(),
                                         groupby_test::output_agg_types());

  std::unique_ptr<dbcompiler::Table> output;
  EXPECT_THROW(
    local.execute(groupby_test::make_key_value_table({1}, {10}, stream()), output, stream(), mr()),
    dbcompiler::LogicError);
}

TEST_F(LocalGroupbyTest, FilterFusion)
{
  auto code = groupby_test::make_filtered_local_code();
  dbcompiler::test::compile(code);
  dbcompiler::LocalGroupbyOperator local(&code,
                                         groupby_test::agg_state_size,
                                         groupby_test::key_input_column_indices(),
                                         groupby_test::key_types(),
                                         groupby_test::output_agg_types());

  std::vector<int32_t> const keys   = {1, 2, 1, 2, 3, 4};
  std::vector<int64_t> const values = {10, 20, 30, 40, 50, 60};

  std::unique_ptr<dbcompiler::Table> output;
  local.execute(groupby_test::make_key_value_table(keys, values, stream()), output, stream(), mr());

  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->num_rows(), 2u);
  auto const results = groupby_test::read_results(*output, stream());
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].key, 2);
  EXPECT_EQ(results[0].sum, 60);
  EXPECT_EQ(results[0].count, 2);
  EXPECT_EQ(results[1].key, 4);
  EXPECT_EQ(results[1].sum, 60);
  EXPECT_EQ(results[1].count, 1);
}

TEST_F(LocalGroupbyTest, StringKeyUsesInputColumnMapping)
{
  auto code = groupby_test::make_mapped_string_local_code();
  dbcompiler::test::compile(code);
  dbcompiler::LocalGroupbyOperator local(&code,
                                         groupby_test::agg_state_size,
                                         groupby_test::mapped_string_key_input_column_indices(),
                                         groupby_test::string_key_types(),
                                         groupby_test::output_agg_types());

  std::vector<std::string> const keys = {"zeta_long_string_key",
                                         "alpha_long_string_key",
                                         "zeta_long_string_key",
                                         "beta_long_string_key",
                                         "alpha_long_string_key"};
  std::vector<int64_t> const values   = {10, 20, 30, 40, 50};

  std::unique_ptr<dbcompiler::Table> output;
  local.execute(groupby_test::make_mapped_string_value_table(keys, values, stream(), mr()),
                output,
                stream(),
                mr());

  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->num_rows(), 3u);
  auto const results = groupby_test::read_string_results(*output, stream(), mr());
  ASSERT_EQ(results.size(), 3u);
  EXPECT_EQ(results[0].key, "alpha_long_string_key");
  EXPECT_EQ(results[0].sum, 70);
  EXPECT_EQ(results[0].count, 2);
  EXPECT_EQ(results[1].key, "beta_long_string_key");
  EXPECT_EQ(results[1].sum, 40);
  EXPECT_EQ(results[1].count, 1);
  EXPECT_EQ(results[2].key, "zeta_long_string_key");
  EXPECT_EQ(results[2].sum, 40);
  EXPECT_EQ(results[2].count, 2);
}

}  // namespace
