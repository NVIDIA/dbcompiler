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
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/types.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

namespace groupby_test = dbcompiler::test::groupby;

class GroupbyChainTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

TEST_F(GroupbyChainTest, LocalThenGlobalSum)
{
  auto local_code  = groupby_test::make_local_code();
  auto global_code = groupby_test::make_global_partial_code();
  dbcompiler::test::compile(local_code);
  dbcompiler::test::compile(global_code);
  dbcompiler::LocalGroupbyOperator local(&local_code,
                                         groupby_test::agg_state_size,
                                         groupby_test::key_input_column_indices(),
                                         groupby_test::key_types(),
                                         groupby_test::output_agg_types());
  dbcompiler::GlobalGroupbyResultOperator global(&global_code,
                                                 groupby_test::agg_state_size,
                                                 groupby_test::key_input_column_indices(),
                                                 groupby_test::key_types(),
                                                 groupby_test::output_agg_types(),
                                                 false);

  std::unique_ptr<dbcompiler::Table> output;
  std::unique_ptr<dbcompiler::Table> partial;
  local.execute(
    groupby_test::make_key_value_table({1, 2, 1}, {10, 20, 30}, stream()), partial, stream(), mr());
  global.execute(std::move(partial), output, stream(), mr());

  local.execute(
    groupby_test::make_key_value_table({2, 3, 1}, {40, 50, 60}, stream()), partial, stream(), mr());
  global.execute(std::move(partial), output, stream(), mr());

  global.finalize(stream(), mr());
  auto result = global.release_result();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 3u);

  auto const results = groupby_test::read_results(*result, stream());
  ASSERT_EQ(results.size(), 3u);
  EXPECT_EQ(results[0].key, 1);
  EXPECT_EQ(results[0].sum, 100);
  EXPECT_EQ(results[0].count, 3);
  EXPECT_EQ(results[1].key, 2);
  EXPECT_EQ(results[1].sum, 60);
  EXPECT_EQ(results[1].count, 2);
  EXPECT_EQ(results[2].key, 3);
  EXPECT_EQ(results[2].sum, 50);
  EXPECT_EQ(results[2].count, 1);
}

TEST_F(GroupbyChainTest, PreaggLocalThenGlobalSum)
{
  auto local_code  = groupby_test::make_local_code(/*use_preagg=*/true);
  auto global_code = groupby_test::make_global_partial_code();
  dbcompiler::test::compile(local_code);
  dbcompiler::test::compile(global_code);
  dbcompiler::LocalGroupbyOperator local(&local_code,
                                         groupby_test::agg_state_size,
                                         groupby_test::key_input_column_indices(),
                                         groupby_test::key_types(),
                                         groupby_test::output_agg_types());
  dbcompiler::GlobalGroupbyResultOperator global(&global_code,
                                                 groupby_test::agg_state_size,
                                                 groupby_test::key_input_column_indices(),
                                                 groupby_test::key_types(),
                                                 groupby_test::output_agg_types(),
                                                 false);

  constexpr dbcompiler::SizeType num_rows = 4096;
  std::vector<int32_t> keys(num_rows);
  std::vector<int64_t> values(num_rows, 1);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    keys[row_idx] = static_cast<int32_t>(row_idx % 4);
  }

  std::unique_ptr<dbcompiler::Table> partial;
  std::unique_ptr<dbcompiler::Table> output;
  local.execute(
    groupby_test::make_key_value_table(keys, values, stream()), partial, stream(), mr());
  global.execute(std::move(partial), output, stream(), mr());
  global.finalize(stream(), mr());

  auto result = global.release_result();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 4u);

  auto const results = groupby_test::read_results(*result, stream());
  ASSERT_EQ(results.size(), 4u);
  for (dbcompiler::SizeType group_idx = 0; group_idx < 4; ++group_idx) {
    EXPECT_EQ(results[group_idx].key, static_cast<int32_t>(group_idx));
    EXPECT_EQ(results[group_idx].sum, num_rows / 4);
    EXPECT_EQ(results[group_idx].count, num_rows / 4);
  }
}

TEST_F(GroupbyChainTest, MappedStringKeyChain)
{
  auto local_code  = groupby_test::make_mapped_string_local_code();
  auto global_code = groupby_test::make_string_global_partial_code();
  dbcompiler::test::compile(local_code);
  dbcompiler::test::compile(global_code);
  dbcompiler::LocalGroupbyOperator local(&local_code,
                                         groupby_test::agg_state_size,
                                         groupby_test::mapped_string_key_input_column_indices(),
                                         groupby_test::string_key_types(),
                                         groupby_test::output_agg_types());
  dbcompiler::GlobalGroupbyResultOperator global(&global_code,
                                                 groupby_test::agg_state_size,
                                                 groupby_test::string_key_input_column_indices(),
                                                 groupby_test::string_key_types(),
                                                 groupby_test::output_agg_types(),
                                                 false);

  std::unique_ptr<dbcompiler::Table> output;
  std::unique_ptr<dbcompiler::Table> partial;
  local.execute(groupby_test::make_mapped_string_value_table(
                  {"zeta_long_string_key", "alpha_long_string_key", "zeta_long_string_key"},
                  {10, 20, 30},
                  stream(),
                  mr()),
                partial,
                stream(),
                mr());
  global.execute(std::move(partial), output, stream(), mr());

  local.execute(groupby_test::make_mapped_string_value_table(
                  {"beta_long_string_key", "alpha_long_string_key"}, {40, 50}, stream(), mr()),
                partial,
                stream(),
                mr());
  global.execute(std::move(partial), output, stream(), mr());

  global.finalize(stream(), mr());
  auto result = global.release_result();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 3u);

  auto const results = groupby_test::read_string_results(*result, stream(), mr());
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
