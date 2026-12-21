/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compile_utilities.hpp"
#include "groupby_test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/types.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace {

namespace groupby_test = dbcompiler::test::groupby;

static_assert(!std::is_base_of_v<dbcompiler::ResultSink, dbcompiler::GlobalGroupbyOperator>);
static_assert(
  !std::is_base_of_v<dbcompiler::ResultSink, dbcompiler::GlobalGroupbyRetainedOperator>);
static_assert(std::is_base_of_v<dbcompiler::ResultSink, dbcompiler::GlobalGroupbyResultOperator>);

class GlobalGroupbyTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

TEST_F(GlobalGroupbyTest, SingleRawChunkDeduplicates)
{
  auto code = groupby_test::make_global_raw_code();
  dbcompiler::test::compile(code);
  dbcompiler::GlobalGroupbyResultOperator global(&code,
                                                 groupby_test::agg_state_size,
                                                 groupby_test::key_input_column_indices(),
                                                 groupby_test::key_types(),
                                                 groupby_test::output_agg_types(),
                                                 false);

  std::unique_ptr<dbcompiler::Table> output;
  global.execute(groupby_test::make_key_value_table({1, 2, 1, 2}, {10, 20, 30, 40}, stream()),
                 output,
                 stream(),
                 mr());
  EXPECT_EQ(output, nullptr);

  global.finalize(stream(), mr());
  auto result = global.release_result();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 2u);

  auto const results = groupby_test::read_results(*result, stream());
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].key, 1);
  EXPECT_EQ(results[0].sum, 40);
  EXPECT_EQ(results[0].count, 2);
  EXPECT_EQ(results[1].key, 2);
  EXPECT_EQ(results[1].sum, 60);
  EXPECT_EQ(results[1].count, 2);
}

TEST_F(GlobalGroupbyTest, TwoRawChunks)
{
  auto code = groupby_test::make_global_raw_code();
  dbcompiler::test::compile(code);
  dbcompiler::GlobalGroupbyResultOperator global(&code,
                                                 groupby_test::agg_state_size,
                                                 groupby_test::key_input_column_indices(),
                                                 groupby_test::key_types(),
                                                 groupby_test::output_agg_types(),
                                                 false);

  std::unique_ptr<dbcompiler::Table> output;
  global.execute(
    groupby_test::make_key_value_table({1, 2}, {10, 20}, stream()), output, stream(), mr());
  global.execute(
    groupby_test::make_key_value_table({1, 3}, {30, 40}, stream()), output, stream(), mr());

  global.finalize(stream(), mr());
  auto result = global.release_result();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 3u);

  auto const results = groupby_test::read_results(*result, stream());
  ASSERT_EQ(results.size(), 3u);
  EXPECT_EQ(results[0].key, 1);
  EXPECT_EQ(results[0].sum, 40);
  EXPECT_EQ(results[0].count, 2);
  EXPECT_EQ(results[1].key, 2);
  EXPECT_EQ(results[1].sum, 20);
  EXPECT_EQ(results[1].count, 1);
  EXPECT_EQ(results[2].key, 3);
  EXPECT_EQ(results[2].sum, 40);
  EXPECT_EQ(results[2].count, 1);
}

TEST_F(GlobalGroupbyTest, RejectsCardinalityUpperBoundCapacityOverflow)
{
  dbcompiler::GlobalGroupbyCodeContainer code = groupby_test::make_global_raw_code();
  dbcompiler::test::compile(code);
  dbcompiler::GlobalGroupbyResultOperator global(&code,
                                                 groupby_test::agg_state_size,
                                                 groupby_test::key_input_column_indices(),
                                                 groupby_test::key_types(),
                                                 groupby_test::output_agg_types(),
                                                 false,
                                                 std::numeric_limits<dbcompiler::SizeType>::max());

  std::unique_ptr<dbcompiler::Table> output;
  global.execute(groupby_test::make_key_value_table({1}, {10}, stream()), output, stream(), mr());

  EXPECT_THROW(global.finalize(stream(), mr()), dbcompiler::LogicError);
}

TEST_F(GlobalGroupbyTest, RequiresKeyInputColumnMapping)
{
  auto code = groupby_test::make_global_raw_code();
  dbcompiler::test::compile(code);
  EXPECT_THROW(dbcompiler::GlobalGroupbyResultOperator(&code,
                                                       groupby_test::agg_state_size,
                                                       {},
                                                       groupby_test::key_types(),
                                                       groupby_test::output_agg_types(),
                                                       false),
               dbcompiler::LogicError);
}

// A state is aligned to 8 bytes, or to 16 bytes when its size is a multiple of 16. Anything else
// would leave some states of an array misaligned.
TEST_F(GlobalGroupbyTest, RejectsStateSizeThatBreaksItsAlignment)
{
  auto code = groupby_test::make_global_raw_code();
  dbcompiler::test::compile(code);
  auto const make_operator = [&](dbcompiler::SizeType state_size,
                                 dbcompiler::SizeType state_alignment) {
    dbcompiler::GlobalGroupbyResultOperator global(&code,
                                                   state_size,
                                                   groupby_test::key_input_column_indices(),
                                                   groupby_test::key_types(),
                                                   groupby_test::output_agg_types(),
                                                   /*uses_rle_runs=*/false,
                                                   /*cardinality_upper_bound=*/0,
                                                   /*tile_rows=*/1024,
                                                   state_alignment);
  };
  EXPECT_NO_THROW(make_operator(32, 16));
  EXPECT_THROW(make_operator(24, 16), dbcompiler::LogicError);
  EXPECT_THROW(make_operator(32, 4), dbcompiler::LogicError);
  EXPECT_THROW(make_operator(32, 32), dbcompiler::LogicError);
}

TEST_F(GlobalGroupbyTest, RejectsMismatchedCodeAndOperatorOutputModes)
{
  auto code = groupby_test::make_global_raw_code();
  EXPECT_THROW(dbcompiler::GlobalGroupbyRetainedOperator(&code,
                                                         groupby_test::agg_state_size,
                                                         groupby_test::key_input_column_indices(),
                                                         groupby_test::key_types(),
                                                         groupby_test::output_agg_types(),
                                                         false),
               dbcompiler::LogicError);
}

TEST_F(GlobalGroupbyTest, RejectsMismatchedKeyInputColumnType)
{
  auto code = groupby_test::make_global_raw_code();
  dbcompiler::test::compile(code);
  dbcompiler::GlobalGroupbyResultOperator global(&code,
                                                 groupby_test::agg_state_size,
                                                 {1},
                                                 groupby_test::key_types(),
                                                 groupby_test::output_agg_types(),
                                                 false);

  std::unique_ptr<dbcompiler::Table> output;
  EXPECT_THROW(
    global.execute(groupby_test::make_key_value_table({1}, {10}, stream()), output, stream(), mr()),
    dbcompiler::LogicError);
}

TEST_F(GlobalGroupbyTest, FinalizeAndReleaseAreSingleUse)
{
  auto code = groupby_test::make_global_raw_code();
  dbcompiler::test::compile(code);
  dbcompiler::GlobalGroupbyResultOperator global(&code,
                                                 groupby_test::agg_state_size,
                                                 groupby_test::key_input_column_indices(),
                                                 groupby_test::key_types(),
                                                 groupby_test::output_agg_types(),
                                                 false);

  std::unique_ptr<dbcompiler::Table> output;
  global.execute(groupby_test::make_key_value_table({1}, {10}, stream()), output, stream(), mr());
  global.finalize(stream(), mr());
  auto result = global.release_result();
  ASSERT_NE(result, nullptr);

  EXPECT_THROW(global.finalize(stream(), mr()), dbcompiler::LogicError);
  EXPECT_THROW(
    {
      auto ignored_result = global.release_result();
      (void)ignored_result;
    },
    dbcompiler::LogicError);
  EXPECT_THROW(
    global.execute(groupby_test::make_key_value_table({2}, {20}, stream()), output, stream(), mr()),
    dbcompiler::LogicError);
}

TEST_F(GlobalGroupbyTest, StringKeyUsesInputColumnMapping)
{
  auto code = groupby_test::make_mapped_string_global_raw_code();
  dbcompiler::test::compile(code);
  dbcompiler::GlobalGroupbyResultOperator global(
    &code,
    groupby_test::agg_state_size,
    groupby_test::mapped_string_key_input_column_indices(),
    groupby_test::string_key_types(),
    groupby_test::output_agg_types(),
    false);

  std::unique_ptr<dbcompiler::Table> output;
  global.execute(groupby_test::make_mapped_string_value_table(
                   {"zeta_long_string_key", "alpha_long_string_key"}, {10, 20}, stream(), mr()),
                 output,
                 stream(),
                 mr());
  global.execute(groupby_test::make_mapped_string_value_table(
                   {"alpha_long_string_key", "beta_long_string_key", "zeta_long_string_key"},
                   {30, 40, 50},
                   stream(),
                   mr()),
                 output,
                 stream(),
                 mr());

  global.finalize(stream(), mr());
  auto result = global.release_result();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 3u);

  auto const results = groupby_test::read_string_results(*result, stream(), mr());
  ASSERT_EQ(results.size(), 3u);
  EXPECT_EQ(results[0].key, "alpha_long_string_key");
  EXPECT_EQ(results[0].sum, 50);
  EXPECT_EQ(results[0].count, 2);
  EXPECT_EQ(results[1].key, "beta_long_string_key");
  EXPECT_EQ(results[1].sum, 40);
  EXPECT_EQ(results[1].count, 1);
  EXPECT_EQ(results[2].key, "zeta_long_string_key");
  EXPECT_EQ(results[2].sum, 60);
  EXPECT_EQ(results[2].count, 2);
}

}  // namespace
