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
#include "join_test_utils.hpp"

#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/semi_join.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace {

namespace join = dbcompiler::test::join;

using dbcompiler::JoinBuildCodeContainer;
using dbcompiler::JoinBuildMultiChunkOperator;
using dbcompiler::JoinBuildSide;
using dbcompiler::NvrtcSource;
using dbcompiler::OperatorState;
using dbcompiler::SemiJoinBuildRightProbeCodeContainer;
using dbcompiler::SemiJoinBuildRightProbeOperator;
using dbcompiler::SizeType;
using dbcompiler::Table;

class SemiJoinBuildRightTest : public dbcompiler::test::TestWithRmm {
 protected:
  // Force CUDA primary-context creation (a runtime-API call) before the test body, so a code
  // container's JIT driver-API calls have a current context even when no table is built first.
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

// Drives a full build-right left semi join: builds the hash table over `right_chunks`, probes each
// left chunk, and returns the sorted logical values of column `value_col` from every matched left
// row (across all probe chunks). The build operator stays alive while output is gathered. The
// columns staged into the shared tile are whatever preload set the probe-side sources carry (see
// `join::with_preload`).
std::vector<int32_t> run_semi(
  NvrtcSource left_hasher,
  NvrtcSource right_hasher,
  NvrtcSource predicate,
  std::vector<std::unique_ptr<Table>> right_chunks,
  std::vector<std::unique_ptr<Table>> left_chunks,
  SizeType value_col,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr,
  bool enable_bloom_filter = false,
  SizeType tile_rows       = dbcompiler::semi_join_default_tma_preload_tile_rows)
{
  JoinBuildCodeContainer build_code(std::move(right_hasher), JoinBuildSide::right);
  dbcompiler::test::compile(build_code);
  JoinBuildMultiChunkOperator build(&build_code, {}, {}, enable_bloom_filter);
  std::unique_ptr<Table> ignored;
  for (auto& chunk : right_chunks) {
    build.execute(std::move(chunk), ignored, stream, mr);
  }
  build.finalize(stream, mr);

  SemiJoinBuildRightProbeCodeContainer probe_code(std::move(left_hasher), std::move(predicate));
  dbcompiler::test::compile(probe_code);
  SemiJoinBuildRightProbeOperator probe(&probe_code, &build, tile_rows);

  std::vector<int32_t> survivors;
  for (auto& chunk : left_chunks) {
    std::unique_ptr<Table> output;
    OperatorState const state = probe.execute(std::move(chunk), output, stream, mr);
    EXPECT_EQ(state, OperatorState::finished);
    std::vector<int32_t> const values =
      join::gather_pos_list_column<int32_t>(output->column(value_col), stream);
    survivors.insert(survivors.end(), values.begin(), values.end());
  }
  std::sort(survivors.begin(), survivors.end());
  return survivors;
}

std::vector<std::unique_ptr<Table>> one_chunk(std::unique_ptr<Table> table)
{
  std::vector<std::unique_ptr<Table>> chunks;
  chunks.push_back(std::move(table));
  return chunks;
}

TEST_F(SemiJoinBuildRightTest, BasicMatches)
{
  auto right = one_chunk(join::make_int32_table({{2, 4, 6}}, stream()));
  auto left  = one_chunk(
    join::make_int32_table({{1, 2, 3, 4, 5, 6, 7}, {10, 20, 30, 40, 50, 60, 70}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  /*value_col=*/1,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 40, 60}));
}

TEST_F(SemiJoinBuildRightTest, TmaPreloadAcrossTileBoundaryMatchesNoPreload)
{
  std::vector<int32_t> right_keys(64);
  std::iota(right_keys.begin(), right_keys.end(), 0);
  std::vector<int32_t> right_values(64);
  std::iota(right_values.begin(), right_values.end(), 1000);
  std::vector<int32_t> left_keys(300);
  std::vector<int32_t> left_values(300);
  for (int32_t row_idx = 0; row_idx < 300; ++row_idx) {
    left_keys[row_idx]   = row_idx % 100;
    left_values[row_idx] = row_idx;
  }

  auto run = [&](std::vector<SizeType> preload_columns, SizeType tile_rows) {
    auto right = one_chunk(join::make_int32_table({right_keys, right_values}, stream()));
    auto left  = one_chunk(join::make_int32_table({left_keys, left_values}, stream()));
    return run_semi(join::with_preload(join::int32_left_hasher(), preload_columns),
                    join::int32_right_hasher(),
                    join::with_preload(join::int32_equality_predicate(), preload_columns),
                    std::move(right),
                    std::move(left),
                    /*value_col=*/1,
                    stream(),
                    mr(),
                    /*enable_bloom_filter=*/false,
                    tile_rows);
  };

  auto const no_preload = run({}, dbcompiler::semi_join_default_tma_preload_tile_rows);
  auto const preloaded  = run({0}, 256);
  EXPECT_EQ(preloaded, no_preload);
}

TEST_F(SemiJoinBuildRightTest, NoMatch)
{
  auto right = one_chunk(join::make_int32_table({{100, 200}}, stream()));
  auto left  = one_chunk(join::make_int32_table({{1, 2, 3}, {10, 20, 30}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  1,
                                  stream(),
                                  mr());
  EXPECT_TRUE(survivors.empty());
}

// Duplicate build keys form a multimap run; a matching probe row must still be emitted exactly
// once.
TEST_F(SemiJoinBuildRightTest, DuplicateBuildKeysEmitProbeRowOnce)
{
  auto right = one_chunk(join::make_int32_table({{5, 5, 5}}, stream()));
  auto left  = one_chunk(join::make_int32_table({{5, 6}, {50, 60}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  1,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{50}));
}

TEST_F(SemiJoinBuildRightTest, EmptyBuildAllMiss)
{
  auto left = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*right_chunks=*/{},
                                  std::move(left),
                                  1,
                                  stream(),
                                  mr());
  EXPECT_TRUE(survivors.empty());
}

TEST_F(SemiJoinBuildRightTest, EmptyProbe)
{
  auto right = one_chunk(join::make_int32_table({{1, 2}}, stream()));
  auto left  = one_chunk(join::make_int32_table({{}, {}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  1,
                                  stream(),
                                  mr());
  EXPECT_TRUE(survivors.empty());
}

TEST_F(SemiJoinBuildRightTest, MultiChunkBuild)
{
  std::vector<std::unique_ptr<Table>> right;
  right.push_back(join::make_int32_table({{2, 4}}, stream()));
  right.push_back(join::make_int32_table({{6, 8}}, stream()));
  auto left = one_chunk(
    join::make_int32_table({{1, 2, 3, 4, 5, 6, 7, 8}, {10, 20, 30, 40, 50, 60, 70, 80}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  1,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 40, 60, 80}));
}

TEST_F(SemiJoinBuildRightTest, MultiChunkProbe)
{
  auto right = one_chunk(join::make_int32_table({{2, 4, 6}}, stream()));
  std::vector<std::unique_ptr<Table>> left;
  left.push_back(join::make_int32_table({{1, 2, 3}, {10, 20, 30}}, stream()));
  left.push_back(join::make_int32_table({{4, 5, 6}, {40, 50, 60}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  1,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 40, 60}));
}

// right.value > left.value residual, verifying the probe-side (left = probe) operand order.
TEST_F(SemiJoinBuildRightTest, ResidualPredicate)
{
  auto right = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));
  auto left  = one_chunk(join::make_int32_table({{1, 1, 2, 2}, {5, 15, 7, 25}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_residual_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  /*value_col=*/1,
                                  stream(),
                                  mr());
  // Matches: (k1,5) vs right(k1,10); (k2,7) vs right(k2,20). (k1,15) and (k2,25) fail right>left.
  EXPECT_EQ(survivors, (std::vector<int32_t>{5, 7}));
}

TEST_F(SemiJoinBuildRightTest, StringKeys)
{
  auto right = std::vector<std::unique_ptr<Table>>{};
  {
    std::vector<std::unique_ptr<dbcompiler::Column>> cols;
    cols.push_back(
      dbcompiler::test::make_string_column({"apple_pie", "cherry_cake"}, stream(), mr()));
    right.push_back(std::make_unique<Table>(2u, std::move(cols)));
  }
  auto left = one_chunk(join::make_string_id_table(
    {"apple_pie", "banana_bread", "cherry_cake", "date_roll"}, {1, 2, 3, 4}, stream(), mr()));

  auto const survivors = run_semi(join::string_left_hasher(),
                                  join::string_right_hasher(),
                                  join::string_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  /*value_col=*/1,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{1, 3}));
}

TEST_F(SemiJoinBuildRightTest, MultiColumnKey)
{
  auto right = one_chunk(join::make_int32_table({{1, 2}, {1, 2}}, stream()));
  auto left =
    one_chunk(join::make_int32_table({{1, 1, 2, 3}, {1, 9, 2, 3}, {10, 11, 12, 13}}, stream()));

  auto const survivors = run_semi(join::multi_column_left_hasher(),
                                  join::multi_column_right_hasher(),
                                  join::multi_column_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  /*value_col=*/2,
                                  stream(),
                                  mr());
  // (1,1) and (2,2) match; (1,9) and (3,3) do not.
  EXPECT_EQ(survivors, (std::vector<int32_t>{10, 12}));
}

// left.a + left.b == right.c: each side hashes a different column set/count.
TEST_F(SemiJoinBuildRightTest, CompositeExpressionKey)
{
  auto right = one_chunk(join::make_int32_table({{22, 33, 44}}, stream()));
  auto left =
    one_chunk(join::make_int32_table({{1, 2, 3}, {10, 20, 30}, {100, 200, 300}}, stream()));

  auto const survivors = run_semi(join::composite_left_hasher(),
                                  join::composite_right_hasher(),
                                  join::composite_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  /*value_col=*/2,
                                  stream(),
                                  mr());
  // Sums 11, 22, 33; right has 22, 33, 44 -> rows with sum 22 and 33 match.
  EXPECT_EQ(survivors, (std::vector<int32_t>{200, 300}));
}

// ---- Bloom filter coverage ----
// Enabling the build-side Bloom filter must not change results: it only short-circuits probe rows
// that cannot match. These mirror the bloom-off cases with the filter on.

TEST_F(SemiJoinBuildRightTest, BloomFilterBasicMatches)
{
  auto right = one_chunk(join::make_int32_table({{2, 4, 6}}, stream()));
  auto left  = one_chunk(
    join::make_int32_table({{1, 2, 3, 4, 5, 6, 7}, {10, 20, 30, 40, 50, 60, 70}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  /*value_col=*/1,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 40, 60}));
}

// Every probe key misses; the filter should reject them all and emit nothing.
TEST_F(SemiJoinBuildRightTest, BloomFilterNoMatch)
{
  auto right = one_chunk(join::make_int32_table({{100, 200}}, stream()));
  auto left  = one_chunk(join::make_int32_table({{1, 2, 3}, {10, 20, 30}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  1,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_TRUE(survivors.empty());
}

TEST_F(SemiJoinBuildRightTest, BloomFilterStringKeys)
{
  auto right = std::vector<std::unique_ptr<Table>>{};
  {
    std::vector<std::unique_ptr<dbcompiler::Column>> cols;
    cols.push_back(
      dbcompiler::test::make_string_column({"apple_pie", "cherry_cake"}, stream(), mr()));
    right.push_back(std::make_unique<Table>(2u, std::move(cols)));
  }
  auto left = one_chunk(join::make_string_id_table(
    {"apple_pie", "banana_bread", "cherry_cake", "date_roll"}, {1, 2, 3, 4}, stream(), mr()));

  auto const survivors = run_semi(join::string_left_hasher(),
                                  join::string_right_hasher(),
                                  join::string_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  /*value_col=*/1,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_EQ(survivors, (std::vector<int32_t>{1, 3}));
}

TEST_F(SemiJoinBuildRightTest, BloomFilterMultiColumnKey)
{
  auto right = one_chunk(join::make_int32_table({{1, 2}, {1, 2}}, stream()));
  auto left =
    one_chunk(join::make_int32_table({{1, 1, 2, 3}, {1, 9, 2, 3}, {10, 11, 12, 13}}, stream()));

  auto const survivors = run_semi(join::multi_column_left_hasher(),
                                  join::multi_column_right_hasher(),
                                  join::multi_column_equality_predicate(),
                                  std::move(right),
                                  std::move(left),
                                  /*value_col=*/2,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_EQ(survivors, (std::vector<int32_t>{10, 12}));
}

}  // namespace
