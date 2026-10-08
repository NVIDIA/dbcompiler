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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/semi_join.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace {

namespace join = dbcompiler::test::join;

using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::JoinBuildCodeContainer;
using dbcompiler::JoinBuildMultiChunkOperator;
using dbcompiler::JoinBuildSide;
using dbcompiler::NvrtcSource;
using dbcompiler::OperatorState;
using dbcompiler::SemiJoinBuildLeftEmitOperator;
using dbcompiler::SemiJoinBuildLeftProbeCodeContainer;
using dbcompiler::SemiJoinBuildLeftProbeOperator;
using dbcompiler::SizeType;
using dbcompiler::Table;

class SemiJoinBuildLeftTest : public dbcompiler::test::TestWithRmm {
 protected:
  // Force CUDA primary-context creation (a runtime-API call) before the test body, so a code
  // container's JIT driver-API calls have a current context even when no table is built first.
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

std::vector<std::unique_ptr<Table>> one_chunk(std::unique_ptr<Table> table)
{
  std::vector<std::unique_ptr<Table>> chunks;
  chunks.push_back(std::move(table));
  return chunks;
}

// Drives a full build-left left semi join: builds the hash table over the left (build) chunks,
// marks matches by probing every right chunk, then drives the emit source to exhaustion. Returns
// the sorted logical values of the projected output column `value_col` across all emitted chunks.
// The build operator and probe sink stay alive while output is gathered.
std::vector<int32_t> run_semi(
  NvrtcSource left_hasher,
  NvrtcSource right_hasher,
  NvrtcSource predicate,
  std::vector<SizeType> left_output_cols,
  std::vector<DataType> left_output_types,
  std::vector<std::unique_ptr<Table>> left_chunks,
  std::vector<std::unique_ptr<Table>> right_chunks,
  SizeType value_col,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr,
  bool enable_bloom_filter = false,
  SizeType tile_rows       = dbcompiler::semi_join_default_tma_preload_tile_rows)
{
  JoinBuildCodeContainer build_code(std::move(left_hasher), JoinBuildSide::left);
  dbcompiler::test::compile(build_code);
  JoinBuildMultiChunkOperator build(
    &build_code, std::move(left_output_cols), std::move(left_output_types), enable_bloom_filter);
  std::unique_ptr<Table> ignored;
  for (auto& chunk : left_chunks) {
    build.execute(std::move(chunk), ignored, stream, mr);
  }
  build.finalize(stream, mr);

  SemiJoinBuildLeftProbeCodeContainer probe_code(std::move(right_hasher), std::move(predicate));
  dbcompiler::test::compile(probe_code);
  SemiJoinBuildLeftProbeOperator probe(&probe_code, &build, tile_rows);
  for (auto& chunk : right_chunks) {
    std::unique_ptr<Table> probe_output;
    OperatorState const state = probe.execute(std::move(chunk), probe_output, stream, mr);
    EXPECT_EQ(state, OperatorState::finished);
    EXPECT_EQ(probe_output, nullptr);
  }

  SemiJoinBuildLeftEmitOperator emit(&build, &probe);
  std::vector<int32_t> survivors;
  while (true) {
    std::unique_ptr<Table> output;
    OperatorState const state = emit.execute(nullptr, output, stream, mr);
    if (output != nullptr) {
      std::vector<int32_t> const values =
        join::gather_pos_list_column<int32_t>(output->column(value_col), stream);
      survivors.insert(survivors.end(), values.begin(), values.end());
    }
    if (state == OperatorState::finished) { break; }
  }
  std::sort(survivors.begin(), survivors.end());
  return survivors;
}

std::vector<DataType> int32_type() { return {DataType{DataType::INT32}}; }

TEST_F(SemiJoinBuildLeftTest, BasicMatches)
{
  auto left  = one_chunk(join::make_int32_table({{1, 2, 3, 4}, {10, 20, 30, 40}}, stream()));
  auto right = one_chunk(join::make_int32_table({{2, 4, 6}}, stream()));

  // Emit both left columns; verify the id column (col 1 of the projected output).
  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{0, 1},
                                  {DataType{DataType::INT32}, DataType{DataType::INT32}},
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/1,
                                  stream(),
                                  mr());
  // Left rows with key 2 and 4 have a right match; key 6 exists only on the right.
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 40}));
}

// Many right rows matching one left row must emit that left row exactly once (idempotent marking).
TEST_F(SemiJoinBuildLeftTest, ManyProbeRowsOneBuildRowEmittedOnce)
{
  auto left  = one_chunk(join::make_int32_table({{7}, {77}}, stream()));
  auto right = one_chunk(join::make_int32_table({{7, 7, 7, 7}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{77}));
}

// One right row matching several duplicate-key left rows must mark all of them (the kernel does not
// break on the first match).
TEST_F(SemiJoinBuildLeftTest, MarkAllDuplicateBuildKeys)
{
  auto left  = one_chunk(join::make_int32_table({{5, 5, 9}, {50, 51, 90}}, stream()));
  auto right = one_chunk(join::make_int32_table({{5}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{50, 51}));
}

TEST_F(SemiJoinBuildLeftTest, MultiChunkLeft)
{
  std::vector<std::unique_ptr<Table>> left;
  left.push_back(join::make_int32_table({{1, 2}, {10, 20}}, stream()));
  left.push_back(join::make_int32_table({{3, 4}, {30, 40}}, stream()));
  auto right = one_chunk(join::make_int32_table({{2, 3}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  // Match spans both build chunks: id 20 (chunk 0) and id 30 (chunk 1).
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 30}));
}

TEST_F(SemiJoinBuildLeftTest, EmptyBuild)
{
  auto right = one_chunk(join::make_int32_table({{1, 2}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  /*left_chunks=*/{},
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_TRUE(survivors.empty());
}

// No right rows are probed, so the mask is never even allocated; emit must treat that as no
// matches.
TEST_F(SemiJoinBuildLeftTest, EmptyProbe)
{
  auto left = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  /*right_chunks=*/{},
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_TRUE(survivors.empty());
}

// right.value > left.value residual with the right input as probe.
TEST_F(SemiJoinBuildLeftTest, ResidualPredicate)
{
  auto left  = one_chunk(join::make_int32_table({{1, 1, 2}, {5, 15, 7}}, stream()));
  auto right = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_residual_predicate(join::ProbeSide::right),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  // Left (build) rows kept where some right row shares the key and has a greater value:
  // (k1,5) vs right(k1,10); (k2,7) vs right(k2,20). (k1,15) fails 10>15.
  EXPECT_EQ(survivors, (std::vector<int32_t>{5, 7}));
}

TEST_F(SemiJoinBuildLeftTest, TmaPreloadAcrossTileBoundaryMatchesNoPreload)
{
  std::vector<int32_t> left_keys(64);
  std::iota(left_keys.begin(), left_keys.end(), 0);
  std::vector<int32_t> left_values(64);
  std::iota(left_values.begin(), left_values.end(), 1000);
  std::vector<int32_t> right_keys(300);
  for (int32_t row_idx = 0; row_idx < 300; ++row_idx) {
    right_keys[row_idx] = row_idx % 100;
  }

  auto run = [&](std::vector<SizeType> preload_columns, SizeType tile_rows) {
    auto left  = one_chunk(join::make_int32_table({left_keys, left_values}, stream()));
    auto right = one_chunk(join::make_int32_table({right_keys}, stream()));
    return run_semi(join::int32_left_hasher(),
                    join::with_preload(join::int32_right_hasher(), preload_columns),
                    join::with_preload(join::int32_equality_predicate(), preload_columns),
                    /*left_output_cols=*/{1},
                    int32_type(),
                    std::move(left),
                    std::move(right),
                    /*value_col=*/0,
                    stream(),
                    mr(),
                    /*enable_bloom_filter=*/false,
                    tile_rows);
  };

  auto const no_preload = run({}, dbcompiler::semi_join_default_tma_preload_tile_rows);
  auto const preloaded  = run({0}, 256);
  EXPECT_EQ(preloaded, no_preload);
  EXPECT_FALSE(no_preload.empty());
}

TEST_F(SemiJoinBuildLeftTest, StringKeys)
{
  auto left = one_chunk(join::make_string_id_table(
    {"apple_pie", "banana_bread", "cherry_cake"}, {1, 2, 3}, stream(), mr()));

  std::vector<std::unique_ptr<Column>> right_cols;
  right_cols.push_back(
    dbcompiler::test::make_string_column({"apple_pie", "cherry_cake", "fig_tart"}, stream(), mr()));
  auto right = one_chunk(std::make_unique<Table>(3u, std::move(right_cols)));

  auto const survivors = run_semi(join::string_left_hasher(),
                                  join::string_right_hasher(),
                                  join::string_equality_predicate(),
                                  /*left_output_cols=*/{1},  // emit the id column only
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{1, 3}));
}

// The emit source streams one output chunk per build chunk, returning has_more_output until the
// last chunk (finished), then a terminal null output. The build operator outlives this consumption.
TEST_F(SemiJoinBuildLeftTest, EmitSourceSequence)
{
  JoinBuildCodeContainer build_code(join::int32_left_hasher(), JoinBuildSide::left);
  dbcompiler::test::compile(build_code);
  JoinBuildMultiChunkOperator build(&build_code, {1}, int32_type());
  std::unique_ptr<Table> ignored;
  build.execute(join::make_int32_table({{1, 2}, {10, 20}}, stream()), ignored, stream(), mr());
  build.execute(join::make_int32_table({{3}, {30}}, stream()), ignored, stream(), mr());
  build.execute(join::make_int32_table({{4, 5}, {40, 50}}, stream()), ignored, stream(), mr());
  build.finalize(stream(), mr());

  SemiJoinBuildLeftProbeCodeContainer probe_code(join::int32_right_hasher(),
                                                 join::int32_equality_predicate());
  dbcompiler::test::compile(probe_code);
  SemiJoinBuildLeftProbeOperator probe(&probe_code, &build);
  std::unique_ptr<Table> probe_output;
  probe.execute(join::make_int32_table({{2, 3, 5}}, stream()), probe_output, stream(), mr());

  SemiJoinBuildLeftEmitOperator emit(&build, &probe);

  // One output chunk per build chunk, in order; has_more_output until the last build chunk.
  std::vector<std::vector<int32_t>> per_chunk;
  std::vector<OperatorState> states;
  for (int chunk_idx = 0; chunk_idx < 3; ++chunk_idx) {
    std::unique_ptr<Table> output;
    states.push_back(emit.execute(nullptr, output, stream(), mr()));
    ASSERT_NE(output, nullptr);
    per_chunk.push_back(join::gather_pos_list_column<int32_t>(output->column(0), stream()));
  }

  EXPECT_EQ(states[0], OperatorState::has_more_output);
  EXPECT_EQ(states[1], OperatorState::has_more_output);
  EXPECT_EQ(states[2], OperatorState::finished);

  // chunk 0 (keys 1,2) -> key 2 matched -> id 20; chunk 1 (key 3) -> id 30; chunk 2 (keys 4,5)
  // -> 50.
  EXPECT_EQ(per_chunk[0], (std::vector<int32_t>{20}));
  EXPECT_EQ(per_chunk[1], (std::vector<int32_t>{30}));
  EXPECT_EQ(per_chunk[2], (std::vector<int32_t>{50}));

  // A call past exhaustion yields a terminal null output and finished.
  std::unique_ptr<Table> terminal;
  OperatorState const terminal_state = emit.execute(nullptr, terminal, stream(), mr());
  EXPECT_EQ(terminal, nullptr);
  EXPECT_EQ(terminal_state, OperatorState::finished);
}

// Lookup-state release must not invalidate the buffered rows and output metadata used by build-left
// emission. It must also make accidental reuse of the released hash table fail explicitly.
TEST_F(SemiJoinBuildLeftTest, EmitStillWorksAfterExecutionStateRelease)
{
  JoinBuildCodeContainer build_code(join::int32_left_hasher(), JoinBuildSide::left);
  dbcompiler::test::compile(build_code);
  JoinBuildMultiChunkOperator build(&build_code, {1}, int32_type());
  std::unique_ptr<Table> ignored;
  build.execute(
    join::make_int32_table({{1, 2, 3, 4}, {10, 20, 30, 40}}, stream()), ignored, stream(), mr());
  build.finalize(stream(), mr());

  SemiJoinBuildLeftProbeCodeContainer probe_code(join::int32_right_hasher(),
                                                 join::int32_equality_predicate());
  dbcompiler::test::compile(probe_code);
  SemiJoinBuildLeftProbeOperator probe(&probe_code, &build);
  std::unique_ptr<Table> probe_output;
  probe.execute(join::make_int32_table({{2, 4, 6}}, stream()), probe_output, stream(), mr());

  build.release_execution_state();
  EXPECT_THROW((void)build.slots(), dbcompiler::LogicError);

  SemiJoinBuildLeftEmitOperator emit(&build, &probe);
  std::vector<int32_t> survivors;
  while (true) {
    std::unique_ptr<Table> output;
    OperatorState const state = emit.execute(nullptr, output, stream(), mr());
    if (output != nullptr) {
      std::vector<int32_t> const values =
        join::gather_pos_list_column<int32_t>(output->column(0), stream());
      survivors.insert(survivors.end(), values.begin(), values.end());
    }
    if (state == OperatorState::finished) { break; }
  }
  std::sort(survivors.begin(), survivors.end());
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 40}));
}

// ---- Bloom filter coverage ----
// The build-side Bloom filter only rejects probe rows that cannot match, so enabling it must not
// change results. These mirror the bloom-off cases above with the filter turned on.

TEST_F(SemiJoinBuildLeftTest, BloomFilterBasicMatches)
{
  auto left  = one_chunk(join::make_int32_table({{1, 2, 3, 4}, {10, 20, 30, 40}}, stream()));
  auto right = one_chunk(join::make_int32_table({{2, 4, 6}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 40}));
}

// Most probe keys miss the build entirely, so the Bloom filter rejects them before the hash walk;
// the few matching keys must still be emitted exactly as without the filter.
TEST_F(SemiJoinBuildLeftTest, BloomFilterManyMissesRejected)
{
  auto left  = one_chunk(join::make_int32_table({{2, 3, 5}, {20, 30, 50}}, stream()));
  auto right = one_chunk(join::make_int32_table({{100, 200, 2, 300, 400, 5, 600, 700}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 50}));
}

TEST_F(SemiJoinBuildLeftTest, BloomFilterStringKeys)
{
  auto left = one_chunk(join::make_string_id_table(
    {"apple_pie", "banana_bread", "cherry_cake"}, {1, 2, 3}, stream(), mr()));

  std::vector<std::unique_ptr<Column>> right_cols;
  right_cols.push_back(
    dbcompiler::test::make_string_column({"apple_pie", "cherry_cake", "fig_tart"}, stream(), mr()));
  auto right = one_chunk(std::make_unique<Table>(3u, std::move(right_cols)));

  auto const survivors = run_semi(join::string_left_hasher(),
                                  join::string_right_hasher(),
                                  join::string_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_EQ(survivors, (std::vector<int32_t>{1, 3}));
}

TEST_F(SemiJoinBuildLeftTest, BloomFilterMultiChunkLeft)
{
  std::vector<std::unique_ptr<Table>> left;
  left.push_back(join::make_int32_table({{1, 2}, {10, 20}}, stream()));
  left.push_back(join::make_int32_table({{3, 4}, {30, 40}}, stream()));
  auto right = one_chunk(join::make_int32_table({{2, 3}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_EQ(survivors, (std::vector<int32_t>{20, 30}));
}

// An empty build allocates no filter (total_build_rows == 0); probing must still behave (all miss).
TEST_F(SemiJoinBuildLeftTest, BloomFilterEmptyBuild)
{
  auto right = one_chunk(join::make_int32_table({{1, 2}}, stream()));

  auto const survivors = run_semi(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  /*left_chunks=*/{},
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/true);
  EXPECT_TRUE(survivors.empty());
}

}  // namespace
