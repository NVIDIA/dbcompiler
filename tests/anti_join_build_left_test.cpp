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

#include "join_test_utils.hpp"

#include <dbcompiler/operator/anti_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

namespace {

namespace join = dbcompiler::test::join;

using dbcompiler::AntiJoinBuildLeftEmitOperator;
using dbcompiler::AntiJoinBuildLeftProbeCodeContainer;
using dbcompiler::AntiJoinBuildLeftProbeOperator;
using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::JoinBuildCodeContainer;
using dbcompiler::JoinBuildMultiChunkOperator;
using dbcompiler::JoinBuildSide;
using dbcompiler::NvrtcSource;
using dbcompiler::OperatorState;
using dbcompiler::SizeType;
using dbcompiler::Table;

class AntiJoinBuildLeftTest : public dbcompiler::test::TestWithRmm {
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

// Drives a full build-left left anti join: builds the hash table over the left (build) chunks,
// marks matches by probing every right chunk, then drives the emit source to exhaustion. Returns
// the sorted logical values of the projected output column `value_col` across all emitted chunks --
// the left rows that no right row matched. The build operator and probe sink stay alive while
// output is gathered.
std::vector<int32_t> run_anti(NvrtcSource left_hasher,
                              NvrtcSource right_hasher,
                              NvrtcSource predicate,
                              std::vector<SizeType> left_output_cols,
                              std::vector<DataType> left_output_types,
                              std::vector<std::unique_ptr<Table>> left_chunks,
                              std::vector<std::unique_ptr<Table>> right_chunks,
                              SizeType value_col,
                              rmm::cuda_stream_view stream,
                              rmm::device_async_resource_ref mr,
                              bool enable_bloom_filter = false)
{
  JoinBuildCodeContainer build_code(std::move(left_hasher), JoinBuildSide::left);
  build_code.compile();
  JoinBuildMultiChunkOperator build(
    &build_code, std::move(left_output_cols), std::move(left_output_types), enable_bloom_filter);
  std::unique_ptr<Table> ignored;
  for (auto& chunk : left_chunks) {
    build.execute(std::move(chunk), ignored, stream, mr);
  }
  build.finalize(stream, mr);

  AntiJoinBuildLeftProbeCodeContainer probe_code(std::move(right_hasher), std::move(predicate));
  probe_code.compile();
  AntiJoinBuildLeftProbeOperator probe(&probe_code, &build);
  for (auto& chunk : right_chunks) {
    std::unique_ptr<Table> probe_output;
    OperatorState const state = probe.execute(std::move(chunk), probe_output, stream, mr);
    EXPECT_EQ(state, OperatorState::finished);
    EXPECT_EQ(probe_output, nullptr);
  }

  AntiJoinBuildLeftEmitOperator emit(&build, &probe);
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

// Complement of the semi BasicMatches: left keys 1..4 against right {2,4,6} keep the unmatched left
// rows (keys 1 and 3).
TEST_F(AntiJoinBuildLeftTest, BasicNonMatches)
{
  auto left  = one_chunk(join::make_int32_table({{1, 2, 3, 4}, {10, 20, 30, 40}}, stream()));
  auto right = one_chunk(join::make_int32_table({{2, 4, 6}}, stream()));

  // Emit both left columns; verify the id column (col 1 of the projected output).
  auto const survivors = run_anti(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{0, 1},
                                  {DataType{DataType::INT32}, DataType{DataType::INT32}},
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/1,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{10, 30}));
}

// Several right rows match the same left row; that build row is excluded, the unmatched one is
// kept.
TEST_F(AntiJoinBuildLeftTest, MatchedBuildRowExcluded)
{
  auto left  = one_chunk(join::make_int32_table({{7, 8}, {77, 88}}, stream()));
  auto right = one_chunk(join::make_int32_table({{7, 7, 7}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{88}));
}

// One right row matches several duplicate-key left rows (the kernel marks all of them); the
// remaining unmatched build row survives.
TEST_F(AntiJoinBuildLeftTest, AllDuplicateBuildKeysMarked)
{
  auto left  = one_chunk(join::make_int32_table({{5, 5, 9}, {50, 51, 90}}, stream()));
  auto right = one_chunk(join::make_int32_table({{5}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{90}));
}

TEST_F(AntiJoinBuildLeftTest, MultiChunkLeft)
{
  std::vector<std::unique_ptr<Table>> left;
  left.push_back(join::make_int32_table({{1, 2}, {10, 20}}, stream()));
  left.push_back(join::make_int32_table({{3, 4}, {30, 40}}, stream()));
  auto right = one_chunk(join::make_int32_table({{2, 3}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  // Unmatched rows span both build chunks: id 10 (chunk 0, key 1) and id 40 (chunk 1, key 4).
  EXPECT_EQ(survivors, (std::vector<int32_t>{10, 40}));
}

// No left rows at all -> nothing to emit.
TEST_F(AntiJoinBuildLeftTest, EmptyBuildEmitsNothing)
{
  auto right = one_chunk(join::make_int32_table({{1, 2}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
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

// Critical anti-join edge case: no right rows are probed, so the match mask is never even
// allocated. Semi join treats that as "no matches" (emit nothing); for anti join the same fact
// means every left row is unmatched and must be emitted.
TEST_F(AntiJoinBuildLeftTest, EmptyProbeEmitsAll)
{
  auto left = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  /*right_chunks=*/{},
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{10, 20}));
}

// right.value > left.value residual, on the build (left) operand order. A build row is matched only
// if some same-key right row has a greater value, so the rows that fail the residual survive.
TEST_F(AntiJoinBuildLeftTest, ResidualPredicate)
{
  auto left  = one_chunk(join::make_int32_table({{1, 1, 2}, {5, 15, 7}}, stream()));
  auto right = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
                                  join::int32_right_hasher(),
                                  join::int32_residual_predicate(),
                                  /*left_output_cols=*/{1},
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  // Semi keeps (k1,5) and (k2,7); anti keeps (k1,15), which fails 10 > 15.
  EXPECT_EQ(survivors, (std::vector<int32_t>{15}));
}

TEST_F(AntiJoinBuildLeftTest, StringKeys)
{
  auto left = one_chunk(join::make_string_id_table(
    {"apple_pie", "banana_bread", "cherry_cake"}, {1, 2, 3}, stream(), mr()));

  std::vector<std::unique_ptr<Column>> right_cols;
  right_cols.push_back(
    dbcompiler::test::make_string_column({"apple_pie", "cherry_cake", "fig_tart"}, stream(), mr()));
  auto right = one_chunk(std::make_unique<Table>(3u, std::move(right_cols)));

  auto const survivors = run_anti(join::string_left_hasher(),
                                  join::string_right_hasher(),
                                  join::string_equality_predicate(),
                                  /*left_output_cols=*/{1},  // emit the id column only
                                  int32_type(),
                                  std::move(left),
                                  std::move(right),
                                  /*value_col=*/0,
                                  stream(),
                                  mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{2}));
}

// The emit source streams one output chunk per build chunk (possibly empty), returning
// has_more_output until the last chunk (finished), then a terminal null output. The build operator
// outlives this consumption.
TEST_F(AntiJoinBuildLeftTest, EmitSourceSequence)
{
  JoinBuildCodeContainer build_code(join::int32_left_hasher(), JoinBuildSide::left);
  build_code.compile();
  JoinBuildMultiChunkOperator build(&build_code, {1}, int32_type());
  std::unique_ptr<Table> ignored;
  build.execute(join::make_int32_table({{1, 2}, {10, 20}}, stream()), ignored, stream(), mr());
  build.execute(join::make_int32_table({{3}, {30}}, stream()), ignored, stream(), mr());
  build.execute(join::make_int32_table({{4, 5}, {40, 50}}, stream()), ignored, stream(), mr());
  build.finalize(stream(), mr());

  AntiJoinBuildLeftProbeCodeContainer probe_code(join::int32_right_hasher(),
                                                 join::int32_equality_predicate());
  probe_code.compile();
  AntiJoinBuildLeftProbeOperator probe(&probe_code, &build);
  std::unique_ptr<Table> probe_output;
  probe.execute(join::make_int32_table({{2, 3, 5}}, stream()), probe_output, stream(), mr());

  AntiJoinBuildLeftEmitOperator emit(&build, &probe);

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

  // chunk 0 (keys 1,2) -> key 2 matched -> unmatched id 10; chunk 1 (key 3) -> matched -> empty;
  // chunk 2 (keys 4,5) -> key 5 matched -> unmatched id 40.
  EXPECT_EQ(per_chunk[0], (std::vector<int32_t>{10}));
  EXPECT_TRUE(per_chunk[1].empty());
  EXPECT_EQ(per_chunk[2], (std::vector<int32_t>{40}));

  // A call past exhaustion yields a terminal null output and finished.
  std::unique_ptr<Table> terminal;
  OperatorState const terminal_state = emit.execute(nullptr, terminal, stream(), mr());
  EXPECT_EQ(terminal, nullptr);
  EXPECT_EQ(terminal_state, OperatorState::finished);
}

// ---- Bloom filter coverage ----
// The build-side Bloom filter only rejects probe rows that cannot match, so enabling it must not
// change which build rows end up marked -- and therefore must not change anti-join results.

TEST_F(AntiJoinBuildLeftTest, BloomFilterBasicNonMatches)
{
  auto left  = one_chunk(join::make_int32_table({{1, 2, 3, 4}, {10, 20, 30, 40}}, stream()));
  auto right = one_chunk(join::make_int32_table({{2, 4, 6}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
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
  EXPECT_EQ(survivors, (std::vector<int32_t>{10, 30}));
}

// Most probe keys miss the build, so the Bloom filter rejects them before the hash walk; the build
// row no probe matched (key 3) must still survive.
TEST_F(AntiJoinBuildLeftTest, BloomFilterManyMissesRejected)
{
  auto left  = one_chunk(join::make_int32_table({{2, 3, 5}, {20, 30, 50}}, stream()));
  auto right = one_chunk(join::make_int32_table({{100, 200, 2, 300, 400, 5, 600, 700}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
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
  EXPECT_EQ(survivors, (std::vector<int32_t>{30}));
}

TEST_F(AntiJoinBuildLeftTest, BloomFilterStringKeys)
{
  auto left = one_chunk(join::make_string_id_table(
    {"apple_pie", "banana_bread", "cherry_cake"}, {1, 2, 3}, stream(), mr()));

  std::vector<std::unique_ptr<Column>> right_cols;
  right_cols.push_back(
    dbcompiler::test::make_string_column({"apple_pie", "cherry_cake", "fig_tart"}, stream(), mr()));
  auto right = one_chunk(std::make_unique<Table>(3u, std::move(right_cols)));

  auto const survivors = run_anti(join::string_left_hasher(),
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
  EXPECT_EQ(survivors, (std::vector<int32_t>{2}));
}

TEST_F(AntiJoinBuildLeftTest, BloomFilterEmptyBuild)
{
  auto right = one_chunk(join::make_int32_table({{1, 2}}, stream()));

  auto const survivors = run_anti(join::int32_left_hasher(),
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
