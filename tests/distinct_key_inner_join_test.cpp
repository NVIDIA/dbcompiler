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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/inner_join.hpp>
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

using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::DistinctKeyInnerJoinProbeCodeContainer;
using dbcompiler::DistinctKeyInnerJoinProbeOperator;
using dbcompiler::JoinBuildCodeContainer;
using dbcompiler::JoinBuildConcatenateOperator;
using dbcompiler::JoinBuildSide;
using dbcompiler::NvrtcSource;
using dbcompiler::OperatorState;
using dbcompiler::SizeType;
using dbcompiler::Table;

using Int32Pair = std::pair<int32_t, int32_t>;

class DistinctKeyInnerJoinTest : public dbcompiler::test::TestWithRmm {
 protected:
  // Force CUDA primary-context creation (a runtime-API call) before the test body, so a code
  // container's JIT driver-API calls have a current context even when no table is built first.
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

// Drives a full distinct-key inner join: builds (concatenate mode) over `build_chunks`, probes each
// probe chunk, and returns the row-aligned logical int32 values of each requested output column
// (across all probe chunks). Gathering happens while the build operator is alive, since the
// output's build columns are non-owning references into its concatenated build storage.
std::vector<std::vector<int32_t>> run_distinct_inner(
  NvrtcSource left_hasher,
  NvrtcSource right_hasher,
  NvrtcSource predicate,
  std::vector<SizeType> build_output_cols,
  std::vector<DataType> build_output_types,
  std::vector<std::unique_ptr<Table>> build_chunks,
  std::vector<std::unique_ptr<Table>> probe_chunks,
  std::vector<SizeType> gather_cols,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr,
  bool enable_bloom_filter                  = false,
  std::vector<SizeType> tma_preload_columns = {},
  SizeType tile_rows                        = dbcompiler::default_tma_preload_tile_rows)
{
  JoinBuildCodeContainer build_code(std::move(right_hasher), JoinBuildSide::right);
  build_code.compile();
  JoinBuildConcatenateOperator build(
    &build_code, std::move(build_output_cols), std::move(build_output_types), enable_bloom_filter);
  std::unique_ptr<Table> ignored;
  for (auto& chunk : build_chunks) {
    build.execute(std::move(chunk), ignored, stream, mr);
  }
  build.finalize(stream, mr);

  DistinctKeyInnerJoinProbeCodeContainer probe_code(std::move(left_hasher), std::move(predicate));
  probe_code.compile();
  DistinctKeyInnerJoinProbeOperator probe(
    &probe_code, &build, std::move(tma_preload_columns), tile_rows);

  std::vector<std::vector<int32_t>> gathered(gather_cols.size());
  for (auto& chunk : probe_chunks) {
    std::unique_ptr<Table> output;
    OperatorState const state = probe.execute(std::move(chunk), output, stream, mr);
    EXPECT_EQ(state, OperatorState::finished);
    for (std::size_t col = 0; col < gather_cols.size(); ++col) {
      std::vector<int32_t> const values =
        join::gather_pos_list_column<int32_t>(output->column(gather_cols[col]), stream);
      gathered[col].insert(gathered[col].end(), values.begin(), values.end());
    }
  }
  return gathered;
}

std::vector<std::unique_ptr<Table>> one_chunk(std::unique_ptr<Table> table)
{
  std::vector<std::unique_ptr<Table>> chunks;
  chunks.push_back(std::move(table));
  return chunks;
}

std::vector<Int32Pair> zip_sorted(std::vector<int32_t> const& first,
                                  std::vector<int32_t> const& second)
{
  EXPECT_EQ(first.size(), second.size());
  std::vector<Int32Pair> pairs;
  pairs.reserve(first.size());
  for (std::size_t row_idx = 0; row_idx < first.size(); ++row_idx) {
    pairs.emplace_back(first[row_idx], second[row_idx]);
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}

std::vector<DataType> int32_type() { return {DataType{DataType::INT32}}; }

TEST_F(DistinctKeyInnerJoinTest, BasicPairs)
{
  auto build = one_chunk(join::make_int32_table({{10, 20, 30}, {100, 200, 300}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{10, 20, 20, 40}, {1, 2, 3, 4}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           /*build_output_cols=*/{1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           /*gather_cols=*/{1, 2},  // left.id, build.val
                                           stream(),
                                           mr());
  // probe key 40 has no build match and is dropped; both key-20 probe rows pair with build val 200.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{1, 100}, {2, 200}, {3, 200}}));
}

// TMA-enable path: preloading the probe key column (col 0) into the shared tile must produce the
// same result as reading it from global. This is the only test that exercises stage_tile /
// cp.async.bulk staging and read_probe_row's shared-tile branch.
TEST_F(DistinctKeyInnerJoinTest, TmaPreloadMatchesNoPreload)
{
  auto run = [&](std::vector<SizeType> preload, SizeType tile_rows) {
    auto build = one_chunk(join::make_int32_table({{10, 20, 30}, {100, 200, 300}}, stream()));
    auto probe = one_chunk(join::make_int32_table({{10, 20, 20, 40}, {1, 2, 3, 4}}, stream()));
    return run_distinct_inner(join::int32_left_hasher_dual(),
                              join::int32_right_hasher(),
                              join::int32_equality_predicate_dual(),
                              /*build_output_cols=*/{1},
                              int32_type(),
                              std::move(build),
                              std::move(probe),
                              /*gather_cols=*/{1, 2},  // left.id, build.val
                              stream(),
                              mr(),
                              /*enable_bloom_filter=*/false,
                              /*tma_preload_columns=*/std::move(preload),
                              tile_rows);
  };
  auto const expected   = std::vector<Int32Pair>{{1, 100}, {2, 200}, {3, 200}};
  auto const no_preload = run({}, dbcompiler::default_tma_preload_tile_rows);
  // stage the probe key column (col 0) into the shared tile.
  auto const preloaded = run({0}, dbcompiler::default_tma_preload_tile_rows);
  EXPECT_EQ(zip_sorted(no_preload[0], no_preload[1]), expected);
  EXPECT_EQ(zip_sorted(preloaded[0], preloaded[1]), expected);
}

// Preload a dense probe column whose staged tile is not a 16B `cp.async.bulk` multiple: 5 int32
// rows = 20 bytes, so `stage_tile` copies 32 bytes, deliberately over-reading the source's
// allocation slack (see `preload_tile_bytes`). The tail garbage lands in the slice's shared
// padding, is never consumed, and the result must still match no-preload.
TEST_F(DistinctKeyInnerJoinTest, TmaPreloadDenseTailTile)
{
  auto run = [&](std::vector<SizeType> preload) {
    auto build = one_chunk(join::make_int32_table({{10, 20, 30}, {100, 200, 300}}, stream()));
    auto probe =
      one_chunk(join::make_int32_table({{10, 20, 20, 40, 30}, {1, 2, 3, 4, 5}}, stream()));
    return run_distinct_inner(join::int32_left_hasher_dual(),
                              join::int32_right_hasher(),
                              join::int32_equality_predicate_dual(),
                              /*build_output_cols=*/{1},
                              int32_type(),
                              std::move(build),
                              std::move(probe),
                              /*gather_cols=*/{1, 2},  // left.id, build.val
                              stream(),
                              mr(),
                              /*enable_bloom_filter=*/false,
                              /*tma_preload_columns=*/std::move(preload),
                              dbcompiler::default_tma_preload_tile_rows);
  };
  auto const expected  = std::vector<Int32Pair>{{1, 100}, {2, 200}, {3, 200}, {5, 300}};
  auto const preloaded = run({0});  // 5 int32 rows -> 20B staged -> 16B bulk + 4B tail
  EXPECT_EQ(zip_sorted(run({})[0], run({})[1]), expected);
  EXPECT_EQ(zip_sorted(preloaded[0], preloaded[1]), expected);
}

// Preload with a non-default tile depth over more rows than one tile holds, so the grid-stride tile
// loop spans multiple staged tiles (256-row tiles over 300 probe rows). Result must match
// no-preload.
TEST_F(DistinctKeyInnerJoinTest, TmaPreloadMultiTile)
{
  std::vector<int32_t> build_keys(128), build_vals(128);
  for (int i = 0; i < 128; ++i) {
    build_keys[i] = i;
    build_vals[i] = i * 10;
  }
  std::vector<int32_t> probe_keys(300), probe_ids(300);
  for (int i = 0; i < 300; ++i) {
    probe_keys[i] = i % 128;  // every probe row matches some build key
    probe_ids[i]  = i;
  }
  auto run = [&](std::vector<SizeType> preload, SizeType tile_rows) {
    auto build = one_chunk(join::make_int32_table({build_keys, build_vals}, stream()));
    auto probe = one_chunk(join::make_int32_table({probe_keys, probe_ids}, stream()));
    return run_distinct_inner(join::int32_left_hasher_dual(),
                              join::int32_right_hasher(),
                              join::int32_equality_predicate_dual(),
                              /*build_output_cols=*/{1},
                              int32_type(),
                              std::move(build),
                              std::move(probe),
                              /*gather_cols=*/{1, 2},
                              stream(),
                              mr(),
                              /*enable_bloom_filter=*/false,
                              std::move(preload),
                              tile_rows);
  };
  auto const no_preload = run({}, dbcompiler::default_tma_preload_tile_rows);
  auto const preloaded  = run({0}, 256);  // 300 rows > 256 -> spans multiple staged tiles
  EXPECT_EQ(preloaded[0].size(), 300u);   // every probe row matches
  EXPECT_EQ(zip_sorted(preloaded[0], preloaded[1]), zip_sorted(no_preload[0], no_preload[1]));
}

// TMA-preload a FOR-bitpack-encoded probe key column: staging copies the packed payload and the
// hasher/predicate decode it from the staged shared tile via read_probe_row_for_bitpack (the path
// tpch_q9_compressed exercises on join3's l_suppkey/l_partkey). Keys span a wide range so the
// FOR-bitpack width is several bits, and 400 rows span multiple 128-row tiles. Result must match
// the no-preload path (decode from global).
TEST_F(DistinctKeyInnerJoinTest, TmaPreloadForBitpackColumn)
{
  std::vector<int32_t> build_keys(64), build_vals(64);
  for (int build_idx = 0; build_idx < 64; ++build_idx) {
    build_keys[build_idx] = 1000 + build_idx * 5000;  // wide range -> multi-bit FOR-bitpack width
    build_vals[build_idx] = build_idx * 7;
  }
  std::vector<int32_t> probe_keys(400), probe_ids(400);
  for (int probe_idx = 0; probe_idx < 400; ++probe_idx) {
    // Every 3rd row misses (key not in build); the rest hit a build key.
    probe_keys[probe_idx] = probe_idx % 3 == 0 ? 7 : 1000 + (probe_idx % 64) * 5000;
    probe_ids[probe_idx]  = probe_idx;
  }
  auto run = [&](std::vector<SizeType> preload, SizeType tile_rows) {
    auto build = one_chunk(join::make_int32_table({build_keys, build_vals}, stream()));
    std::vector<std::unique_ptr<Column>> probe_cols;
    probe_cols.push_back(
      dbcompiler::test::make_for_bitpack_int32_column(probe_keys, stream(), mr()));
    probe_cols.push_back(dbcompiler::test::make_int32_column(probe_ids, stream()));
    auto probe = one_chunk(std::make_unique<Table>(400u, std::move(probe_cols)));
    return run_distinct_inner(join::int32_left_hasher_for_bitpack_dual(),
                              join::int32_right_hasher(),
                              join::int32_equality_predicate_for_bitpack_dual(),
                              /*build_output_cols=*/{1},
                              int32_type(),
                              std::move(build),
                              std::move(probe),
                              /*gather_cols=*/{1, 2},  // left.id, build.val
                              stream(),
                              mr(),
                              /*enable_bloom_filter=*/false,
                              std::move(preload),
                              tile_rows);
  };
  auto const no_preload = run({}, dbcompiler::default_tma_preload_tile_rows);
  auto const preloaded  = run({0}, 256);  // 400 rows > 256 -> spans multiple staged tiles
  EXPECT_EQ(zip_sorted(preloaded[0], preloaded[1]), zip_sorted(no_preload[0], no_preload[1]));
}

// A column explicitly requested for preload but not eligible (here a string key column) fails
// loudly rather than being silently downgraded to a global read.
TEST_F(DistinctKeyInnerJoinTest, TmaPreloadIneligibleColumnThrows)
{
  auto build = one_chunk(join::make_string_id_table({"a_long", "b_long"}, {1, 2}, stream(), mr()));
  auto probe = one_chunk(join::make_string_id_table({"a_long"}, {10}, stream(), mr()));
  EXPECT_THROW(run_distinct_inner(join::string_left_hasher_dual(),
                                  join::string_right_hasher(),
                                  join::string_equality_predicate_dual(),
                                  /*build_output_cols=*/{1},
                                  int32_type(),
                                  std::move(build),
                                  std::move(probe),
                                  /*gather_cols=*/{1},
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/false,
                                  /*tma_preload_columns=*/{0}),  // col 0 is a STRING key
               dbcompiler::NotImplementedError);
}

// An out-of-range preload index throws LogicError, and the check runs even for an empty probe chunk
// (validation is not gated on num_rows > 0).
TEST_F(DistinctKeyInnerJoinTest, TmaPreloadOutOfRangeIndexThrows)
{
  auto build = one_chunk(join::make_int32_table({{10, 20}, {100, 200}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{}, {}}, stream()));  // 2 columns, 0 rows
  EXPECT_THROW(run_distinct_inner(join::int32_left_hasher_dual(),
                                  join::int32_right_hasher(),
                                  join::int32_equality_predicate_dual(),
                                  /*build_output_cols=*/{1},
                                  int32_type(),
                                  std::move(build),
                                  std::move(probe),
                                  /*gather_cols=*/{1},
                                  stream(),
                                  mr(),
                                  /*enable_bloom_filter=*/false,
                                  /*tma_preload_columns=*/{5}),  // only 2 columns exist
               dbcompiler::LogicError);
}

// tile_rows that is not a positive multiple of 128 (>= block_size) is rejected at construction.
TEST_F(DistinctKeyInnerJoinTest, InvalidTileRowsThrows)
{
  JoinBuildCodeContainer build_code(join::int32_right_hasher(), JoinBuildSide::right);
  JoinBuildConcatenateOperator build(&build_code, {1}, int32_type(), /*enable_bloom_filter=*/false);
  DistinctKeyInnerJoinProbeCodeContainer code(join::int32_left_hasher_dual(),
                                              join::int32_equality_predicate_dual());
  EXPECT_THROW(DistinctKeyInnerJoinProbeOperator(&code,
                                                 &build,
                                                 /*tma_preload_columns=*/{},
                                                 /*tile_rows=*/100),
               dbcompiler::LogicError);
}

// Output schema is logical left-then-right: [left.key, left.id, build.val]. Verify the left key
// (col 0) and build value (col 2) land in the right positions and pair correctly.
TEST_F(DistinctKeyInnerJoinTest, OutputColumnOrderLeftThenRight)
{
  auto build = one_chunk(join::make_int32_table({{10, 20}, {100, 200}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{10, 20, 20}, {1, 2, 3}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           {1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           /*gather_cols=*/{0, 2},  // left.key, build.val
                                           stream(),
                                           mr());
  // Every emitted row has left.key == the key whose build val it carries (10->100, 20->200).
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{10, 100}, {20, 200}, {20, 200}}));
}

TEST_F(DistinctKeyInnerJoinTest, UnmatchedProbeRowsDropped)
{
  auto build = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{7, 1, 8, 9}, {70, 1, 80, 90}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           {1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           {1, 2},
                                           stream(),
                                           mr());
  // Only probe key 1 matches.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), (std::vector<Int32Pair>{{1, 10}}));
}

// An empty build_output makes the join a pure existence filter: matched probe rows are emitted with
// only the probe columns (no build columns appended).
TEST_F(DistinctKeyInnerJoinTest, EmptyBuildOutputEmitsProbeColumnsOnly)
{
  JoinBuildCodeContainer build_code(join::int32_right_hasher(), JoinBuildSide::right);
  build_code.compile();
  JoinBuildConcatenateOperator build(&build_code, /*build_output=*/{}, /*types=*/{});
  std::unique_ptr<Table> ignored;
  build.execute(
    join::make_int32_table({{10, 20, 30}, {100, 200, 300}}, stream()), ignored, stream(), mr());
  build.finalize(stream(), mr());

  DistinctKeyInnerJoinProbeCodeContainer probe_code(join::int32_left_hasher_dual(),
                                                    join::int32_equality_predicate_dual());
  probe_code.compile();
  DistinctKeyInnerJoinProbeOperator probe(&probe_code, &build);
  std::unique_ptr<Table> output;
  OperatorState const state = probe.execute(
    join::make_int32_table({{10, 20, 20, 40}, {1, 2, 3, 4}}, stream()), output, stream(), mr());
  EXPECT_EQ(state, OperatorState::finished);
  ASSERT_NE(output, nullptr);
  // Only the two probe columns are emitted; the unmatched probe key 40 is dropped.
  EXPECT_EQ(static_cast<int>(output->num_columns()), 2);
  auto const keys = join::gather_pos_list_column<int32_t>(output->column(0), stream());
  auto const ids  = join::gather_pos_list_column<int32_t>(output->column(1), stream());
  EXPECT_EQ(zip_sorted(keys, ids), (std::vector<Int32Pair>{{10, 1}, {20, 2}, {20, 3}}));
}

TEST_F(DistinctKeyInnerJoinTest, EmptyBuild)
{
  auto build = one_chunk(join::make_int32_table({{}, {}}, stream()));  // 0 rows, schema preserved
  auto probe = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           {1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           {1, 2},
                                           stream(),
                                           mr());
  EXPECT_TRUE(gathered[0].empty());
  EXPECT_TRUE(gathered[1].empty());
}

// No build chunk ever arrives (an empty build stream, distinct from a 0-row chunk that still
// carries the schema). The concatenated build is then schema-less, so projecting its output columns
// must yield an empty result rather than throwing.
TEST_F(DistinctKeyInnerJoinTest, EmptyBuildNoChunks)
{
  auto probe = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           {1},
                                           int32_type(),
                                           /*build_chunks=*/{},
                                           std::move(probe),
                                           {1, 2},
                                           stream(),
                                           mr());
  EXPECT_TRUE(gathered[0].empty());
  EXPECT_TRUE(gathered[1].empty());
}

TEST_F(DistinctKeyInnerJoinTest, EmptyProbe)
{
  auto build = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{}, {}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           {1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           {1, 2},
                                           stream(),
                                           mr());
  EXPECT_TRUE(gathered[0].empty());
  EXPECT_TRUE(gathered[1].empty());
}

// Two build chunks force the concatenation path (fixed-width stack of both chunks).
TEST_F(DistinctKeyInnerJoinTest, MultiChunkBuild)
{
  std::vector<std::unique_ptr<Table>> build;
  build.push_back(join::make_int32_table({{10, 20}, {100, 200}}, stream()));
  build.push_back(join::make_int32_table({{30, 40}, {300, 400}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{20, 40, 50}, {1, 2, 3}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           {1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           {1, 2},
                                           stream(),
                                           mr());
  // key 20 -> 200 (from chunk 0), key 40 -> 400 (from chunk 1), key 50 dropped.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), (std::vector<Int32Pair>{{1, 200}, {2, 400}}));
}

// Two STRING build chunks exercise the varlen merge + long-string offset rebase in concatenate().
TEST_F(DistinctKeyInnerJoinTest, MultiChunkStringBuild)
{
  std::vector<std::unique_ptr<Table>> build;
  build.push_back(join::make_string_id_table({"alpha_long", "beta_long"}, {1, 2}, stream(), mr()));
  build.push_back(join::make_string_id_table({"gamma_long", "delta_long"}, {3, 4}, stream(), mr()));
  auto probe = join::make_string_id_table(
    {"beta_long", "delta_long", "zeta_long"}, {10, 20, 30}, stream(), mr());

  auto const gathered = run_distinct_inner(join::string_left_hasher_dual(),
                                           join::string_right_hasher(),
                                           join::string_equality_predicate_dual(),
                                           /*build_output_cols=*/{1},  // build val (int32)
                                           int32_type(),
                                           std::move(build),
                                           one_chunk(std::move(probe)),
                                           /*gather_cols=*/{1, 2},  // left.id, build.val
                                           stream(),
                                           mr());
  // beta_long -> 2 (id 10), delta_long -> 4 (id 20), zeta_long dropped.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), (std::vector<Int32Pair>{{10, 2}, {20, 4}}));
}

// Probe input indirected through a position list (a dictionary-style selection/reorder).
TEST_F(DistinctKeyInnerJoinTest, DictIndirectedProbe)
{
  auto build = one_chunk(join::make_int32_table({{10, 20}, {100, 200}}, stream()));

  auto key_col = dbcompiler::test::make_int32_column({10, 20, 30, 40}, stream());
  auto id_col  = dbcompiler::test::make_int32_column({1, 2, 3, 4}, stream());
  auto pos     = dbcompiler::test::make_pos_list({3, 1, 0}, stream(), mr());
  key_col->reindex(pos);
  id_col->reindex(pos);
  std::vector<std::unique_ptr<Column>> probe_cols;
  probe_cols.push_back(std::move(key_col));
  probe_cols.push_back(std::move(id_col));
  auto probe = std::make_unique<Table>(3u, std::move(probe_cols));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           {1},
                                           int32_type(),
                                           std::move(build),
                                           one_chunk(std::move(probe)),
                                           {1, 2},
                                           stream(),
                                           mr());
  // Logical probe rows after the pos list {3,1,0}: (key 40,id 4), (key 20,id 2), (key 10,id 1).
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), (std::vector<Int32Pair>{{1, 100}, {2, 200}}));
}

// Preload a position-list-indirected probe key column: column_layout stages the (uncompressed)
// position list into shared and read_probe_row resolves the physical row from it (case 2). Result
// must match reading the same column from global (no preload). The 3-entry position list is a
// deliberately short (12-byte-logical) buffer, so its staged copy rounds up to 16 bytes and reads
// the source's allocation slack (see `preload_tile_bytes`); the extra bytes are never consumed.
TEST_F(DistinctKeyInnerJoinTest, TmaPreloadPositionListColumn)
{
  auto run = [&](std::vector<SizeType> preload) {
    auto build   = one_chunk(join::make_int32_table({{10, 20}, {100, 200}}, stream()));
    auto key_col = dbcompiler::test::make_int32_column({10, 20, 30, 40}, stream());
    auto id_col  = dbcompiler::test::make_int32_column({1, 2, 3, 4}, stream());
    auto pos     = dbcompiler::test::make_pos_list({3, 1, 0}, stream(), mr());
    key_col->reindex(pos);
    id_col->reindex(pos);
    std::vector<std::unique_ptr<Column>> probe_cols;
    probe_cols.push_back(std::move(key_col));
    probe_cols.push_back(std::move(id_col));
    auto probe = std::make_unique<Table>(3u, std::move(probe_cols));
    return run_distinct_inner(join::int32_left_hasher_dual(),
                              join::int32_right_hasher(),
                              join::int32_equality_predicate_dual(),
                              /*build_output_cols=*/{1},
                              int32_type(),
                              std::move(build),
                              one_chunk(std::move(probe)),
                              /*gather_cols=*/{1, 2},
                              stream(),
                              mr(),
                              /*enable_bloom_filter=*/false,
                              std::move(preload));
  };
  auto const no_preload = run({});
  auto const preloaded  = run({0});  // stage the pos-list-indirected key column into shared
  EXPECT_EQ(zip_sorted(preloaded[0], preloaded[1]), zip_sorted(no_preload[0], no_preload[1]));
  EXPECT_EQ(zip_sorted(preloaded[0], preloaded[1]), (std::vector<Int32Pair>{{1, 100}, {2, 200}}));
}

// Residual predicate (build.val > left.threshold) on top of the distinct key match.
TEST_F(DistinctKeyInnerJoinTest, ResidualPredicate)
{
  auto build = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));
  // probe columns: key, threshold, id.
  auto probe =
    one_chunk(join::make_int32_table({{1, 1, 2}, {5, 50, 15}, {100, 101, 102}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_residual_predicate_dual(),
                                           /*build_output_cols=*/{1},  // build val
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           /*gather_cols=*/{2, 3},  // left.id, build.val
                                           stream(),
                                           mr());
  // (key1,thr5)->build val10>5 match; (key1,thr50)->10>50 fails; (key2,thr15)->20>15 match.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), (std::vector<Int32Pair>{{100, 10}, {102, 20}}));
}

// ---- Bloom filter coverage ----
// The build-side Bloom filter only short-circuits probe rows that cannot match, so enabling it must
// not change the emitted pairs. These mirror the bloom-off cases with the filter on.

TEST_F(DistinctKeyInnerJoinTest, BloomFilterBasicPairs)
{
  auto build = one_chunk(join::make_int32_table({{10, 20, 30}, {100, 200, 300}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{10, 20, 20, 40}, {1, 2, 3, 4}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           /*build_output_cols=*/{1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           /*gather_cols=*/{1, 2},
                                           stream(),
                                           mr(),
                                           /*enable_bloom_filter=*/true);
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{1, 100}, {2, 200}, {3, 200}}));
}

TEST_F(DistinctKeyInnerJoinTest, BloomFilterMultiChunkStringBuild)
{
  std::vector<std::unique_ptr<Table>> build;
  build.push_back(join::make_string_id_table({"alpha_long", "beta_long"}, {1, 2}, stream(), mr()));
  build.push_back(join::make_string_id_table({"gamma_long", "delta_long"}, {3, 4}, stream(), mr()));
  auto probe = join::make_string_id_table(
    {"beta_long", "delta_long", "zeta_long"}, {10, 20, 30}, stream(), mr());

  auto const gathered = run_distinct_inner(join::string_left_hasher_dual(),
                                           join::string_right_hasher(),
                                           join::string_equality_predicate_dual(),
                                           /*build_output_cols=*/{1},
                                           int32_type(),
                                           std::move(build),
                                           one_chunk(std::move(probe)),
                                           /*gather_cols=*/{1, 2},
                                           stream(),
                                           mr(),
                                           /*enable_bloom_filter=*/true);
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), (std::vector<Int32Pair>{{10, 2}, {20, 4}}));
}

TEST_F(DistinctKeyInnerJoinTest, BloomFilterResidualPredicate)
{
  auto build = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));
  auto probe =
    one_chunk(join::make_int32_table({{1, 1, 2}, {5, 50, 15}, {100, 101, 102}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_residual_predicate_dual(),
                                           /*build_output_cols=*/{1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           /*gather_cols=*/{2, 3},
                                           stream(),
                                           mr(),
                                           /*enable_bloom_filter=*/true);
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), (std::vector<Int32Pair>{{100, 10}, {102, 20}}));
}

// An empty build allocates no filter (total_build_rows == 0); probes must all miss.
TEST_F(DistinctKeyInnerJoinTest, BloomFilterEmptyBuild)
{
  auto build = one_chunk(join::make_int32_table({{}, {}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const gathered = run_distinct_inner(join::int32_left_hasher_dual(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate_dual(),
                                           /*build_output_cols=*/{1},
                                           int32_type(),
                                           std::move(build),
                                           std::move(probe),
                                           /*gather_cols=*/{1, 2},
                                           stream(),
                                           mr(),
                                           /*enable_bloom_filter=*/true);
  EXPECT_TRUE(gathered[0].empty());
  EXPECT_TRUE(gathered[1].empty());
}

}  // namespace
