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

#include "../src/operator/join_common/block_offsets_scan.hpp"
#include "compile_utilities.hpp"
#include "join_test_utils.hpp"

#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace {

namespace join = dbcompiler::test::join;

using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::DistinctKeyInnerJoinProbeCodeContainer;
using dbcompiler::DistinctKeyInnerJoinProbeOperator;
using dbcompiler::GenericInnerJoinProbeCodeContainer;
using dbcompiler::GenericInnerJoinProbeOperator;
using dbcompiler::JoinBuildCodeContainer;
using dbcompiler::JoinBuildConcatenateOperator;
using dbcompiler::JoinBuildSide;
using dbcompiler::NvrtcSource;
using dbcompiler::OperatorState;
using dbcompiler::SizeType;
using dbcompiler::Table;

using Int32Pair = std::pair<int32_t, int32_t>;

class GenericInnerJoinTest : public dbcompiler::test::TestWithRmm {
 protected:
  // Force CUDA primary-context creation (a runtime-API call) before the test body, so a code
  // container's JIT driver-API calls have a current context even when no table is built first.
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

TEST_F(GenericInnerJoinTest, BlockOffsetScanPreservesCountsBeyondSizeType)
{
  uint64_t const max_size_type = std::numeric_limits<SizeType>::max();
  std::vector<uint64_t> const host_counts{max_size_type, 2};
  rmm::device_uvector<uint64_t> block_counts(host_counts.size(), stream(), mr());
  rmm::device_uvector<uint64_t> block_offsets(host_counts.size() + 1, stream(), mr());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(block_counts.data(),
                                      host_counts.data(),
                                      host_counts.size() * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice,
                                      stream().value()));

  dbcompiler::join_common::launch_block_offsets_scan(block_counts.data(),
                                                     static_cast<SizeType>(host_counts.size()),
                                                     block_offsets.data(),
                                                     stream(),
                                                     mr());

  std::vector<uint64_t> host_offsets(block_offsets.size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_offsets.data(),
                                      block_offsets.data(),
                                      host_offsets.size() * sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost,
                                      stream().value()));
  stream().synchronize();
  EXPECT_EQ(host_offsets, (std::vector<uint64_t>{0, max_size_type, max_size_type + 2}));
}

// Drives a full generic (fan-out) inner join: builds (concatenate mode, build == logical right)
// over `build_chunks`, probes each probe (logical left) chunk, and returns the row-aligned logical
// int32 values of each requested output column (across all probe chunks). Gathering happens while
// the build operator is alive, since the output's build columns are non-owning references into its
// concatenated build storage. The columns staged into the shared tile are whatever preload set the
// probe-side sources carry (see `join::with_preload`).
std::vector<std::vector<int32_t>> run_generic_inner(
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
  bool enable_bloom_filter = false,
  SizeType tile_rows       = dbcompiler::default_tma_preload_tile_rows)
{
  JoinBuildCodeContainer build_code(std::move(right_hasher), JoinBuildSide::right);
  dbcompiler::test::compile(build_code);
  JoinBuildConcatenateOperator build(
    &build_code, std::move(build_output_cols), std::move(build_output_types), enable_bloom_filter);
  std::unique_ptr<Table> ignored;
  for (auto& chunk : build_chunks) {
    build.execute(std::move(chunk), ignored, stream, mr);
  }
  build.finalize(stream, mr);

  GenericInnerJoinProbeCodeContainer probe_code(std::move(left_hasher), std::move(predicate));
  dbcompiler::test::compile(probe_code);
  GenericInnerJoinProbeOperator probe(&probe_code, &build, tile_rows);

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

// Same as run_generic_inner but drives the distinct-key probe instead. Used to cross-check that the
// two operators agree when the build keys are unique.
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
  rmm::device_async_resource_ref mr)
{
  JoinBuildCodeContainer build_code(std::move(right_hasher), JoinBuildSide::right);
  dbcompiler::test::compile(build_code);
  JoinBuildConcatenateOperator build(
    &build_code, std::move(build_output_cols), std::move(build_output_types), false);
  std::unique_ptr<Table> ignored;
  for (auto& chunk : build_chunks) {
    build.execute(std::move(chunk), ignored, stream, mr);
  }
  build.finalize(stream, mr);

  DistinctKeyInnerJoinProbeCodeContainer probe_code(std::move(left_hasher), std::move(predicate));
  dbcompiler::test::compile(probe_code);
  DistinctKeyInnerJoinProbeOperator probe(&probe_code, &build);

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

// Zips two row-aligned columns into pairs and sorts them. Joins do not preserve a meaningful row
// order and fan-out can repeat pairs, so tests compare against the sorted multiset of pairs.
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

// ---- Fan-out core cases ----

// One distinct probe key matching multiple build rows: probe key 10 pairs with both build rows that
// carry key 10, key 20 with its one row, key 40 is dropped. This is exactly the capability the
// distinct-key join lacks (it would keep only one match per probe row).
TEST_F(GenericInnerJoinTest, OneToManyDuplicateBuild)
{
  // build: key column has duplicate key 10 (vals 100, 101); key 20 -> 200.
  auto build = one_chunk(join::make_int32_table({{10, 10, 20}, {100, 101, 200}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{10, 20, 40}, {1, 2, 4}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          /*build_output_cols=*/{1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          /*gather_cols=*/{1, 2},  // left.id, build.val
                                          stream(),
                                          mr());
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{1, 100}, {1, 101}, {2, 200}}));
}

// Duplicate keys on BOTH sides: probe key 10 appears twice (ids 1, 2), build key 10 appears twice
// (vals 100, 101), so the key-10 block of the output is the full 2x2 cross product.
TEST_F(GenericInnerJoinTest, ManyToManyBothSides)
{
  auto build = one_chunk(join::make_int32_table({{10, 10, 20}, {100, 101, 200}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{10, 10, 20}, {1, 2, 3}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          {1, 2},  // left.id, build.val
                                          stream(),
                                          mr());
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{1, 100}, {1, 101}, {2, 100}, {2, 101}, {3, 200}}));
}

TEST_F(GenericInnerJoinTest, ZeroMatches)
{
  auto build = one_chunk(join::make_int32_table({{1, 2, 2}, {10, 20, 21}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{7, 8, 9}, {70, 80, 90}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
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

// Output schema is logical left-then-right: [left.key, left.id, build.val]. Verify the left key
// (col 0) and build value (col 2) land in the right positions and pair correctly under fan-out.
TEST_F(GenericInnerJoinTest, OutputColumnOrderLeftThenRight)
{
  auto build = one_chunk(join::make_int32_table({{10, 10, 20}, {100, 101, 200}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{10, 20}, {1, 2}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          /*gather_cols=*/{0, 2},  // left.key, build.val
                                          stream(),
                                          mr());
  // left.key 10 pairs with build vals 100 and 101 (both key 10); left.key 20 with 200.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{10, 100}, {10, 101}, {20, 200}}));
}

// 0-row build chunk: schema is preserved but no rows, so every probe row misses.
TEST_F(GenericInnerJoinTest, EmptyBuildChunk)
{
  auto build = one_chunk(join::make_int32_table({{}, {}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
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
TEST_F(GenericInnerJoinTest, EmptyBuildNoChunks)
{
  auto probe = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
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

TEST_F(GenericInnerJoinTest, EmptyProbe)
{
  auto build = one_chunk(join::make_int32_table({{1, 1, 2}, {10, 11, 20}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{}, {}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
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

// Residual predicate (build.val > left.threshold) on top of the key match, combined with fan-out:
// probe key 1 (threshold 5) matches build vals 10 and 30 (both > 5); a second probe key-1 row with
// threshold 25 keeps only build val 30.
TEST_F(GenericInnerJoinTest, ResidualPredicateWithFanOut)
{
  // build: key 1 -> vals 10 and 30; key 2 -> val 20.
  auto build = one_chunk(join::make_int32_table({{1, 1, 2}, {10, 30, 20}}, stream()));
  // probe columns: key, threshold, id.
  auto probe =
    one_chunk(join::make_int32_table({{1, 1, 2}, {5, 25, 15}, {100, 101, 102}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_residual_predicate(),
                                          /*build_output_cols=*/{1},  // build val
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          /*gather_cols=*/{2, 3},  // left.id, build.val
                                          stream(),
                                          mr());
  // (key1,thr5)->{10,30}; (key1,thr25)->{30}; (key2,thr15)->20>15 match.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{100, 10}, {100, 30}, {101, 30}, {102, 20}}));
}

// Probe input indirected through a position list (a dictionary-style selection/reorder), with
// fan-out: the resolver must apply before hashing and before the predicate on the probe side.
TEST_F(GenericInnerJoinTest, DictIndirectedProbe)
{
  auto build = one_chunk(join::make_int32_table({{10, 10, 20}, {100, 101, 200}}, stream()));

  auto key_col = dbcompiler::test::make_int32_column({10, 20, 30, 40}, stream());
  auto id_col  = dbcompiler::test::make_int32_column({1, 2, 3, 4}, stream());
  auto pos     = dbcompiler::test::make_pos_list({3, 1, 0}, stream(), mr());
  key_col->reindex(pos);
  id_col->reindex(pos);
  std::vector<std::unique_ptr<Column>> probe_cols;
  probe_cols.push_back(std::move(key_col));
  probe_cols.push_back(std::move(id_col));
  auto probe = std::make_unique<Table>(3u, std::move(probe_cols));

  // The probe indirects through a position list, which is part of the shape the fragments resolve
  // their slots from, so both probe-side fragments are generated for the indirected form.
  auto const gathered = run_generic_inner(join::int32_left_hasher(/*probe_has_pos_list=*/true),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(
                                            /*probe_has_pos_list=*/true),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          one_chunk(std::move(probe)),
                                          {1, 2},
                                          stream(),
                                          mr());
  // Logical probe rows after the pos list {3,1,0}: (key 40,id 4), (key 20,id 2), (key 10,id 1).
  // key 40 dropped; key 20 -> 200; key 10 -> {100, 101}.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{1, 100}, {1, 101}, {2, 200}}));
}

// Duplicate keys spread across two build chunks force both the concatenation path and fan-out from
// rows that originate in different chunks.
TEST_F(GenericInnerJoinTest, MultiChunkBuildDuplicates)
{
  std::vector<std::unique_ptr<Table>> build;
  build.push_back(join::make_int32_table({{10, 20}, {100, 200}}, stream()));
  build.push_back(join::make_int32_table({{10, 40}, {101, 400}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{10, 40, 50}, {1, 2, 3}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          {1, 2},
                                          stream(),
                                          mr());
  // key 10 -> {100 (chunk 0), 101 (chunk 1)}; key 40 -> 400; key 50 dropped.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{1, 100}, {1, 101}, {2, 400}}));
}

// STRING keys with one-to-many fan-out across two build chunks (exercises the varlen merge and
// long-string offset rebase in concatenate()).
TEST_F(GenericInnerJoinTest, StringKeyOneToMany)
{
  std::vector<std::unique_ptr<Table>> build;
  build.push_back(join::make_string_id_table({"alpha_long", "beta_long"}, {1, 2}, stream(), mr()));
  build.push_back(join::make_string_id_table({"beta_long", "gamma_long"}, {3, 4}, stream(), mr()));
  auto probe = join::make_string_id_table(
    {"beta_long", "alpha_long", "zeta_long"}, {10, 20, 30}, stream(), mr());

  auto const gathered = run_generic_inner(join::string_left_hasher(),
                                          join::string_right_hasher(),
                                          join::string_equality_predicate(),
                                          /*build_output_cols=*/{1},  // build val (int32)
                                          int32_type(),
                                          std::move(build),
                                          one_chunk(std::move(probe)),
                                          /*gather_cols=*/{1, 2},  // left.id, build.val
                                          stream(),
                                          mr());
  // beta_long -> {2 (chunk 0), 3 (chunk 1)} for probe id 10; alpha_long -> 1 for id 20; zeta
  // dropped.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{10, 2}, {10, 3}, {20, 1}}));
}

// Composite (two-column) key with fan-out. The operator is key-arity-agnostic -- the key is
// whatever the hasher and predicate read -- so a duplicate composite key fans out with no operator
// change.
TEST_F(GenericInnerJoinTest, MultiColumnKeyFanOut)
{
  // build columns: key0, key1, val. Composite key (1,5) is duplicated (vals 100, 101); (2,6) ->
  // 200.
  auto build = one_chunk(join::make_int32_table({{1, 1, 2}, {5, 5, 6}, {100, 101, 200}}, stream()));
  // probe columns: key0, key1, id.
  auto probe = one_chunk(join::make_int32_table({{1, 2, 3}, {5, 6, 7}, {1, 2, 3}}, stream()));

  auto const gathered = run_generic_inner(join::multi_column_left_hasher(),
                                          join::multi_column_right_hasher(),
                                          join::multi_column_equality_predicate(),
                                          /*build_output_cols=*/{2},  // build val
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          /*gather_cols=*/{2, 3},  // left.id, build.val
                                          stream(),
                                          mr());
  // (1,5,id1) -> {100, 101}; (2,6,id2) -> 200; (3,7,id3) has no matching composite key.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{1, 100}, {1, 101}, {2, 200}}));
}

// Build much larger than the probe: a wide distinct build (key == val) with a tiny probe. Each
// matched probe row has exactly one match here, so it also confirms the operator handles a build
// that dwarfs the probe.
TEST_F(GenericInnerJoinTest, BuildLargerThanProbe)
{
  std::vector<int32_t> build_keys(2000);
  std::vector<int32_t> build_vals(2000);
  for (int32_t row_idx = 0; row_idx < 2000; ++row_idx) {
    build_keys[row_idx] = row_idx;
    build_vals[row_idx] = row_idx * 10;
  }
  auto build = one_chunk(join::make_int32_table({build_keys, build_vals}, stream()));
  auto probe = one_chunk(join::make_int32_table({{5, 1999, 2000}, {1, 2, 3}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          {1, 2},
                                          stream(),
                                          mr());
  // keys 5 and 1999 match (vals 50 and 19990); key 2000 is out of range.
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), (std::vector<Int32Pair>{{1, 50}, {2, 19990}}));
}

// Probe much larger than the build (and spanning many thread blocks), with each probe row matching
// a small duplicated build. Exercises the multi-block two-pass machinery: per-block counting, the
// per-block offset scan, and the shared-cursor emit.
TEST_F(GenericInnerJoinTest, LargeFanOutMultiBlock)
{
  // build: keys 0..99, each repeated 10 times with a distinct val key*1000 + repeat.
  constexpr int32_t num_keys     = 100;
  constexpr int32_t reps_per_key = 10;
  std::vector<int32_t> build_keys;
  std::vector<int32_t> build_vals;
  for (int32_t key = 0; key < num_keys; ++key) {
    for (int32_t rep = 0; rep < reps_per_key; ++rep) {
      build_keys.push_back(key);
      build_vals.push_back(key * 1000 + rep);
    }
  }
  auto build = one_chunk(join::make_int32_table({build_keys, build_vals}, stream()));

  // probe: 5000 rows spanning ~40 thread blocks, row i has key i%num_keys and id i.
  constexpr int32_t num_probe = 5000;
  std::vector<int32_t> probe_keys(num_probe);
  std::vector<int32_t> probe_ids(num_probe);
  for (int32_t row_idx = 0; row_idx < num_probe; ++row_idx) {
    probe_keys[row_idx] = row_idx % num_keys;
    probe_ids[row_idx]  = row_idx;
  }
  auto probe = one_chunk(join::make_int32_table({probe_keys, probe_ids}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          {1, 2},  // left.id, build.val
                                          stream(),
                                          mr());

  // Every probe row fans out to its key's 10 build rows.
  EXPECT_EQ(gathered[0].size(), static_cast<std::size_t>(num_probe) * reps_per_key);

  std::vector<Int32Pair> expected;
  expected.reserve(static_cast<std::size_t>(num_probe) * reps_per_key);
  for (int32_t row_idx = 0; row_idx < num_probe; ++row_idx) {
    int32_t const key = row_idx % num_keys;
    for (int32_t rep = 0; rep < reps_per_key; ++rep) {
      expected.emplace_back(row_idx, key * 1000 + rep);
    }
  }
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), expected);
}

// Exercises the per-block offset scan over a grid spanning many blocks. 20000 distinct one-to-one
// matches drive ~157 blocks (block_size 128), so the scan must produce correct exclusive offsets
// and grand total across a large count array; a wrong offset would scramble the per-block output
// regions or missize the output.
TEST_F(GenericInnerJoinTest, ManyBlockOffsetScan)
{
  constexpr int32_t num_rows = 20000;
  std::vector<int32_t> keys(num_rows);
  std::vector<int32_t> vals(num_rows);
  std::vector<int32_t> ids(num_rows);
  for (int32_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    keys[row_idx] = row_idx;
    vals[row_idx] = row_idx * 7;
    ids[row_idx]  = row_idx;
  }
  auto build = one_chunk(join::make_int32_table({keys, vals}, stream()));
  auto probe = one_chunk(join::make_int32_table({keys, ids}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          {1, 2},  // left.id, build.val
                                          stream(),
                                          mr());

  ASSERT_EQ(gathered[0].size(), static_cast<std::size_t>(num_rows));
  std::vector<Int32Pair> expected;
  expected.reserve(num_rows);
  for (int32_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    expected.emplace_back(row_idx, row_idx * 7);
  }
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), expected);
}

// ---- Bloom filter parity ----
// The build-side Bloom filter only short-circuits probe rows that cannot match, so enabling it must
// not change the emitted pairs. These mirror the bloom-off cases with the filter on.

TEST_F(GenericInnerJoinTest, BloomOneToMany)
{
  auto build = one_chunk(join::make_int32_table({{10, 10, 20}, {100, 101, 200}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{10, 20, 40}, {1, 2, 4}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          {1, 2},
                                          stream(),
                                          mr(),
                                          /*enable_bloom_filter=*/true);
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]),
            (std::vector<Int32Pair>{{1, 100}, {1, 101}, {2, 200}}));
}

TEST_F(GenericInnerJoinTest, BloomManyToManyMultiBlock)
{
  constexpr int32_t num_keys     = 100;
  constexpr int32_t reps_per_key = 8;
  std::vector<int32_t> build_keys;
  std::vector<int32_t> build_vals;
  for (int32_t key = 0; key < num_keys; ++key) {
    for (int32_t rep = 0; rep < reps_per_key; ++rep) {
      build_keys.push_back(key);
      build_vals.push_back(key * 1000 + rep);
    }
  }
  auto build = one_chunk(join::make_int32_table({build_keys, build_vals}, stream()));

  // Half the probe keys (>= num_keys) cannot match and should be rejected by the Bloom filter.
  constexpr int32_t num_probe = 4000;
  std::vector<int32_t> probe_keys(num_probe);
  std::vector<int32_t> probe_ids(num_probe);
  for (int32_t row_idx = 0; row_idx < num_probe; ++row_idx) {
    probe_keys[row_idx] = (row_idx % 2 == 0) ? (row_idx % num_keys) : (num_keys + row_idx);
    probe_ids[row_idx]  = row_idx;
  }
  auto probe = one_chunk(join::make_int32_table({probe_keys, probe_ids}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          {1, 2},
                                          stream(),
                                          mr(),
                                          /*enable_bloom_filter=*/true);

  std::vector<Int32Pair> expected;
  for (int32_t row_idx = 0; row_idx < num_probe; row_idx += 2) {
    int32_t const key = row_idx % num_keys;
    for (int32_t rep = 0; rep < reps_per_key; ++rep) {
      expected.emplace_back(row_idx, key * 1000 + rep);
    }
  }
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(zip_sorted(gathered[0], gathered[1]), expected);
}

// An empty build allocates no filter (total_build_rows == 0); probes must all miss.
TEST_F(GenericInnerJoinTest, BloomEmptyBuild)
{
  auto build = one_chunk(join::make_int32_table({{}, {}}, stream()));
  auto probe = one_chunk(join::make_int32_table({{1, 2}, {10, 20}}, stream()));

  auto const gathered = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          std::move(build),
                                          std::move(probe),
                                          {1, 2},
                                          stream(),
                                          mr(),
                                          /*enable_bloom_filter=*/true);
  EXPECT_TRUE(gathered[0].empty());
  EXPECT_TRUE(gathered[1].empty());
}

// ---- Cross-check against the distinct-key join ----
// On unique build keys the generic join must produce the identical result to the specialized
// distinct-key join (which the generic join generalizes).

TEST_F(GenericInnerJoinTest, MatchesDistinctKeyOnUniqueBuild)
{
  auto make_build = [this] {
    return one_chunk(join::make_int32_table({{10, 20, 30, 40}, {100, 200, 300, 400}}, stream()));
  };
  auto make_probe = [this] {
    return one_chunk(
      join::make_int32_table({{40, 10, 20, 20, 99, 30}, {1, 2, 3, 4, 5, 6}}, stream()));
  };

  auto const generic  = run_generic_inner(join::int32_left_hasher(),
                                          join::int32_right_hasher(),
                                          join::int32_equality_predicate(),
                                          {1},
                                          int32_type(),
                                          make_build(),
                                          make_probe(),
                                          {1, 2},
                                          stream(),
                                          mr());
  auto const distinct = run_distinct_inner(join::int32_left_hasher(),
                                           join::int32_right_hasher(),
                                           join::int32_equality_predicate(),
                                           {1},
                                           int32_type(),
                                           make_build(),
                                           make_probe(),
                                           {1, 2},
                                           stream(),
                                           mr());
  EXPECT_EQ(zip_sorted(generic[0], generic[1]), zip_sorted(distinct[0], distinct[1]));
  // And both equal the hand-computed expectation.
  EXPECT_EQ(zip_sorted(generic[0], generic[1]),
            (std::vector<Int32Pair>{{1, 400}, {2, 100}, {3, 200}, {4, 200}, {6, 300}}));
}

// Generic join has separate count and emit passes. Both must assign tiles to blocks identically,
// and both must read staged rows with tile-local indices. A fan-out build makes each probe row
// produce two output pairs, exercising those invariants across a partial second tile.
TEST_F(GenericInnerJoinTest, TmaPreloadAcrossTileBoundaryMatchesNoPreload)
{
  std::vector<int32_t> build_keys;
  std::vector<int32_t> build_values;
  for (int32_t key = 0; key < 64; ++key) {
    build_keys.push_back(key);
    build_keys.push_back(key);
    build_values.push_back(key * 10);
    build_values.push_back(key * 10 + 1);
  }

  std::vector<int32_t> probe_keys(300);
  std::vector<int32_t> probe_ids(300);
  for (int32_t row_idx = 0; row_idx < 300; ++row_idx) {
    probe_keys[row_idx] = row_idx % 64;
    probe_ids[row_idx]  = row_idx;
  }

  auto run = [&](std::vector<SizeType> preload_columns, SizeType tile_rows) {
    auto build = one_chunk(join::make_int32_table({build_keys, build_values}, stream()));
    auto probe = one_chunk(join::make_int32_table({probe_keys, probe_ids}, stream()));
    return run_generic_inner(join::with_preload(join::int32_left_hasher(), preload_columns),
                             join::int32_right_hasher(),
                             join::with_preload(join::int32_equality_predicate(), preload_columns),
                             /*build_output_cols=*/{1},
                             int32_type(),
                             std::move(build),
                             std::move(probe),
                             /*gather_cols=*/{1, 2},
                             stream(),
                             mr(),
                             /*enable_bloom_filter=*/false,
                             tile_rows);
  };

  auto const no_preload = run({}, dbcompiler::default_tma_preload_tile_rows);
  auto const preloaded  = run({0}, 256);
  EXPECT_EQ(preloaded[0].size(), 600u);
  EXPECT_EQ(zip_sorted(preloaded[0], preloaded[1]), zip_sorted(no_preload[0], no_preload[1]));
}

}  // namespace
