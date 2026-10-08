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
#include <dbcompiler/operator/singleton_join.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace {

namespace join = dbcompiler::test::join;

using dbcompiler::LogicError;
using dbcompiler::NvrtcSource;
using dbcompiler::OperatorState;
using dbcompiler::SingletonBuildOperator;
using dbcompiler::SingletonJoinProbeCodeContainer;
using dbcompiler::SingletonJoinProbeOperator;
using dbcompiler::SizeType;
using dbcompiler::Table;

class SingletonJoinTest : public dbcompiler::test::TestWithRmm {
 protected:
  // Force CUDA primary-context creation before the test body, so a code container's JIT
  // driver-API calls have a current context even when no table is built first.
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

// Predicate: the probe (left) row's column-1 value exceeds the held (right) row's column-0 value.
// The probe table has two dense INT32 columns and the right table has one.
NvrtcSource greater_than_held_value_predicate()
{
  dbcompiler::SlotMap const probe = join::int32_table_slots(/*num_columns=*/2);
  dbcompiler::SlotMap const build = join::int32_table_slots(/*num_columns=*/1);
  return NvrtcSource{join::join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_predicate(ColumnLayout const* probe_cols,
                                         void const* probe_shared,
                                         unsigned int probe_local_idx,
                                         unsigned int probe_global_idx,
                                         ColumnLayout const* build_cols,
                                         unsigned int build_row_idx) {{
  int const probe_value =
    read_probe_row<int>(probe_cols, probe_shared, {}, probe_local_idx, probe_global_idx);
  int const threshold = static_cast<int const*>(slot_ptr(build_cols, {}u))[build_row_idx];
  return probe_value > threshold;
}}
)",
                                                       join::probe_row_slots(probe, 1),
                                                       build.columns[0].data),
                     "row_predicate.cu"};
}

// Holds `right_chunks` in the sink, probes each left chunk, and returns the sorted column-1 values
// of every surviving left row across all probe chunks.
std::vector<int32_t> run_singleton(
  NvrtcSource predicate,
  std::vector<std::unique_ptr<Table>> right_chunks,
  std::vector<std::unique_ptr<Table>> left_chunks,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr,
  SizeType tile_rows = dbcompiler::singleton_join_default_tma_preload_tile_rows)
{
  SingletonBuildOperator build;
  std::unique_ptr<Table> ignored;
  for (std::unique_ptr<Table>& chunk : right_chunks) {
    build.execute(std::move(chunk), ignored, stream, mr);
  }
  build.finalize(stream, mr);

  SingletonJoinProbeCodeContainer probe_code(std::move(predicate));
  dbcompiler::test::compile(probe_code);
  SingletonJoinProbeOperator probe(&probe_code, &build, tile_rows);

  std::vector<int32_t> survivors;
  for (std::unique_ptr<Table>& chunk : left_chunks) {
    std::unique_ptr<Table> output;
    OperatorState const state = probe.execute(std::move(chunk), output, stream, mr);
    EXPECT_EQ(state, OperatorState::finished);
    std::vector<int32_t> const values =
      join::gather_pos_list_column<int32_t>(output->column(1), stream);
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

TEST_F(SingletonJoinTest, KeepsRowsPassingThePredicate)
{
  auto right = one_chunk(join::make_int32_table({{25}}, stream()));
  auto left  = one_chunk(join::make_int32_table({{1, 2, 3, 4}, {10, 20, 30, 40}}, stream()));

  auto const survivors = run_singleton(
    greater_than_held_value_predicate(), std::move(right), std::move(left), stream(), mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{30, 40}));
}

TEST_F(SingletonJoinTest, EmptyProbe)
{
  auto right = one_chunk(join::make_int32_table({{25}}, stream()));
  auto left  = one_chunk(join::make_int32_table({{}, {}}, stream()));

  auto const survivors = run_singleton(
    greater_than_held_value_predicate(), std::move(right), std::move(left), stream(), mr());
  EXPECT_TRUE(survivors.empty());
}

TEST_F(SingletonJoinTest, MultiChunkProbe)
{
  auto right = one_chunk(join::make_int32_table({{25}}, stream()));
  std::vector<std::unique_ptr<Table>> left;
  left.push_back(join::make_int32_table({{1, 2, 3}, {10, 20, 30}}, stream()));
  left.push_back(join::make_int32_table({{4, 5, 6}, {40, 50, 60}}, stream()));

  auto const survivors = run_singleton(
    greater_than_held_value_predicate(), std::move(right), std::move(left), stream(), mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{30, 40, 50, 60}));
}

// A filter or projection ahead of the sink may deliver empty chunks alongside the one row.
TEST_F(SingletonJoinTest, IgnoresEmptyRightChunks)
{
  std::vector<std::unique_ptr<Table>> right;
  right.push_back(join::make_int32_table({{}}, stream()));
  right.push_back(join::make_int32_table({{25}}, stream()));
  right.push_back(join::make_int32_table({{}}, stream()));
  auto left = one_chunk(join::make_int32_table({{1, 2, 3, 4}, {10, 20, 30, 40}}, stream()));

  auto const survivors = run_singleton(
    greater_than_held_value_predicate(), std::move(right), std::move(left), stream(), mr());
  EXPECT_EQ(survivors, (std::vector<int32_t>{30, 40}));
}

TEST_F(SingletonJoinTest, TmaPreloadAcrossTileBoundaryMatchesNoPreload)
{
  std::vector<int32_t> left_keys(300);
  std::vector<int32_t> left_values(300);
  for (int32_t row_idx = 0; row_idx < 300; ++row_idx) {
    left_keys[row_idx]   = row_idx;
    left_values[row_idx] = (row_idx * 7) % 300;
  }

  auto run = [&](std::vector<SizeType> preload_columns, SizeType tile_rows) {
    auto right = one_chunk(join::make_int32_table({{150}}, stream()));
    auto left  = one_chunk(join::make_int32_table({left_keys, left_values}, stream()));
    return run_singleton(join::with_preload(greater_than_held_value_predicate(), preload_columns),
                         std::move(right),
                         std::move(left),
                         stream(),
                         mr(),
                         tile_rows);
  };

  auto const no_preload = run({}, dbcompiler::singleton_join_default_tma_preload_tile_rows);
  auto const preloaded  = run({1}, 256);
  EXPECT_EQ(preloaded.size(), 149u);
  EXPECT_EQ(preloaded, no_preload);
}

// A filter ahead of the sink delivers its row behind a position list over a larger buffer. The sink
// must rebuild it into a dense row it owns, so nothing upstream is needed once finalize() returns.
TEST_F(SingletonJoinTest, HeldRowIsDenseAndOwningEvenWhenItArrivesBehindAPositionList)
{
  std::unique_ptr<Table> selected =
    dbcompiler::compose_table_pos_list(join::make_int32_table({{5, 25, 45}}, stream()),
                                       dbcompiler::test::make_pos_list({1}, stream(), mr()),
                                       stream(),
                                       mr());
  ASSERT_NE(selected->column(0)->pos_list(), nullptr);

  SingletonBuildOperator build;
  std::unique_ptr<Table> ignored;
  build.execute(std::move(selected), ignored, stream(), mr());
  build.finalize(stream(), mr());

  Table const* held = build.singleton();
  ASSERT_EQ(held->num_rows(), 1);
  EXPECT_EQ(held->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(held->column(0)->owns_data());
  EXPECT_EQ(dbcompiler::test::read_column<int32_t>(held->column(0), 1, stream()),
            (std::vector<int32_t>{25}));

  SingletonJoinProbeCodeContainer probe_code(greater_than_held_value_predicate());
  dbcompiler::test::compile(probe_code);
  SingletonJoinProbeOperator probe(&probe_code, &build);
  std::unique_ptr<Table> output;
  probe.execute(
    join::make_int32_table({{1, 2, 3, 4}, {10, 20, 30, 40}}, stream()), output, stream(), mr());
  std::vector<int32_t> survivors =
    join::gather_pos_list_column<int32_t>(output->column(1), stream());
  std::sort(survivors.begin(), survivors.end());
  EXPECT_EQ(survivors, (std::vector<int32_t>{30, 40}));
}

TEST_F(SingletonJoinTest, RejectsZeroRightRows)
{
  SingletonBuildOperator build;
  std::unique_ptr<Table> ignored;
  build.execute(join::make_int32_table({{}}, stream()), ignored, stream(), mr());
  EXPECT_THROW(build.finalize(stream(), mr()), LogicError);
}

TEST_F(SingletonJoinTest, RejectsMoreThanOneRightRow)
{
  {
    SingletonBuildOperator build;
    std::unique_ptr<Table> ignored;
    build.execute(join::make_int32_table({{25, 26}}, stream()), ignored, stream(), mr());
    EXPECT_THROW(build.finalize(stream(), mr()), LogicError);
  }
  {
    SingletonBuildOperator build;
    std::unique_ptr<Table> ignored;
    build.execute(join::make_int32_table({{25}}, stream()), ignored, stream(), mr());
    build.execute(join::make_int32_table({{26}}, stream()), ignored, stream(), mr());
    EXPECT_THROW(build.finalize(stream(), mr()), LogicError);
  }
}

TEST_F(SingletonJoinTest, AccessorsRequireFinalize)
{
  SingletonBuildOperator build;
  EXPECT_THROW((void)build.singleton(), LogicError);
  EXPECT_THROW((void)build.column_layout(), LogicError);
}

}  // namespace
