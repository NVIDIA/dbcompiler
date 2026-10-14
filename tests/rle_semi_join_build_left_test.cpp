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

#include <dbcompiler/compression/for_bitpack.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::CompressionMetadata;
using dbcompiler::DataType;
using dbcompiler::EncodedSequence;
using dbcompiler::JoinBuildCodeContainer;
using dbcompiler::JoinBuildMultiChunkOperator;
using dbcompiler::JoinBuildSide;
using dbcompiler::NvrtcSource;
using dbcompiler::OperatorState;
using dbcompiler::RleSemiJoinBuildLeftEmitOperator;
using dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer;
using dbcompiler::RleSemiJoinBuildLeftProbeOperator;
using dbcompiler::SizeType;
using dbcompiler::Table;

constexpr char build_hasher_source[] = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.hpp>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols,
                                                 void const* shared_base,
                                                 unsigned int local_idx,
                                                 unsigned int global_idx) {
  auto const* keys = static_cast<unsigned long long const*>(slot_ptr(cols, 1u));
  return xxhash32(keys[global_idx], 0u);
}
)";

constexpr char rle_probe_hash_source[] = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_hash(long long run_value) {
  return xxhash32(static_cast<unsigned long long>(run_value), 0u);
}
)";

constexpr char compressed_build_residual_source[] = R"(
#include <dbcompiler/compression/for_bitpack_decode.hpp>
#include <dbcompiler/nvrtc/table.hpp>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_residual(ColumnLayout const* build_cols,
                                                      unsigned int build_row,
                                                      ColumnLayout const* probe_cols,
                                                      unsigned int probe_row,
                                                      long long probe_key) {
  long long const build_value =
    decode_for_bitpack_slot_i64(build_cols, slot_ptr(build_cols, 0u), 0u, build_row);
  auto const* probe_thresholds = static_cast<long long const*>(slot_ptr(probe_cols, 0u));
  return build_value > probe_thresholds[probe_row] && probe_key > 0 ? 1u : 0u;
}
)";

class RleSemiJoinBuildLeftTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

constexpr SizeType build_key_column_idx = 1;
constexpr SizeType probe_key_column_idx = 1;

std::unique_ptr<Table> make_build_chunk(std::vector<int64_t> const& keys,
                                        std::vector<int64_t> const& values,
                                        std::vector<int32_t> const& ids,
                                        rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr)
{
  EXPECT_EQ(keys.size(), values.size());
  EXPECT_EQ(keys.size(), ids.size());
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(dbcompiler::test::make_for_bitpack_column<int64_t>(
    values, DataType{DataType::INT64}, stream, mr));
  columns.push_back(dbcompiler::test::make_int64_column(keys, stream));
  columns.push_back(dbcompiler::test::make_int32_column(ids, stream));
  return std::make_unique<Table>(static_cast<SizeType>(keys.size()), std::move(columns));
}

std::unique_ptr<Table> make_rle_probe_chunk(std::vector<int64_t> const& keys,
                                            std::vector<int64_t> const& thresholds,
                                            rmm::cuda_stream_view stream,
                                            rmm::device_async_resource_ref mr,
                                            bool delta_run_ends    = false,
                                            bool packed_run_values = false)
{
  EXPECT_EQ(keys.size(), thresholds.size());
  std::unique_ptr<rmm::device_buffer> device_keys =
    dbcompiler::test::copy_host_to_device(keys, stream);
  EncodedSequence encoded_keys =
    dbcompiler::encode_rle<int64_t>(static_cast<int64_t const*>(device_keys->data()),
                                    static_cast<SizeType>(keys.size()),
                                    stream,
                                    mr);
  SizeType const num_runs = encoded_keys.slot(dbcompiler::rle_node_offset).metadata.rle.num_runs;
  if (packed_run_values) {
    encoded_keys.replace_subtree(
      dbcompiler::rle_run_values_offset,
      dbcompiler::encode_for_bitpack(
        static_cast<int64_t const*>(
          encoded_keys.slot(dbcompiler::rle_run_values_offset).buffer.data()),
        num_runs,
        stream,
        mr));
  }
  if (delta_run_ends) {
    SizeType const num_boundaries = num_runs + 1;
    encoded_keys.replace_subtree(
      dbcompiler::rle_run_ends_offset,
      dbcompiler::encode_delta_bitpack<SizeType>(
        static_cast<SizeType const*>(
          encoded_keys.slot(dbcompiler::rle_run_ends_offset).buffer.data()),
        num_boundaries,
        stream,
        mr));
  }
  stream.synchronize();

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(dbcompiler::test::make_int64_column(thresholds, stream));
  columns.push_back(std::make_unique<Column>(
    DataType{DataType::INT64}, static_cast<SizeType>(keys.size()), std::move(encoded_keys)));
  return std::make_unique<Table>(static_cast<SizeType>(keys.size()), std::move(columns));
}

/// Four runs of 32 rows keyed 1 through 4, with the thresholds arranged so that keys 1, 2 and 3
/// each have exactly one row satisfying `build_value > threshold` and key 4 has none.
std::pair<std::vector<int64_t>, std::vector<int64_t>> make_probe_scenario()
{
  constexpr SizeType rows_per_run = 32;
  std::vector<int64_t> keys(4 * rows_per_run);
  std::vector<int64_t> thresholds(4 * rows_per_run);
  std::vector<int64_t> const default_thresholds = {1'001, 2'000, 1'000'000, 5'000'000};
  for (SizeType run_idx = 0; run_idx < 4; ++run_idx) {
    for (SizeType row_in_run = 0; row_in_run < rows_per_run; ++row_in_run) {
      SizeType const row_idx = run_idx * rows_per_run + row_in_run;
      keys[row_idx]          = static_cast<int64_t>(run_idx + 1);
      thresholds[row_idx]    = default_thresholds[run_idx];
    }
  }
  thresholds[rows_per_run - 1]     = 999;
  thresholds[rows_per_run]         = 1'999;
  thresholds[2 * rows_per_run]     = 999'999;
  thresholds[4 * rows_per_run - 1] = 5'000'001;
  return {std::move(keys), std::move(thresholds)};
}

/// Drains the emit operator, returning the ids of the build rows the probe marked, in order.
std::vector<int32_t> drain_matched_ids(RleSemiJoinBuildLeftEmitOperator& emit,
                                       rmm::cuda_stream_view stream,
                                       rmm::device_async_resource_ref mr)
{
  std::vector<int32_t> matched_ids;
  while (true) {
    std::unique_ptr<Table> output;
    OperatorState const emit_state = emit.execute(nullptr, output, stream, mr);
    if (output != nullptr) {
      std::vector<int32_t> const chunk_ids =
        dbcompiler::test::join::gather_pos_list_column<int32_t>(output->column(0), stream);
      matched_ids.insert(matched_ids.end(), chunk_ids.begin(), chunk_ids.end());
    }
    if (emit_state == OperatorState::finished) { break; }
  }
  std::sort(matched_ids.begin(), matched_ids.end());
  return matched_ids;
}

TEST_F(RleSemiJoinBuildLeftTest, ResidualUsesCompressionMetadataForMatchedBuildChunk)
{
  JoinBuildCodeContainer build_code(NvrtcSource{build_hasher_source, "row_hash_left.cu"},
                                    JoinBuildSide::left);
  dbcompiler::test::compile(build_code);
  JoinBuildMultiChunkOperator build(
    &build_code, /*build_output_column_indices=*/{2u}, {DataType{DataType::INT32}});

  std::unique_ptr<Table> ignored_output;
  build.execute(make_build_chunk({1, 2}, {1'000, 2'000}, {10, 20}, stream(), mr()),
                ignored_output,
                stream(),
                mr());
  build.execute(make_build_chunk({3, 4}, {1'000'000, 5'000'000}, {30, 40}, stream(), mr()),
                ignored_output,
                stream(),
                mr());
  build.finalize(stream(), mr());

  EXPECT_NE(build.chunk_column_layouts(), nullptr);
  CompressionMetadata const first_metadata  = build.build_chunk(0)->column(0)->data_metadata();
  CompressionMetadata const second_metadata = build.build_chunk(1)->column(0)->data_metadata();
  EXPECT_NE(first_metadata.packed.min_val, second_metadata.packed.min_val);
  EXPECT_NE(first_metadata.packed.bit_width, second_metadata.packed.bit_width);

  RleSemiJoinBuildLeftProbeCodeContainer probe_code(
    NvrtcSource{rle_probe_hash_source, "rle_probe_hash.cu"},
    NvrtcSource{compressed_build_residual_source, "rle_probe_residual.cu"},
    dbcompiler::CodecKind::plain);
  dbcompiler::test::compile(probe_code);
  RleSemiJoinBuildLeftProbeOperator probe(
    &probe_code, &build, build_key_column_idx, probe_key_column_idx);

  auto const [probe_keys, probe_thresholds] = make_probe_scenario();
  std::unique_ptr<Table> probe_output;
  OperatorState const probe_state =
    probe.execute(make_rle_probe_chunk(probe_keys, probe_thresholds, stream(), mr()),
                  probe_output,
                  stream(),
                  mr());
  EXPECT_EQ(probe_state, OperatorState::finished);
  EXPECT_EQ(probe_output, nullptr);

  RleSemiJoinBuildLeftEmitOperator emit(&build, &probe);
  EXPECT_EQ(drain_matched_ids(emit, stream(), mr()), (std::vector<int32_t>{10, 20, 30}));
}

TEST_F(RleSemiJoinBuildLeftTest, PackedRunValuesAndRunEndsProbeTheSameAsPlainOnes)
{
  JoinBuildCodeContainer build_code(NvrtcSource{build_hasher_source, "row_hash_left.cu"},
                                    JoinBuildSide::left);
  dbcompiler::test::compile(build_code);
  JoinBuildMultiChunkOperator build(
    &build_code, /*build_output_column_indices=*/{2u}, {DataType{DataType::INT32}});

  std::unique_ptr<Table> ignored_output;
  build.execute(make_build_chunk({1, 2}, {1'000, 2'000}, {10, 20}, stream(), mr()),
                ignored_output,
                stream(),
                mr());
  build.execute(make_build_chunk({3, 4}, {1'000'000, 5'000'000}, {30, 40}, stream(), mr()),
                ignored_output,
                stream(),
                mr());
  build.finalize(stream(), mr());

  RleSemiJoinBuildLeftProbeCodeContainer probe_code(
    NvrtcSource{rle_probe_hash_source, "rle_probe_hash.cu"},
    NvrtcSource{compressed_build_residual_source, "rle_probe_residual.cu"},
    dbcompiler::CodecKind::for_bitpack);
  dbcompiler::test::compile(probe_code);
  RleSemiJoinBuildLeftProbeOperator probe(
    &probe_code, &build, build_key_column_idx, probe_key_column_idx);

  auto const [probe_keys, probe_thresholds] = make_probe_scenario();
  std::unique_ptr<Table> probe_input        = make_rle_probe_chunk(probe_keys,
                                                                   probe_thresholds,
                                                                   stream(),
                                                                   mr(),
                                                                   /*delta_run_ends=*/true,
                                                                   /*packed_run_values=*/true);
  Column* const probe_key                   = probe_input->column(probe_key_column_idx);
  ASSERT_EQ(probe_key->data_spec().serialize(), "rle(for_bitpack,delta_bitpack)");

  dbcompiler::MaterializeOperator prepare_probe_key(
    /*relocation_requests=*/{},
    /*materialize_requests=*/dbcompiler::build_materialize_requests(
      {probe_key_column_idx},
      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::searchable,
                                        dbcompiler::RowLayout::dense}));
  std::unique_ptr<Table> prepared_probe_input;
  EXPECT_EQ(prepare_probe_key.execute(std::move(probe_input), prepared_probe_input, stream(), mr()),
            OperatorState::finished);
  ASSERT_EQ(prepared_probe_input->column(probe_key_column_idx)->data_spec().serialize(),
            "rle(for_bitpack,plain)");

  std::unique_ptr<Table> probe_output;
  EXPECT_EQ(probe.execute(std::move(prepared_probe_input), probe_output, stream(), mr()),
            OperatorState::finished);

  RleSemiJoinBuildLeftEmitOperator emit(&build, &probe);
  EXPECT_EQ(drain_matched_ids(emit, stream(), mr()), (std::vector<int32_t>{10, 20, 30}));
}

}  // namespace
