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
#include "test_utils.hpp"

#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using dbcompiler::test::make_dict_int32_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_pos_list;
using dbcompiler::test::read_column;

constexpr char sum_init_source[] = R"(
extern "C" __device__ void aggregate_init(void* aggregate) {
  *static_cast<long long*>(aggregate) = 0;
}
)";

constexpr char sum_merge_source[] = R"(
extern "C" __device__ void aggregate_merge(void* dst, void const* src) {
  atomicAdd(static_cast<unsigned long long*>(dst),
            *static_cast<unsigned long long const*>(src));
}
)";

constexpr char sum_extract_source[] = R"(
extern "C" __device__ void aggregate_extract(void const* state,
                                             void* const* output_cols) {
  static_cast<long long*>(output_cols[0u])[0] = *static_cast<long long const*>(state);
}
)";

class TmaPreloadTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    // Force the runtime to create the primary context so the driver API calls inside LTOIRModule
    // (and the cuFuncSetAttribute used by the preload launch) find a current context.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }

  /// Runs a single-chunk SUM reduce built from hand-written NVRTC fragments. Each fragment's
  /// preload set names the input columns it reads from the staged shared-memory tile; the code
  /// container records the set and the operator stages exactly those columns.
  int64_t run_sum_reduce(std::unique_ptr<dbcompiler::Table> input,
                         std::string update_source,
                         std::vector<dbcompiler::SizeType> update_preload_columns,
                         std::optional<std::string> filter_source                 = std::nullopt,
                         std::vector<dbcompiler::SizeType> filter_preload_columns = {})
  {
    std::unique_ptr<dbcompiler::ReduceCodeContainer> code;
    if (filter_source.has_value()) {
      code = std::make_unique<dbcompiler::ReduceCodeContainer>(
        dbcompiler::NvrtcSource{sum_init_source, "aggregate_init.cu"},
        dbcompiler::NvrtcSource{
          std::move(update_source), "aggregate_update.cu", std::move(update_preload_columns)},
        dbcompiler::NvrtcSource{sum_merge_source, "aggregate_merge.cu"},
        dbcompiler::NvrtcSource{sum_extract_source, "aggregate_extract.cu"},
        dbcompiler::NvrtcSource{
          std::move(*filter_source), "filter_predicate.cu", std::move(filter_preload_columns)});
    } else {
      code = std::make_unique<dbcompiler::ReduceCodeContainer>(
        dbcompiler::NvrtcSource{sum_init_source, "aggregate_init.cu"},
        dbcompiler::NvrtcSource{
          std::move(update_source), "aggregate_update.cu", std::move(update_preload_columns)},
        dbcompiler::NvrtcSource{sum_merge_source, "aggregate_merge.cu"},
        dbcompiler::NvrtcSource{sum_extract_source, "aggregate_extract.cu"});
    }
    dbcompiler::test::compile(*code);

    dbcompiler::ReduceOperator reduce(code.get(),
                                      sizeof(int64_t),
                                      {dbcompiler::DataType{dbcompiler::DataType::INT64}},
                                      stream(),
                                      mr());

    std::unique_ptr<dbcompiler::Table> unused_output;
    reduce.execute(std::move(input), unused_output, stream(), mr());
    reduce.finalize(stream(), mr());
    std::unique_ptr<dbcompiler::Table> result = reduce.release_result();
    if (result == nullptr) {
      ADD_FAILURE() << "ReduceOperator returned no result";
      return 0;
    }
    if (result->num_rows() != 1u || result->num_columns() != 1u) {
      ADD_FAILURE() << "ReduceOperator returned an unexpected result shape";
      return 0;
    }
    return read_column<int64_t>(result->column(0), 1, stream())[0];
  }
};

// End-to-end test of the TMA-preload reduce path. It guards two things:
//   1. the path runs: JIT-compile the fragments, link the filtered reduce kernel, execute, and
//      read the result back without crashing;
//   2. preload actually happens: the filter reads a preloaded column from the shared tile buffer
//      at `local_idx`, while the aggregate reads a non-preloaded column at `global_idx`.
//
// The tile boundary is what proves preload is real. With `num_rows` spanning multiple tiles, the
// later tiles have `tile_start > 0`, so `local_idx != global_idx`. Reading the preloaded column at
// `local_idx` is correct only if `cp.async.bulk` truly staged that tile into shared memory; a run
// that skipped the copy, kept the pointer at global, or staged the wrong tile would read a wrong
// row and miss the CPU reference below.
TEST_F(TmaPreloadTest, DualIndexSumAcrossTileBoundary)
{
  // The preload kernel stages `tile_rows` (= 1024) rows per TMA tile. Use a count that is not a
  // multiple of `tile_rows`, so the data spans several tiles and the last one is ragged.
  // The later tiles have `tile_start > 0`, hence `local_idx != global_idx`. `4 * 1024 + 1` = 4097
  // is four full tiles plus a 1-row tail, whose 4B copy exercises the < 16B scalar-tail path.
  constexpr dbcompiler::SizeType num_rows = 4 * 1024 + 1;

  // col 0 (preloaded, read at local_idx by the predicate) and col 1 (not preloaded, read at
  // global_idx by the aggregate). They hold disjoint value ranges so that staging the wrong source
  // column into col 0's shared tile buffer would change the kept-set: col 0 == row index drives the
  // `% 3` predicate; col 1 == 100000 + row index is what the aggregate sums.
  std::vector<int32_t> filter_data(num_rows);
  std::vector<int32_t> value_data(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    filter_data[row_idx] = static_cast<int32_t>(row_idx);
    value_data[row_idx]  = static_cast<int32_t>(100000 + row_idx);
  }

  // Non-preloaded value column lives in global memory, so it is indexed with global_idx.
  std::string const update_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  auto const* value_col = static_cast<int const*>(slot_ptr(cols, 1u));
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(static_cast<long long>(value_col[global_idx])));
}
)";

  // Preloaded filter column is loaded into the tile buffer, so it is indexed with local_idx. The
  // `% 3` keeps the kept-set sensitive to the actual preloaded value (tile_rows = 1024 is not a
  // multiple of 3), so loading the wrong tile would change which rows pass.
  std::string const filter_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto const* filter_col = static_cast<int const*>(preload_slot_ptr(cols, shared_base, 0u));
  return (filter_col[local_idx] % 3) == 0;
}
)";

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(filter_data, stream()));
  columns.push_back(make_int32_column(value_data, stream()));
  auto input = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  int64_t const device_sum = run_sum_reduce(std::move(input),
                                            update_src,
                                            /*update_preload_columns=*/{},
                                            filter_src,
                                            /*filter_preload_columns=*/{0u});

  int64_t expected_sum = 0;
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    if (filter_data[row_idx] % 3 == 0) { expected_sum += value_data[row_idx]; }
  }

  EXPECT_EQ(device_sum, expected_sum);
}

// NVRTC variant of per-slot staging: column 0 is dictionary-encoded with a FOR-bitpacked position
// list, so preloading it stages the position-list slot (not the data slot). The update fragment
// decodes the staged code at `local_idx` via `decode_for_bitpack_staged_pos_list` and gathers the
// dictionary value from global memory. num_rows spans several 1024-row tiles, so staging the wrong
// slot, tile, or byte count would miss the CPU reference.
TEST_F(TmaPreloadTest, DictStagedPosListSumAcrossTileBoundary)
{
  constexpr dbcompiler::SizeType num_rows  = 4 * 1024 + 1;
  constexpr dbcompiler::SizeType dict_size = 613;  // prime, so codes never align with the tile

  std::vector<int32_t> dict_values(dict_size);
  for (dbcompiler::SizeType entry_idx = 0; entry_idx < dict_size; ++entry_idx) {
    dict_values[entry_idx] = 100000 + 7 * static_cast<int32_t>(entry_idx);
  }
  std::vector<dbcompiler::SizeType> codes(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    codes[row_idx] = (row_idx * 31) % dict_size;
  }

  std::string const update_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  unsigned int const code = static_cast<unsigned int>(decode_for_bitpack_slot_i32(
    cols, preload_slot_ptr(cols, shared_base, 1u), 1u, local_idx));
  auto const* dict_values = static_cast<int const*>(slot_ptr(cols, 0u));
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(static_cast<long long>(dict_values[code])));
}
)";

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    make_dict_int32_column(dict_values, codes, /*bitpack_codes=*/true, stream(), mr()));
  auto input = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  int64_t const device_sum =
    run_sum_reduce(std::move(input), update_src, /*update_preload_columns=*/{0u});

  int64_t expected_sum = 0;
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    expected_sum += dict_values[codes[row_idx]];
  }

  EXPECT_EQ(device_sum, expected_sum);
}

// Two dictionary columns aliasing ONE dense position list, both preloaded: the layout dedups the
// staged slot to a single shared slice and stage_tile issues its copy once. The update fragment
// reads each column's staged position-list slice at `local_idx` -- both resolve to the same shared
// bytes -- and gathers from the two dictionaries in global memory. num_rows spans several 1024-row
// tiles, so staging the wrong tile misses the CPU reference, and a mismatch between the barrier's
// expected transaction bytes and the copies actually issued would hang the launch.
TEST_F(TmaPreloadTest, SharedPosListStagedOnceAcrossAliasedColumns)
{
  constexpr dbcompiler::SizeType num_rows  = 4 * 1024 + 1;
  constexpr dbcompiler::SizeType dict_size = 613;  // prime, so codes never align with the tile

  std::vector<int32_t> dict0_values(dict_size);
  std::vector<int32_t> dict1_values(dict_size);
  for (dbcompiler::SizeType entry_idx = 0; entry_idx < dict_size; ++entry_idx) {
    dict0_values[entry_idx] = 100000 + 3 * static_cast<int32_t>(entry_idx);
    dict1_values[entry_idx] = 200000 + 7 * static_cast<int32_t>(entry_idx);
  }
  std::vector<dbcompiler::SizeType> codes(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    codes[row_idx] = (row_idx * 31) % dict_size;
  }

  std::string const update_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  auto const* codes0 =
    static_cast<unsigned int const*>(preload_slot_ptr(cols, shared_base, 1u));
  auto const* codes1 =
    static_cast<unsigned int const*>(preload_slot_ptr(cols, shared_base, 3u));
  auto const* dict0 = static_cast<int const*>(slot_ptr(cols, 0u));
  auto const* dict1 = static_cast<int const*>(slot_ptr(cols, 2u));
  long long const row_sum = static_cast<long long>(dict0[codes0[local_idx]]) +
                            static_cast<long long>(dict1[codes1[local_idx]]);
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(row_sum));
}
)";

  std::shared_ptr<dbcompiler::PositionList> const shared_pos_list =
    make_pos_list(codes, stream(), mr());
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(dict0_values, stream()));
  columns.push_back(make_int32_column(dict1_values, stream()));
  columns[0]->reindex(shared_pos_list);
  columns[1]->reindex(shared_pos_list);
  auto input = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  // The aliased position-list slots must resolve to one staged slice reserved exactly once:
  // column 1 carries column 0's offset tagged with the alias flag.
  dbcompiler::ColumnLayoutResult const layout = input->column_layout({0u, 1u}, 1024u, stream());
  EXPECT_EQ(layout.cols.shared_offset[3],
            layout.cols.shared_offset[1] | dbcompiler::column_layout_alias_flag);
  EXPECT_EQ(layout.tile_buffer_bytes, 1024u * sizeof(dbcompiler::SizeType) + 16u);

  int64_t const device_sum =
    run_sum_reduce(std::move(input), update_src, /*update_preload_columns=*/{0u, 1u});

  int64_t expected_sum = 0;
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    expected_sum += dict0_values[codes[row_idx]] + dict1_values[codes[row_idx]];
  }

  EXPECT_EQ(device_sum, expected_sum);
}

// Regression: a ColumnLayout built over a table carrying an unpreloaded RLE column populates that
// column's whole-column metadata (num_runs) so the RLE semi-join probe can read it from the layout,
// while the RLE buffer itself stays unstaged and requesting it for preload fails loudly (its codec
// cannot be expanded from a shared tile). Q21_rle hits this: its probe input carries an unpreloaded
// RLE l_orderkey column whose probe kernel sources num_runs from the ColumnLayout.
TEST_F(TmaPreloadTest, ColumnLayoutFillsMetadataForNonPreloadedRleColumn)
{
  std::vector<int64_t> host_values(16);
  for (int row_idx = 0; row_idx < 16; ++row_idx) {
    host_values[row_idx] = row_idx < 8 ? 1 : 2;
  }
  std::unique_ptr<rmm::device_buffer> d_values =
    dbcompiler::test::copy_host_to_device(host_values, stream());
  stream().synchronize();
  dbcompiler::EncodedSequence rle_data = dbcompiler::encode_rle<int64_t>(
    static_cast<int64_t const*>(d_values->data()), 16, stream(), mr());
  ASSERT_EQ(rle_data.spec().kind(), dbcompiler::CodecKind::rle);
  unsigned int const expected_num_runs = rle_data.slot(0).metadata.rle.num_runs;  // 2 runs

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(std::make_unique<dbcompiler::Column>(
    dbcompiler::DataType{dbcompiler::DataType::INT64}, 16, std::move(rle_data)));
  columns.push_back(make_int32_column(
    {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160}, stream()));
  auto input = std::make_unique<dbcompiler::Table>(16u, std::move(columns));

  // No preload columns: must not throw even though column 0 is RLE. The RLE data slot stays a
  // not-preloaded sentinel, but its metadata (num_runs) is filled so the probe kernel can use it.
  dbcompiler::ColumnLayoutResult layout;
  ASSERT_NO_THROW(layout = input->column_layout({}, 1024u, stream()));
  EXPECT_EQ(layout.cols.shared_offset[0], dbcompiler::column_layout_not_preloaded);
  EXPECT_EQ(layout.cols.comp_metadata[0].rle.num_runs, expected_num_runs);

  // The RLE column is three nodes, so it holds slots 0..2 and the next column starts at 3. The
  // interior node has parameters and no payload; the two streams below it have payloads and no
  // parameters. This is the shape the run-oriented probe kernel addresses by constant offset.
  EXPECT_EQ(layout.cols.num_slots, 4u);
  EXPECT_EQ(layout.cols.buffer_ptr[0], nullptr);
  EXPECT_NE(layout.cols.buffer_ptr[1], nullptr);
  EXPECT_NE(layout.cols.buffer_ptr[2], nullptr);
  EXPECT_EQ(layout.cols.buffer_ptr[3], input->column(1)->data());
  // Interior nodes never stage: only a column's value root or its position list is ever a
  // candidate, and this column's root is not stageable at all.
  EXPECT_EQ(layout.cols.shared_offset[1], dbcompiler::column_layout_not_preloaded);
  EXPECT_EQ(layout.cols.shared_offset[2], dbcompiler::column_layout_not_preloaded);

  // Requesting the RLE column for preload still fails loudly (its codec is not stageable).
  EXPECT_THROW((void)input->column_layout({0u}, 1024u, stream()), dbcompiler::NotImplementedError);
}

// Preload an INT64 FOR-bitpack-encoded DATA column (not a position list) and decode it from the
// staged shared tile via decode_for_bitpack_staged_data<long long>. This is the exact staging +
// decode path tpch_q9_compressed uses for join3's l_suppkey/l_partkey. num_rows spans several
// 1024-row tiles with a wide value range (multi-bit FOR-bitpack width), so a wrong staged byte
// count, tile, or bit offset misses the CPU reference.
TEST_F(TmaPreloadTest, Int64ForBitpackDataPreloadDecode)
{
  constexpr dbcompiler::SizeType num_rows = 4 * 1024 + 1;
  std::vector<int64_t> values(num_rows);
  int64_t expected_sum = 0;
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    values[row_idx] = 1000 + static_cast<int64_t>(row_idx) * 5000;  // range -> ~23-bit FOR width
    expected_sum += values[row_idx];
  }

  std::string const update_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  long long const value =
    decode_for_bitpack_slot_i64(cols, preload_slot_ptr(cols, shared_base, 0u), 0u, local_idx);
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(value));
}
)";

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(dbcompiler::test::make_for_bitpack_column<int64_t>(
    values, dbcompiler::DataType{dbcompiler::DataType::INT64}, stream(), mr()));
  auto input = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  int64_t const device_sum =
    run_sum_reduce(std::move(input), update_src, /*update_preload_columns=*/{0u});
  EXPECT_EQ(device_sum, expected_sum);
}

// A LINEAR column staged and decoded from the shared tile, where the residual comes from the
// tile-local row and the line from the global row. A line evaluated at the wrong row shifts every
// tile but the first, which the total catches.
TEST_F(TmaPreloadTest, LinearDataPreloadDecode)
{
  constexpr dbcompiler::SizeType num_rows = 4 * 1024 + 7;
  std::vector<int64_t> values(num_rows);
  int64_t expected_sum = 0;
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    values[row_idx] = 5'000'000'000 + 12'345 * row_idx - static_cast<int64_t>(row_idx % 811);
    expected_sum += values[row_idx];
  }

  std::string const update_src = R"(
#include <dbcompiler/compression/linear_device.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  long long const value = decode_linear_slot_i64(
    cols, preload_slot_ptr(cols, shared_base, 0u), 0u, local_idx, global_idx);
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(value));
}
)";

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(dbcompiler::test::make_linear_int64_column(values, stream(), mr()));
  ASSERT_GT(columns.back()->data_sequence().slot(0).metadata.linear.bit_width, 0u);
  auto input = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  int64_t const device_sum =
    run_sum_reduce(std::move(input), update_src, /*update_preload_columns=*/{0u});
  EXPECT_EQ(device_sum, expected_sum);
}

}  // namespace
