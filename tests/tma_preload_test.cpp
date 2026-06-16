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

#include "test_utils.hpp"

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
#include <string>
#include <vector>

namespace {

using dbcompiler::test::make_int32_column;
using dbcompiler::test::read_column;

class TmaPreloadTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    // Force the runtime to create the primary context so the driver API calls inside LTOIRModule
    // (and the cuFuncSetAttribute used by the preload launch) find a current context.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }
};

// End-to-end test of the TMA-preload reduce path. It guards two things:
//   1. the path runs: JIT-compile the fragments, link the preload kernel variant, execute, and
//      read the result back without crashing (ASSERT_TRUE(is_preload()) pins the linked variant);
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

  std::string const init_src = R"(
extern "C" __device__ void aggregate_init(void* aggregate) {
  *static_cast<long long*>(aggregate) = 0;
}
)";

  // Non-preloaded value column lives in global memory, so it is indexed with global_idx.
  std::string const update_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            CompressionMetadata const* meta,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  auto const* value_col = static_cast<int const*>(column_data(cols->buffer_ptr, 1));
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(static_cast<long long>(value_col[global_idx])));
}
)";

  std::string const merge_src = R"(
extern "C" __device__ void aggregate_merge(void* dst, void const* src) {
  atomicAdd(static_cast<unsigned long long*>(dst),
            *static_cast<unsigned long long const*>(src));
}
)";

  std::string const extract_src = R"(
extern "C" __device__ void aggregate_extract(void const* state, void** output_columns) {
  static_cast<long long*>(output_columns[0])[0] = *static_cast<long long const*>(state);
}
)";

  // Preloaded filter column is loaded into the tile buffer, so it is indexed with local_idx. The
  // `% 3` keeps the kept-set sensitive to the actual preloaded value (tile_rows = 1024 is not a
  // multiple of 3), so loading the wrong tile would change which rows pass.
  std::string const filter_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            CompressionMetadata const* meta,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto const* filter_col = preload_column_data<int>(cols, shared_base, 0u);
  return (filter_col[local_idx] % 3) == 0;
}
)";

  // TODO (2 versions -> 1 version): Revise or delete the ReducePreloadTag arg + is_preload() assert
  // once unified to dual-index.
  dbcompiler::ReduceCodeContainer code(dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
                                       dbcompiler::NvrtcSource{update_src, "aggregate_update.cu"},
                                       dbcompiler::NvrtcSource{merge_src, "aggregate_merge.cu"},
                                       dbcompiler::NvrtcSource{extract_src, "aggregate_extract.cu"},
                                       dbcompiler::NvrtcSource{filter_src, "filter_predicate.cu"},
                                       dbcompiler::ReducePreloadTag{});
  ASSERT_TRUE(code.is_preload());

  dbcompiler::ReduceOperator reduce(&code,
                                    sizeof(int64_t),
                                    {dbcompiler::DataType{dbcompiler::DataType::INT64}},
                                    stream(),
                                    mr(),
                                    /*preload_columns=*/{0u});

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(filter_data, stream()));
  columns.push_back(make_int32_column(value_data, stream()));
  auto input = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(std::move(input), dummy_output, stream(), mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1u);
  ASSERT_EQ(result->num_columns(), 1);

  int64_t const device_sum = read_column<int64_t>(result->column(0), 1, stream())[0];

  int64_t expected_sum = 0;
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    if (filter_data[row_idx] % 3 == 0) { expected_sum += value_data[row_idx]; }
  }

  EXPECT_EQ(device_sum, expected_sum);
}

}  // namespace
