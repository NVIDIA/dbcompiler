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
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

/// Wraps a comparator body in the `sort_less` signature that the sort kernel expects and
/// returns it as an NvrtcSource ready to hand to SortCodeContainer.
dbcompiler::NvrtcSource make_comparator(std::string const& body)
{
  std::string source =
    "extern \"C\" __device__ bool sort_less(\n"
    "    void const* const* columns, unsigned int lhs_row_idx, unsigned int rhs_row_idx) {\n"
    "  " +
    body + "\n}\n";
  return dbcompiler::NvrtcSource{std::move(source), "comparator.cu"};
}

std::vector<dbcompiler::SizeType> get_pos_list(dbcompiler::Column const* column,
                                               rmm::cuda_stream_view stream)
{
  auto const& pos_list = column->pos_list();
  if (!pos_list || pos_list->size() == 0) { return {}; }
  std::vector<dbcompiler::SizeType> host_pos_list(pos_list->size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_pos_list.data(),
                                      pos_list->indices(),
                                      pos_list->size() * sizeof(dbcompiler::SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();
  return host_pos_list;
}

using dbcompiler::test::make_int32_column;

class SortTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }
};

/// NVRTC path: sort a reversed INT32 column ascending using a hand-written CUDA
/// comparator. Output pos_list should be the reverse permutation 9, 8, 7, ..., 0.
TEST_F(SortTest, AscendingInt32ViaNvrtc)
{
  constexpr dbcompiler::SizeType num_rows = 10;

  dbcompiler::SortCodeContainer code(
    make_comparator("auto const* col0 = static_cast<int const*>(columns[0]);\n"
                    "  return col0[lhs_row_idx] < col0[rhs_row_idx];"));
  code.compile();
  dbcompiler::SortOperator sort(&code);

  std::vector<int32_t> col_data(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    col_data[row_idx] = static_cast<int32_t>(num_rows - 1 - row_idx);
  }

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  auto const state = sort.execute(std::move(table), result, stream(), mr());
  EXPECT_EQ(state, dbcompiler::OperatorState::finished);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), num_rows);

  auto const pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), num_rows);
  for (dbcompiler::SizeType output_idx = 0; output_idx < num_rows; ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], num_rows - 1 - output_idx);
  }
}

}  // namespace
