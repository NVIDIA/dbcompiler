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

// End-to-end tests of the groupby path driven through the real LLVM emitter
// (emit_local_groupby) -> libNVVM -> nvJitLink -> the TMA-staged accumulate kernel. They cover the
// column-access modes that matter for emitted groupby code: dense non-preloaded (global_idx),
// dense preloaded (shared tile at local_idx, across a tile boundary), and FOR-bitpacked preloaded
// (staged + decoded). All group by an INT32 key and SUM an INT32 value; the local output is
// (key INT32, sum-partial INT64).

#include "test_utils.hpp"

#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace {

using dbcompiler::test::make_for_bitpack_int32_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::read_column;

class LlvmGroupbyTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }

  // Runs SUM(col1) GROUP BY col0 over `input` via the LLVM emitter and returns the partial output
  // as a key -> sum map. `mapping_preload_columns` (keys) and `aggregate_preload_columns`
  // (measures) are staged per phase; `bitpacked_columns` marks FOR-bitpacked columns. The
  // non-preagg path stages the union of the two preload sets.
  std::map<int32_t, int64_t> run_local_sum_groupby(
    std::unique_ptr<dbcompiler::Table> input,
    std::vector<dbcompiler::SizeType> mapping_preload_columns,
    std::vector<dbcompiler::SizeType> aggregate_preload_columns,
    std::vector<dbcompiler::SizeType> bitpacked_columns,
    bool use_preagg = false)
  {
    using namespace dbcompiler;
    auto key_expr = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto agg_expr = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
    std::vector<std::shared_ptr<Expression const>> keys{key_expr};
    std::vector<AggregationNode::Aggregate> aggregates{
      {agg_expr, AggregationNode::AggregateFunction::SUM}};

    // (INT32 key, INT32 value), dense and non-nullable: one slot each.
    std::vector<DataType> const input_types{DataType{DataType::INT32}, DataType{DataType::INT32}};
    auto bitcode = emit_local_groupby(nullptr,
                                      keys,
                                      aggregates,
                                      input_types,
                                      mapping_preload_columns,
                                      aggregate_preload_columns,
                                      bitpacked_columns);
    LocalGroupbyCodeContainer code{std::move(bitcode.hasher_source),
                                   std::move(bitcode.comparator_source),
                                   std::move(bitcode.init_source),
                                   std::move(bitcode.update_source),
                                   std::move(bitcode.extract_source),
                                   use_preagg};
    code.compile();
    // Small tile (128 rows) so modest inputs still span several tiles (local_idx != global_idx).
    LocalGroupbyOperator op(&code,
                            bitcode.state_size,
                            bitcode.key_input_column_indices,
                            bitcode.key_column_types,
                            bitcode.partial_column_types,
                            mapping_preload_columns,
                            aggregate_preload_columns,
                            /*tile_rows=*/128);

    std::unique_ptr<Table> output;
    op.execute(std::move(input), output, stream(), mr());

    SizeType const num_rows = output->num_rows();
    auto const keys_host    = read_column<int32_t>(output->column(0), num_rows, stream());
    auto const sums_host    = read_column<int64_t>(output->column(1), num_rows, stream());
    std::map<int32_t, int64_t> result;
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      // The standard local path emits one row per group, so keys are unique.
      result[keys_host[row_idx]] += sums_host[row_idx];
    }
    return result;
  }

  // Runs SUM(col1) GROUP BY col0 as a local -> global chain: each chunk is locally grouped into a
  // partial table, all partials feed one GlobalGroupbyOperator, and finalize() merges them. The
  // global phase stages `global_preload` columns of the (dense) local output. Returns key -> sum.
  std::map<int32_t, int64_t> run_local_then_global_sum(
    std::vector<std::unique_ptr<dbcompiler::Table>> chunks,
    std::vector<dbcompiler::SizeType> global_preload)
  {
    using namespace dbcompiler;
    auto key_expr = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto agg_expr = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
    std::vector<std::shared_ptr<Expression const>> keys{key_expr};
    std::vector<AggregationNode::Aggregate> aggregates{
      {agg_expr, AggregationNode::AggregateFunction::SUM}};

    std::vector<DataType> const input_types{DataType{DataType::INT32}, DataType{DataType::INT32}};
    auto local_bitcode = emit_local_groupby(nullptr, keys, aggregates, input_types, {}, {}, {});
    LocalGroupbyCodeContainer local_code{std::move(local_bitcode.hasher_source),
                                         std::move(local_bitcode.comparator_source),
                                         std::move(local_bitcode.init_source),
                                         std::move(local_bitcode.update_source),
                                         std::move(local_bitcode.extract_source)};
    local_code.compile();
    LocalGroupbyOperator local_op(&local_code,
                                  local_bitcode.state_size,
                                  local_bitcode.key_input_column_indices,
                                  local_bitcode.key_column_types,
                                  local_bitcode.partial_column_types);

    // The global input is the local output: 1 key ++ 1 partial (SUM(INT32) widens to INT64).
    std::vector<DataType> const partial_types{DataType{DataType::INT32}, DataType{DataType::INT64}};
    auto global_bitcode =
      emit_global_groupby(keys, aggregates, partial_types, global_preload, /*bitpacked=*/{});
    GlobalGroupbyCodeContainer global_code{std::move(global_bitcode.hasher_source),
                                           std::move(global_bitcode.comparator_source),
                                           std::move(global_bitcode.init_source),
                                           std::move(global_bitcode.update_source),
                                           std::move(global_bitcode.extract_source)};
    global_code.compile();
    GlobalGroupbyOperator global_op(&global_code,
                                    global_bitcode.state_size,
                                    global_bitcode.key_input_column_indices,
                                    global_bitcode.key_column_types,
                                    global_bitcode.final_column_types,
                                    global_preload,
                                    /*tile_rows=*/128);

    for (auto& chunk : chunks) {
      std::unique_ptr<Table> partial;
      local_op.execute(std::move(chunk), partial, stream(), mr());
      std::unique_ptr<Table> ignored;
      global_op.execute(std::move(partial), ignored, stream(), mr());
    }
    global_op.finalize(stream(), mr());
    auto result_table = global_op.release_result();

    SizeType const num_rows = result_table->num_rows();
    auto const keys_host    = read_column<int32_t>(result_table->column(0), num_rows, stream());
    auto const sums_host    = read_column<int64_t>(result_table->column(1), num_rows, stream());
    std::map<int32_t, int64_t> result;
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      result[keys_host[row_idx]] += sums_host[row_idx];
    }
    return result;
  }

  // Builds the (key, value) input table and the expected key -> sum reference for a run of
  // `num_rows` rows: key = row % num_groups, value = value_base + row.
  static std::pair<std::vector<int32_t>, std::vector<int32_t>> make_key_value_data(
    dbcompiler::SizeType num_rows, int32_t num_groups, int32_t value_base)
  {
    std::vector<int32_t> keys(num_rows);
    std::vector<int32_t> values(num_rows);
    for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      keys[row_idx]   = static_cast<int32_t>(row_idx) % num_groups;
      values[row_idx] = value_base + static_cast<int32_t>(row_idx);
    }
    return {keys, values};
  }

  static std::map<int32_t, int64_t> reference_sums(std::vector<int32_t> const& keys,
                                                   std::vector<int32_t> const& values)
  {
    std::map<int32_t, int64_t> expected;
    for (std::size_t row_idx = 0; row_idx < keys.size(); ++row_idx) {
      expected[keys[row_idx]] += values[row_idx];
    }
    return expected;
  }

  std::unique_ptr<dbcompiler::Table> make_table(std::unique_ptr<dbcompiler::Column> key_col,
                                                std::unique_ptr<dbcompiler::Column> value_col,
                                                dbcompiler::SizeType num_rows)
  {
    std::vector<std::unique_ptr<dbcompiler::Column>> columns;
    columns.push_back(std::move(key_col));
    columns.push_back(std::move(value_col));
    return std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));
  }
};

// Dense, nothing staged: every column read from global memory at global_idx.
TEST_F(LlvmGroupbyTest, DenseNoPreload)
{
  constexpr dbcompiler::SizeType num_rows = 4 * 128 + 37;
  auto const [keys, values]               = make_key_value_data(num_rows, /*num_groups=*/7, 1000);
  auto input =
    make_table(make_int32_column(keys, stream()), make_int32_column(values, stream()), num_rows);

  auto const result =
    run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{}, /*bitpacked=*/{});
  EXPECT_EQ(result, reference_sums(keys, values));
}

// Dense, both columns staged into the shared tile across several tile boundaries: the key is hashed
// from the tile at local_idx and the value is summed from the tile at local_idx.
TEST_F(LlvmGroupbyTest, DensePreloadAcrossTileBoundary)
{
  constexpr dbcompiler::SizeType num_rows = 5 * 128 + 11;
  auto const [keys, values]               = make_key_value_data(num_rows, /*num_groups=*/13, 50000);
  auto input =
    make_table(make_int32_column(keys, stream()), make_int32_column(values, stream()), num_rows);

  auto const result =
    run_local_sum_groupby(std::move(input), /*mapping=*/{0u}, /*aggregate=*/{1u}, /*bitpacked=*/{});
  EXPECT_EQ(result, reference_sums(keys, values));
}

// FOR-bitpacked value column staged + decoded from the tile, with a dense non-preloaded key. A
// decode bug or a wrong tile index would corrupt the per-group sums.
TEST_F(LlvmGroupbyTest, ForBitpackValuePreloaded)
{
  constexpr dbcompiler::SizeType num_rows = 6 * 128 + 5;
  // Bounded value range so the encoder picks a small bit_width; nonzero base so the FOR min
  // matters.
  auto const [keys, values] = make_key_value_data(num_rows, /*num_groups=*/9, 1000);
  auto input                = make_table(make_int32_column(keys, stream()),
                                         make_for_bitpack_int32_column(values, stream(), mr()),
                                         num_rows);

  auto const result =
    run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{1u}, /*bitpacked=*/{1u});
  EXPECT_EQ(result, reference_sums(keys, values));
}

// FOR-bitpacked value read from global memory (decoded at global_idx, not staged).
TEST_F(LlvmGroupbyTest, ForBitpackValueGlobal)
{
  constexpr dbcompiler::SizeType num_rows = 3 * 128 + 64;
  auto const [keys, values]               = make_key_value_data(num_rows, /*num_groups=*/5, 7000);
  auto input = make_table(make_int32_column(keys, stream()),
                          make_for_bitpack_int32_column(values, stream(), mr()),
                          num_rows);

  auto const result =
    run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{}, /*bitpacked=*/{1u});
  EXPECT_EQ(result, reference_sums(keys, values));
}

// Preaggregation fast path (use_preagg=true) at low cardinality, so the block-local shared hash map
// does not spill. preload must be empty (the fast path reads global only); the result map sums the
// duplicate per-key partial rows the path may emit.
TEST_F(LlvmGroupbyTest, PreaggFastPathDense)
{
  constexpr dbcompiler::SizeType num_rows = 8192;
  auto const [keys, values]               = make_key_value_data(num_rows, /*num_groups=*/4, 1000);
  auto input =
    make_table(make_int32_column(keys, stream()), make_int32_column(values, stream()), num_rows);

  auto const result = run_local_sum_groupby(
    std::move(input), /*mapping=*/{}, /*aggregate=*/{}, /*bitpacked=*/{}, /*use_preagg=*/true);
  EXPECT_EQ(result, reference_sums(keys, values));
}

// Preaggregation fast path over a FOR-bitpacked value column, decoded from global memory (the fast
// path never stages).
TEST_F(LlvmGroupbyTest, PreaggFastPathForBitpackGlobal)
{
  constexpr dbcompiler::SizeType num_rows = 8192;
  auto const [keys, values]               = make_key_value_data(num_rows, /*num_groups=*/4, 1000);
  auto input = make_table(make_int32_column(keys, stream()),
                          make_for_bitpack_int32_column(values, stream(), mr()),
                          num_rows);

  auto const result = run_local_sum_groupby(
    std::move(input), /*mapping=*/{}, /*aggregate=*/{}, /*bitpacked=*/{1u}, /*use_preagg=*/true);
  EXPECT_EQ(result, reference_sums(keys, values));
}

// Preaggregation fast path with both phases staging: the mapping kernel stages the key column into
// its tile (read at local_idx) and the aggregate kernel stages the value column. Low cardinality so
// no block spills, and num_rows spans several 128-row tiles.
TEST_F(LlvmGroupbyTest, PreaggFastPathDensePreloaded)
{
  constexpr dbcompiler::SizeType num_rows = 8192;
  auto const [keys, values]               = make_key_value_data(num_rows, /*num_groups=*/4, 1000);
  auto input =
    make_table(make_int32_column(keys, stream()), make_int32_column(values, stream()), num_rows);

  auto const result = run_local_sum_groupby(
    std::move(input), /*mapping=*/{0u}, /*aggregate=*/{1u}, /*bitpacked=*/{}, /*use_preagg=*/true);
  EXPECT_EQ(result, reference_sums(keys, values));
}

// Preaggregation fast path staging a FOR-bitpacked value column into the aggregate tile (staged and
// decoded at local_idx), with the key read from global memory in the mapping phase.
TEST_F(LlvmGroupbyTest, PreaggFastPathForBitpackPreloaded)
{
  constexpr dbcompiler::SizeType num_rows = 8192;
  auto const [keys, values]               = make_key_value_data(num_rows, /*num_groups=*/9, 1000);
  auto input = make_table(make_int32_column(keys, stream()),
                          make_for_bitpack_int32_column(values, stream(), mr()),
                          num_rows);

  auto const result = run_local_sum_groupby(
    std::move(input), /*mapping=*/{}, /*aggregate=*/{1u}, /*bitpacked=*/{1u}, /*use_preagg=*/true);
  EXPECT_EQ(result, reference_sums(keys, values));
}

// Local -> global chain over 3 chunks that each contain every key, so the global phase merges a
// key's partials across chunks -- exercising row_equal's rhs resolving a representative from
// another chunk via chunk_layouts[expected.chunk_idx]. Dense, no global staging.
TEST_F(LlvmGroupbyTest, LocalThenGlobalChainDense)
{
  constexpr dbcompiler::SizeType num_rows = 2 * 128 + 19;
  constexpr int32_t num_groups            = 11;
  std::vector<std::unique_ptr<dbcompiler::Table>> chunks;
  std::map<int32_t, int64_t> expected;
  for (int chunk_idx = 0; chunk_idx < 3; ++chunk_idx) {
    auto const [keys, values] = make_key_value_data(num_rows, num_groups, 1000 * (chunk_idx + 1));
    for (std::size_t row = 0; row < keys.size(); ++row) {
      expected[keys[row]] += values[row];
    }
    chunks.push_back(
      make_table(make_int32_column(keys, stream()), make_int32_column(values, stream()), num_rows));
  }

  auto const result = run_local_then_global_sum(std::move(chunks), /*global_preload=*/{});
  EXPECT_EQ(result, expected);
}

// Same chain, but the global phase stages both dense local-output columns (key at position 0, the
// i64 sum partial at position 1) into the shared tile. With 200 groups the local output is 200 rows
// per chunk, so the global accumulate spans more than one 128-row tile (local_idx != global_idx).
TEST_F(LlvmGroupbyTest, LocalThenGlobalChainPreloaded)
{
  constexpr dbcompiler::SizeType num_rows = 3 * 128;
  constexpr int32_t num_groups            = 200;
  std::vector<std::unique_ptr<dbcompiler::Table>> chunks;
  std::map<int32_t, int64_t> expected;
  for (int chunk_idx = 0; chunk_idx < 3; ++chunk_idx) {
    auto const [keys, values] = make_key_value_data(num_rows, num_groups, 100000 * (chunk_idx + 1));
    for (std::size_t row = 0; row < keys.size(); ++row) {
      expected[keys[row]] += values[row];
    }
    chunks.push_back(
      make_table(make_int32_column(keys, stream()), make_int32_column(values, stream()), num_rows));
  }

  auto const result = run_local_then_global_sum(std::move(chunks), /*global_preload=*/{0u, 1u});
  EXPECT_EQ(result, expected);
}

}  // namespace
