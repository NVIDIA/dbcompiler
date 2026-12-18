/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// End-to-end tests of the groupby path driven through the real LLVM emitter
// (emit_local_groupby) -> libNVVM -> nvJitLink -> the TMA-staged accumulate kernel. They cover the
// column-access modes that matter for emitted groupby code: dense non-preloaded (global_idx),
// dense preloaded (shared tile at local_idx, across a tile boundary), and FOR-bitpacked preloaded
// (staged + decoded). It also covers position-list-backed STRING keys whose StringView words must
// be gathered after resolving their row indices.

#include "compile_utilities.hpp"
#include "test_utils.hpp"

#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using dbcompiler::test::make_for_bitpack_int32_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::make_pos_list;
using dbcompiler::test::make_string_column;
using dbcompiler::test::read_column;
using dbcompiler::test::read_strings;

class LlvmGroupbyTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override { DBCOMPILER_CUDA_TRY(cudaFree(nullptr)); }

  static std::unique_ptr<dbcompiler::GlobalGroupbyCodeContainer> make_global_groupby_code(
    dbcompiler::GlobalGroupbyBitcode& bitcode)
  {
    using namespace dbcompiler;
    if (bitcode.has_row_pack) {
      return std::make_unique<GlobalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                          std::move(bitcode.comparator_source),
                                                          std::move(bitcode.row_pack_source),
                                                          std::move(bitcode.row_unpack_source),
                                                          std::move(bitcode.init_source),
                                                          std::move(bitcode.update_source),
                                                          std::move(bitcode.extract_source));
    }
    return std::make_unique<GlobalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                        std::move(bitcode.comparator_source),
                                                        std::move(bitcode.init_source),
                                                        std::move(bitcode.update_source),
                                                        std::move(bitcode.extract_source));
  }

  // Runs SUM(col1) GROUP BY col0 over `input` via the LLVM emitter and returns the partial output
  // as a key -> sum map. `mapping_preload_columns` (keys) and `aggregate_preload_columns`
  // (measures) are staged per phase. The non-preagg path stages the union of the two preload sets.
  std::map<int32_t, int64_t> run_local_sum_groupby(
    std::unique_ptr<dbcompiler::Table> input,
    std::vector<dbcompiler::SizeType> mapping_preload_columns,
    std::vector<dbcompiler::SizeType> aggregate_preload_columns,
    bool use_preagg = false)
  {
    using namespace dbcompiler;
    std::vector<ColumnDescriptor> const input_columns = input->column_descriptors();
    auto key_expr = std::make_shared<ColumnRefExpression>(0u, input_columns[0].type);
    auto agg_expr = std::make_shared<ColumnRefExpression>(1u, input_columns[1].type);
    std::vector<std::shared_ptr<Expression const>> keys{key_expr};
    std::vector<AggregationNode::Aggregate> aggregates{
      {agg_expr, AggregationNode::AggregateFunction::SUM}};

    auto bitcode = emit_local_groupby(
      nullptr, keys, aggregates, input_columns, mapping_preload_columns, aggregate_preload_columns);
    LocalGroupbyCodeContainer code{std::move(bitcode.hasher_source),
                                   std::move(bitcode.comparator_source),
                                   std::move(bitcode.init_source),
                                   std::move(bitcode.update_source),
                                   std::move(bitcode.extract_source),
                                   use_preagg};
    dbcompiler::test::compile(code);
    // Small tile (128 rows) so modest inputs still span several tiles (local_idx != global_idx).
    LocalGroupbyOperator op(&code,
                            bitcode.state_size,
                            bitcode.key_input_column_indices,
                            bitcode.key_column_types,
                            bitcode.partial_column_types,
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

  // Runs the same local SUM groupby with a STRING key. The output must contain one row per logical
  // string key; rejecting duplicate output keys prevents the host-side map from hiding a comparator
  // bug that materializes several groups with the same extracted key.
  std::map<std::string, int64_t> run_local_string_sum_groupby(
    std::unique_ptr<dbcompiler::Table> input,
    std::vector<dbcompiler::SizeType> mapping_preload_columns)
  {
    using namespace dbcompiler;
    std::vector<ColumnDescriptor> const input_columns = input->column_descriptors();
    auto key_expr = std::make_shared<ColumnRefExpression>(0u, input_columns[0].type);
    auto agg_expr = std::make_shared<ColumnRefExpression>(1u, input_columns[1].type);
    std::vector<std::shared_ptr<Expression const>> keys{key_expr};
    std::vector<AggregationNode::Aggregate> aggregates{
      {agg_expr, AggregationNode::AggregateFunction::SUM}};

    auto bitcode =
      emit_local_groupby(nullptr, keys, aggregates, input_columns, mapping_preload_columns, {});
    LocalGroupbyCodeContainer code{std::move(bitcode.hasher_source),
                                   std::move(bitcode.comparator_source),
                                   std::move(bitcode.init_source),
                                   std::move(bitcode.update_source),
                                   std::move(bitcode.extract_source)};
    dbcompiler::test::compile(code);
    LocalGroupbyOperator op(&code,
                            bitcode.state_size,
                            bitcode.key_input_column_indices,
                            bitcode.key_column_types,
                            bitcode.partial_column_types,
                            /*tile_rows=*/128);

    std::unique_ptr<Table> output;
    op.execute(std::move(input), output, stream(), mr());

    SizeType const num_rows = output->num_rows();
    std::vector<std::string> const keys_host =
      read_strings(output->column(0), num_rows, stream(), mr());
    std::vector<int64_t> const sums_host =
      read_column<int64_t>(output->column(1), num_rows, stream());
    std::map<std::string, int64_t> result;
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      bool const inserted = result.emplace(keys_host[row_idx], sums_host[row_idx]).second;
      EXPECT_TRUE(inserted) << "duplicate group for key " << keys_host[row_idx];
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

    std::vector<ColumnDescriptor> const input_columns = chunks.front()->column_descriptors();
    auto local_bitcode = emit_local_groupby(nullptr, keys, aggregates, input_columns, {}, {});
    LocalGroupbyCodeContainer local_code{std::move(local_bitcode.hasher_source),
                                         std::move(local_bitcode.comparator_source),
                                         std::move(local_bitcode.init_source),
                                         std::move(local_bitcode.update_source),
                                         std::move(local_bitcode.extract_source)};
    dbcompiler::test::compile(local_code);
    LocalGroupbyOperator local_op(&local_code,
                                  local_bitcode.state_size,
                                  local_bitcode.key_input_column_indices,
                                  local_bitcode.key_column_types,
                                  local_bitcode.partial_column_types);

    // The global input is the local output: 1 key ++ 1 partial (SUM(INT32) widens to INT64), with
    // the key addressing its position there rather than its input column.
    LocalOutputInterface const local_output =
      describe_local_output(local_bitcode.key_column_types, local_bitcode.partial_column_types);
    auto global_bitcode = emit_global_groupby(local_output.keys,
                                              aggregates,
                                              local_output.columns,
                                              global_preload,
                                              GlobalGroupbyInputMode::merge_partials);
    std::unique_ptr<GlobalGroupbyCodeContainer> global_code =
      make_global_groupby_code(global_bitcode);
    dbcompiler::test::compile(*global_code);
    GlobalGroupbyResultOperator global_op(global_code.get(),
                                          global_bitcode.state_size,
                                          global_bitcode.key_input_column_indices,
                                          global_bitcode.key_column_types,
                                          global_bitcode.final_column_types,
                                          false,
                                          /*cardinality_upper_bound=*/0,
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

  // Runs SUM(col1) GROUP BY col0 with no local phase: raw chunks go straight to one
  // GlobalGroupbyOperator, whose emitted fragments address the raw input's own columns and fold raw
  // measures rather than partials. The accumulate stages `global_preload` columns. The INT32 key
  // packs into the slots, so a nonzero `cardinality_upper_bound` selects eager accumulation. With
  // `alternate_streams`, every other chunk is submitted on a second stream that is not synchronized
  // before finalize(). Returns key -> sum.
  std::map<int32_t, int64_t> run_global_only_sum(
    std::vector<std::unique_ptr<dbcompiler::Table>> chunks,
    std::vector<dbcompiler::SizeType> global_preload,
    dbcompiler::SizeType cardinality_upper_bound = 0,
    bool alternate_streams                       = false)
  {
    using namespace dbcompiler;
    auto key_expr = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
    auto agg_expr = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32});
    std::vector<std::shared_ptr<Expression const>> keys{key_expr};
    std::vector<AggregationNode::Aggregate> aggregates{
      {agg_expr, AggregationNode::AggregateFunction::SUM}};

    // No local phase in front, so the columns the global phase reads are the input's own.
    std::vector<ColumnDescriptor> const input_columns = chunks.front()->column_descriptors();
    auto bitcode                                      = emit_global_groupby(
      keys, aggregates, input_columns, global_preload, GlobalGroupbyInputMode::fold_rows);
    std::unique_ptr<GlobalGroupbyCodeContainer> code = make_global_groupby_code(bitcode);
    dbcompiler::test::compile(*code);
    GlobalGroupbyResultOperator op(code.get(),
                                   bitcode.state_size,
                                   bitcode.key_input_column_indices,
                                   bitcode.key_column_types,
                                   bitcode.final_column_types,
                                   false,
                                   cardinality_upper_bound,
                                   /*tile_rows=*/128);

    // The chunks were uploaded on the fixture stream, which a non-blocking second stream does not
    // wait for.
    rmm::cuda_stream second_stream;
    if (alternate_streams) { stream().sync(); }
    for (std::size_t chunk_idx = 0; chunk_idx < chunks.size(); ++chunk_idx) {
      std::unique_ptr<Table> ignored;
      bool const use_second_stream = alternate_streams && chunk_idx % 2 == 1;
      op.execute(std::move(chunks[chunk_idx]),
                 ignored,
                 use_second_stream ? cuda::stream_ref{second_stream} : stream(),
                 mr());
    }
    op.finalize(stream(), mr());
    auto result_table = op.release_result();

    SizeType const num_rows = result_table->num_rows();
    auto const keys_host    = read_column<int32_t>(result_table->column(0), num_rows, stream());
    auto const sums_host    = read_column<int64_t>(result_table->column(1), num_rows, stream());
    std::map<int32_t, int64_t> result;
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      bool const inserted = result.emplace(keys_host[row_idx], sums_host[row_idx]).second;
      EXPECT_TRUE(inserted) << "duplicate group for key " << keys_host[row_idx];
    }
    return result;
  }

  // Runs SUM over one or more leading STRING key columns with no local phase. A vector is used as
  // the map key so the same helper covers independently routed compound keys.
  std::map<std::vector<std::string>, int64_t> run_global_only_string_sum_groupby(
    std::vector<std::unique_ptr<dbcompiler::Table>> chunks,
    dbcompiler::SizeType num_key_columns,
    std::vector<dbcompiler::SizeType> global_preload)
  {
    using namespace dbcompiler;
    std::vector<ColumnDescriptor> const input_columns = chunks.front()->column_descriptors();
    std::vector<std::shared_ptr<Expression const>> keys;
    keys.reserve(num_key_columns);
    for (SizeType key_column_idx = 0; key_column_idx < num_key_columns; ++key_column_idx) {
      keys.push_back(
        std::make_shared<ColumnRefExpression>(key_column_idx, input_columns[key_column_idx].type));
    }
    std::shared_ptr<Expression const> aggregate_expression =
      std::make_shared<ColumnRefExpression>(num_key_columns, input_columns[num_key_columns].type);
    std::vector<AggregationNode::Aggregate> aggregates{
      {aggregate_expression, AggregationNode::AggregateFunction::SUM}};

    GlobalGroupbyBitcode bitcode = emit_global_groupby(
      keys, aggregates, input_columns, global_preload, GlobalGroupbyInputMode::fold_rows);
    std::unique_ptr<GlobalGroupbyCodeContainer> code = make_global_groupby_code(bitcode);
    dbcompiler::test::compile(*code);
    GlobalGroupbyResultOperator op(code.get(),
                                   bitcode.state_size,
                                   bitcode.key_input_column_indices,
                                   bitcode.key_column_types,
                                   bitcode.final_column_types,
                                   false,
                                   /*cardinality_upper_bound=*/0,
                                   /*tile_rows=*/128);

    for (std::unique_ptr<Table>& chunk : chunks) {
      std::unique_ptr<Table> ignored;
      op.execute(std::move(chunk), ignored, stream(), mr());
    }
    op.finalize(stream(), mr());
    std::unique_ptr<Table> result_table = op.release_result();

    SizeType const num_rows = result_table->num_rows();
    std::vector<std::vector<std::string>> output_keys(num_key_columns);
    for (SizeType key_column_idx = 0; key_column_idx < num_key_columns; ++key_column_idx) {
      output_keys[key_column_idx] =
        read_strings(result_table->column(key_column_idx), num_rows, stream(), mr());
    }
    std::vector<int64_t> const sums =
      read_column<int64_t>(result_table->column(num_key_columns), num_rows, stream());

    std::map<std::vector<std::string>, int64_t> result;
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      std::vector<std::string> key;
      key.reserve(num_key_columns);
      for (SizeType key_column_idx = 0; key_column_idx < num_key_columns; ++key_column_idx) {
        key.push_back(output_keys[key_column_idx][row_idx]);
      }
      bool const inserted = result.emplace(std::move(key), sums[row_idx]).second;
      EXPECT_TRUE(inserted) << "duplicate compound STRING group";
    }
    return result;
  }

  // Builds `num_chunks` chunks of `num_rows` rows each over `num_groups` keys, so every key recurs
  // in every chunk, and returns them with the key -> sum reference they imply.
  std::pair<std::vector<std::unique_ptr<dbcompiler::Table>>, std::map<int32_t, int64_t>>
  make_recurring_key_chunks(dbcompiler::SizeType num_rows, int32_t num_groups, int num_chunks)
  {
    std::vector<std::unique_ptr<dbcompiler::Table>> chunks;
    std::map<int32_t, int64_t> expected;
    for (int chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
      auto const [keys, values] = make_key_value_data(num_rows, num_groups, 1000 * (chunk_idx + 1));
      for (std::size_t row = 0; row < keys.size(); ++row) {
        expected[keys[row]] += values[row];
      }
      chunks.push_back(make_table(
        make_int32_column(keys, stream()), make_int32_column(values, stream()), num_rows));
    }
    return {std::move(chunks), expected};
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

  template <typename Value>
  static std::map<int32_t, int64_t> reference_sums(std::vector<int32_t> const& keys,
                                                   std::vector<Value> const& values)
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

TEST_F(LlvmGroupbyTest, RunAggregationEmitsOnlyConsumedFragments)
{
  using namespace dbcompiler;
  DataType const type{DataType::INT64};
  std::vector<ColumnDescriptor> const input_columns{
    ColumnDescriptor{.type = type, .value_spec = rle_spec(plain_spec(), plain_spec())},
    ColumnDescriptor{.type = type}};
  std::vector<std::shared_ptr<Expression const>> const keys{
    std::make_shared<ColumnRefExpression>(0, type)};
  std::vector<AggregationNode::Aggregate> const aggregates{
    {std::make_shared<ColumnRefExpression>(1, type), AggregationNode::AggregateFunction::SUM}};
  GlobalGroupbyBitcode const run = emit_rle_run_aggregate(keys, aggregates, input_columns);
  EXPECT_TRUE(run.hasher_source.bitcode.empty());
  EXPECT_TRUE(run.comparator_source.bitcode.empty());
  EXPECT_TRUE(run.init_source.bitcode.empty());
  EXPECT_FALSE(run.run_source.bitcode.empty());
  EXPECT_TRUE(run.update_source.bitcode.empty());
  EXPECT_TRUE(run.row_pack_source.bitcode.empty());
  EXPECT_TRUE(run.row_unpack_source.bitcode.empty());
  EXPECT_TRUE(run.extract_source.bitcode.empty());
  EXPECT_TRUE(run.uses_rle_runs);
  EXPECT_TRUE(run.has_row_pack);

  GlobalGroupbyBitcode const hash =
    emit_global_groupby(keys, aggregates, input_columns, {}, GlobalGroupbyInputMode::fold_rle_runs);
  EXPECT_FALSE(hash.hasher_source.bitcode.empty());
  EXPECT_FALSE(hash.comparator_source.bitcode.empty());
  EXPECT_FALSE(hash.init_source.bitcode.empty());
  EXPECT_EQ(run.key_column_types, hash.key_column_types);
  EXPECT_EQ(run.final_column_types, hash.final_column_types);
  EXPECT_EQ(run.state_size, hash.state_size);
}

TEST_F(LlvmGroupbyTest, KeyOnlyPreaggEmitsOneRepresentativePerBlockAfterFiltering)
{
  using namespace dbcompiler;
  // Two blocks each see both qualifying keys. The fourth dictionary entry is never referenced.
  constexpr SizeType num_rows = 25600;
  std::vector<SizeType> codes(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    codes[row_idx] = row_idx % 3;
  }
  auto const make_input = [&](std::vector<int32_t> const& dictionary) {
    return dbcompiler::test::single_col_table(
      dbcompiler::test::make_dict_for_bitpack_int32_column(dictionary, codes, stream(), mr()));
  };
  auto key = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  BinaryExpression const predicate{
    BinaryOperator::LESS, key, std::make_shared<LiteralExpression>(30)};
  for (bool use_dict_preagg : {false, true}) {
    SCOPED_TRACE(use_dict_preagg);
    std::unique_ptr<Table> input = make_input({20, 10, 30, 0});
    LocalGroupbyBitcode bitcode =
      emit_local_groupby(&predicate, {key}, {}, input->column_descriptors(), {0}, {});
    ASSERT_EQ(bitcode.state_size, 0u);
    ASSERT_TRUE(bitcode.partial_column_types.empty());
    LocalGroupbyCodeContainer code{std::move(bitcode.hasher_source),
                                   std::move(bitcode.comparator_source),
                                   std::move(bitcode.init_source),
                                   std::move(bitcode.update_source),
                                   std::move(bitcode.extract_source),
                                   std::move(bitcode.filter_source),
                                   /*use_preagg=*/true,
                                   use_dict_preagg,
                                   /*keys_only=*/true};
    dbcompiler::test::compile(code);
    EXPECT_EQ(code.init_kernel(), nullptr);
    EXPECT_NE(code.preagg_mapping_kernel(), nullptr);
    EXPECT_EQ(code.preagg_aggregate_kernel(), nullptr);
    LocalGroupbyOperator op(&code,
                            bitcode.state_size,
                            bitcode.key_input_column_indices,
                            bitcode.key_column_types,
                            bitcode.partial_column_types,
                            /*tile_rows=*/128);
    std::unique_ptr<Table> output;
    op.execute(std::move(input), output, stream(), mr());
    ASSERT_EQ(output->num_columns(), 1u);
    ASSERT_EQ(output->num_rows(), 4u);
    std::vector<int32_t> keys =
      read_column<int32_t>(output->column(0), output->num_rows(), stream());
    std::sort(keys.begin(), keys.end());
    EXPECT_EQ(keys, (std::vector<int32_t>{10, 10, 20, 20}));

    op.execute(make_input({30, 40, 50, 0}), output, stream(), mr());
    ASSERT_EQ(output->num_columns(), 1u);
    EXPECT_EQ(output->num_rows(), 0u);
  }
}

TEST_F(LlvmGroupbyTest, KeyOnlyPreaggSpillDiscardsOtherBlocksOutput)
{
  using namespace dbcompiler;
  // Alternating tiles go to different blocks. One sees a single key and can emit it, while
  // the other overflows shared memory. The fallback must return just one copy of every key.
  constexpr SizeType tile_rows = 128;
  constexpr SizeType num_rows  = 25600;
  std::vector<int32_t> keys(num_rows, 0);
  int32_t next_key = 0;
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    if ((row_idx / tile_rows) % 2 == 0) { keys[row_idx] = next_key++; }
  }
  std::unique_ptr<Table> input = dbcompiler::test::make_int32_table(keys, stream());
  auto key = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  LocalGroupbyBitcode bitcode =
    emit_local_groupby(nullptr, {key}, {}, input->column_descriptors(), {}, {});
  LocalGroupbyCodeContainer code{std::move(bitcode.hasher_source),
                                 std::move(bitcode.comparator_source),
                                 std::move(bitcode.init_source),
                                 std::move(bitcode.update_source),
                                 std::move(bitcode.extract_source),
                                 /*use_preagg=*/true,
                                 /*use_dict_preagg=*/false,
                                 /*keys_only=*/true};
  dbcompiler::test::compile(code);
  LocalGroupbyOperator op(&code,
                          bitcode.state_size,
                          bitcode.key_input_column_indices,
                          bitcode.key_column_types,
                          bitcode.partial_column_types,
                          tile_rows);
  std::unique_ptr<Table> output;
  op.execute(std::move(input), output, stream(), mr());
  ASSERT_EQ(output->num_columns(), 1u);
  ASSERT_EQ(output->num_rows(), num_rows / 2);
  std::vector<int32_t> result =
    read_column<int32_t>(output->column(0), output->num_rows(), stream());
  std::sort(result.begin(), result.end());
  for (int32_t expected = 0; expected < next_key; ++expected) {
    ASSERT_EQ(result[expected], expected);
  }
}

// Dense, nothing staged: every column read from global memory at global_idx.
TEST_F(LlvmGroupbyTest, DenseNoPreload)
{
  constexpr dbcompiler::SizeType num_rows = 4 * 128 + 37;
  auto const [keys, values]               = make_key_value_data(num_rows, /*num_groups=*/7, 1000);
  auto input =
    make_table(make_int32_column(keys, stream()), make_int32_column(values, stream()), num_rows);

  auto const result = run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{});
  EXPECT_EQ(result, reference_sums(keys, values));
}

TEST_F(LlvmGroupbyTest, DenseInt64Value)
{
  std::vector<int32_t> const keys{1, 2, 1, 2};
  std::vector<int64_t> const values{int64_t{1} << 40, int64_t{1} << 39, int64_t{3}, int64_t{5}};
  auto input =
    make_table(make_int32_column(keys, stream()), make_int64_column(values, stream()), keys.size());

  auto const result = run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{});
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

  auto const result = run_local_sum_groupby(std::move(input), /*mapping=*/{0u}, /*aggregate=*/{1u});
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

  auto const result = run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{1u});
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

  auto const result = run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{});
  EXPECT_EQ(result, reference_sums(keys, values));
}

// A STRING column with a position list addresses logical rows through dictionary indices. Hash,
// equality, and extract must all resolve the same StringView word. The staged run additionally
// checks that the incoming row reads its position-list index at local_idx while the stored
// representative reads its index from global memory.
TEST_F(LlvmGroupbyTest, PositionListStringKey)
{
  using namespace dbcompiler;
  constexpr SizeType num_rows = 2 * 128 + 19;
  std::vector<std::string> dictionary(num_rows);
  dictionary[0] = "";
  dictionary[1] = "cat";
  dictionary[2] = "seventh-long-key";
  dictionary[3] = "another-long-key-with-more-bytes";
  for (SizeType row_idx = 4; row_idx < num_rows; ++row_idx) {
    dictionary[row_idx] = "unused-physical-string-" + std::to_string(row_idx);
  }

  std::vector<SizeType> codes(num_rows);
  std::vector<int32_t> values(num_rows);
  std::map<std::string, int64_t> expected;
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    codes[row_idx]  = (row_idx * 3 + 1) % 4;
    values[row_idx] = 1000 + static_cast<int32_t>(row_idx);
    expected[dictionary[codes[row_idx]]] += values[row_idx];
  }

  for (bool const preload_position_list : {false, true}) {
    SCOPED_TRACE(preload_position_list);
    std::unique_ptr<Column> key_column = make_string_column(dictionary, stream(), mr());
    key_column->reindex(make_pos_list(codes, stream(), mr()));
    std::unique_ptr<Table> input = make_table(std::move(key_column),
                                              make_int32_column(values, stream()),
                                              static_cast<SizeType>(codes.size()));
    std::vector<SizeType> mapping_preload_columns;
    if (preload_position_list) { mapping_preload_columns.push_back(0u); }

    std::map<std::string, int64_t> const result =
      run_local_string_sum_groupby(std::move(input), mapping_preload_columns);
    EXPECT_EQ(result, expected);
  }
}

// Global extraction stores a compact source reference rather than the StringView itself. That
// reference must carry the position-list result, not the representative's logical input row.
TEST_F(LlvmGroupbyTest, GlobalOnlyPositionListStringKey)
{
  using namespace dbcompiler;
  constexpr SizeType num_rows = 128 + 19;

  for (bool const compress_position_list : {false, true}) {
    for (bool const preload_position_list : {false, true}) {
      SCOPED_TRACE(compress_position_list);
      SCOPED_TRACE(preload_position_list);
      std::vector<std::unique_ptr<Table>> chunks;
      std::map<std::vector<std::string>, int64_t> expected;
      for (int chunk_idx = 0; chunk_idx < 2; ++chunk_idx) {
        std::vector<std::string> dictionary(num_rows);
        dictionary[0] = chunk_idx == 0 ? "cat" : "another-long-key-with-more-bytes";
        dictionary[1] = chunk_idx == 0 ? "seventh-long-key" : "";
        dictionary[2] = chunk_idx == 0 ? "" : "cat";
        dictionary[3] = chunk_idx == 0 ? "another-long-key-with-more-bytes" : "seventh-long-key";
        for (SizeType physical_row_idx = 4; physical_row_idx < num_rows; ++physical_row_idx) {
          dictionary[physical_row_idx] =
            "unused-physical-string-" + std::to_string(physical_row_idx);
        }

        std::vector<SizeType> positions(num_rows);
        std::vector<int32_t> values(num_rows);
        for (SizeType logical_row_idx = 0; logical_row_idx < num_rows; ++logical_row_idx) {
          positions[logical_row_idx] = (logical_row_idx * 3 + chunk_idx + 1) % 4;
          values[logical_row_idx] = 1000 * (chunk_idx + 1) + static_cast<int32_t>(logical_row_idx);
          expected[{dictionary[positions[logical_row_idx]]}] += values[logical_row_idx];
        }

        std::unique_ptr<Column> key_column = make_string_column(dictionary, stream(), mr());
        if (compress_position_list) {
          std::vector<int32_t> const positions_i32(positions.begin(), positions.end());
          std::unique_ptr<rmm::device_buffer> device_positions =
            dbcompiler::test::copy_host_to_device(positions_i32, stream());
          EncodedSequence encoded_positions = encode_for_bitpack<int32_t>(
            static_cast<int32_t const*>(device_positions->data()), num_rows, stream(), mr());
          key_column->reindex(PositionList::from_encoded(std::move(encoded_positions), num_rows));
        } else {
          key_column->reindex(make_pos_list(positions, stream(), mr()));
        }
        chunks.push_back(make_table(std::move(key_column),
                                    make_int32_column(values, stream()),
                                    static_cast<SizeType>(positions.size())));
      }

      std::vector<SizeType> global_preload;
      if (preload_position_list) { global_preload.push_back(0u); }
      std::map<std::vector<std::string>, int64_t> const result =
        run_global_only_string_sum_groupby(std::move(chunks), 1u, global_preload);
      EXPECT_EQ(result, expected);
    }
  }
}

// Each STRING key owns its own position list. Extraction must resolve a physical row independently
// for each key rather than reusing one key's representative mapping for the whole input row.
TEST_F(LlvmGroupbyTest, GlobalOnlyPositionListStringKeysResolveIndependently)
{
  using namespace dbcompiler;
  std::vector<std::string> const first_dictionary{"unused-first", "A", "alpha-long-string", "B"};
  std::vector<std::string> const second_dictionary{"x", "second-long-key", "unused-second", "y"};
  std::vector<SizeType> const first_positions{2u, 1u, 2u, 3u, 1u, 3u, 2u, 1u};
  std::vector<SizeType> const second_positions{0u, 1u, 3u, 0u, 3u, 1u, 0u, 1u};
  std::vector<int32_t> const values{11, 12, 13, 14, 15, 16, 17, 18};

  std::map<std::vector<std::string>, int64_t> expected;
  for (SizeType logical_row_idx = 0; logical_row_idx < values.size(); ++logical_row_idx) {
    expected[{first_dictionary[first_positions[logical_row_idx]],
              second_dictionary[second_positions[logical_row_idx]]}] += values[logical_row_idx];
  }

  std::unique_ptr<Column> first_key = make_string_column(first_dictionary, stream(), mr());
  first_key->reindex(make_pos_list(first_positions, stream(), mr()));
  std::unique_ptr<Column> second_key = make_string_column(second_dictionary, stream(), mr());
  second_key->reindex(make_pos_list(second_positions, stream(), mr()));
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(first_key));
  columns.push_back(std::move(second_key));
  columns.push_back(make_int32_column(values, stream()));
  std::vector<std::unique_ptr<Table>> chunks;
  chunks.push_back(
    std::make_unique<Table>(static_cast<SizeType>(values.size()), std::move(columns)));

  std::map<std::vector<std::string>, int64_t> const result =
    run_global_only_string_sum_groupby(std::move(chunks), 2u, {});
  EXPECT_EQ(result, expected);
}

TEST_F(LlvmGroupbyTest, GlobalOnlyStringKeyRejectsCompressedData)
{
  using namespace dbcompiler;
  std::vector<ColumnDescriptor> const input_columns{
    ColumnDescriptor{.type = DataType{DataType::STRING}, .value_spec = for_bitpack_spec()},
    ColumnDescriptor{.type = DataType{DataType::INT32}}};
  std::vector<std::shared_ptr<Expression const>> const keys{
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING})};
  std::vector<AggregationNode::Aggregate> const aggregates{
    {std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT32}),
     AggregationNode::AggregateFunction::SUM}};

  EXPECT_THROW((void)emit_global_groupby(
                 keys, aggregates, input_columns, {}, GlobalGroupbyInputMode::fold_rows),
               NotImplementedError);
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

  auto const result =
    run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{}, /*use_preagg=*/true);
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

  auto const result =
    run_local_sum_groupby(std::move(input), /*mapping=*/{}, /*aggregate=*/{}, /*use_preagg=*/true);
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
    std::move(input), /*mapping=*/{0u}, /*aggregate=*/{1u}, /*use_preagg=*/true);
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
    std::move(input), /*mapping=*/{}, /*aggregate=*/{1u}, /*use_preagg=*/true);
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

// Global-only over 3 chunks that each contain every key. With no local phase the global accumulate
// folds raw measures and resolves a key's representative row from whichever chunk inserted it, so
// this covers the raw-input fragments end to end. Dense, no staging.
TEST_F(LlvmGroupbyTest, GlobalOnlyChainDense)
{
  auto [chunks, expected] =
    make_recurring_key_chunks(/*num_rows=*/2 * 128 + 19, /*num_groups=*/11, /*num_chunks=*/3);

  auto const result = run_global_only_sum(std::move(chunks), /*global_preload=*/{});
  EXPECT_EQ(result, expected);
}

// Same, but staging both raw columns into the shared tile. 200 groups over 3 128-row tiles per
// chunk keeps local_idx != global_idx, so the staged reads have to resolve against the tile rather
// than the chunk.
TEST_F(LlvmGroupbyTest, GlobalOnlyChainPreloaded)
{
  auto [chunks, expected] =
    make_recurring_key_chunks(/*num_rows=*/3 * 128, /*num_groups=*/200, /*num_chunks=*/3);

  auto const result = run_global_only_sum(std::move(chunks), /*global_preload=*/{0u, 1u});
  EXPECT_EQ(result, expected);
}

// With a cardinality bound the packed-key global groupby accumulates each chunk in execute() and
// drops it. Keys recur across chunks, so later chunks must find groups inserted by earlier ones.
TEST_F(LlvmGroupbyTest, GlobalOnlyEagerAccumulation)
{
  constexpr int32_t num_groups = 11;
  auto [chunks, expected] =
    make_recurring_key_chunks(/*num_rows=*/2 * 128 + 19, num_groups, /*num_chunks=*/3);

  auto const result = run_global_only_sum(
    std::move(chunks), /*global_preload=*/{}, /*cardinality_upper_bound=*/num_groups);
  EXPECT_EQ(result, expected);
}

// A loose bound, as with a foreign key bounded by the primary table's row count, and staged
// columns.
TEST_F(LlvmGroupbyTest, GlobalOnlyEagerAccumulationPreloadedLooseBound)
{
  auto [chunks, expected] =
    make_recurring_key_chunks(/*num_rows=*/3 * 128, /*num_groups=*/200, /*num_chunks=*/3);

  auto const result = run_global_only_sum(
    std::move(chunks), /*global_preload=*/{0u, 1u}, /*cardinality_upper_bound=*/1000);
  EXPECT_EQ(result, expected);
}

// Chunks on two streams share one table: the second stream must see the initialized slots, and
// finalize() must wait for both streams' accumulate kernels.
TEST_F(LlvmGroupbyTest, GlobalOnlyEagerAccumulationAcrossStreams)
{
  constexpr int32_t num_groups = 200;
  auto [chunks, expected] =
    make_recurring_key_chunks(/*num_rows=*/3 * 128, num_groups, /*num_chunks=*/4);

  auto const result = run_global_only_sum(std::move(chunks),
                                          /*global_preload=*/{0u},
                                          /*cardinality_upper_bound=*/num_groups,
                                          /*alternate_streams=*/true);
  EXPECT_EQ(result, expected);
}

// Global-only and local -> global are two physical plans for one logical aggregation, so over the
// same chunks they must produce the same groups.
TEST_F(LlvmGroupbyTest, GlobalOnlyMatchesLocalThenGlobal)
{
  constexpr dbcompiler::SizeType num_rows = 2 * 128 + 19;
  constexpr int32_t num_groups            = 11;
  auto [raw_chunks, expected] = make_recurring_key_chunks(num_rows, num_groups, /*num_chunks=*/3);
  auto [chained_chunks, ignored_expected] =
    make_recurring_key_chunks(num_rows, num_groups, /*num_chunks=*/3);

  auto const global_only = run_global_only_sum(std::move(raw_chunks), /*global_preload=*/{});
  auto const chained = run_local_then_global_sum(std::move(chained_chunks), /*global_preload=*/{});
  EXPECT_EQ(global_only, chained);
  EXPECT_EQ(global_only, expected);
}

}  // namespace
