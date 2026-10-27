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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

/// Wraps a comparator body in the `sort_less` signature that the sort kernel expects and
/// returns it as an NvrtcSource ready to hand to SortCodeContainer.
dbcompiler::NvrtcSource make_comparator(std::string const& body)
{
  std::string source =
    "using namespace dbcompiler;\n"
    "extern \"C\" __device__ bool sort_less(\n"
    "    ColumnLayout const* cols, unsigned int lhs_row_idx, unsigned int rhs_row_idx) {\n"
    "  " +
    body + "\n}\n";
  return dbcompiler::NvrtcSource{std::move(source), "comparator.cu"};
}

std::vector<dbcompiler::SizeType> get_pos_list(dbcompiler::Column const* column,
                                               cuda::stream_ref stream)
{
  auto const& pos_list = column->pos_list();
  if (!pos_list || pos_list->size() == 0) { return {}; }
  std::vector<dbcompiler::SizeType> host_pos_list(pos_list->size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_pos_list.data(),
                                      pos_list->indices(),
                                      pos_list->size() * sizeof(dbcompiler::SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();
  return host_pos_list;
}

using dbcompiler::AccessClass;
using dbcompiler::test::make_bool_column;
using dbcompiler::test::make_dict_int32_column;
using dbcompiler::test::make_float64_column;
using dbcompiler::test::make_for_bitpack_int32_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int32_column_with_validity;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::make_pos_list;
using dbcompiler::test::make_string_column;
using dbcompiler::test::make_table;
using dbcompiler::test::read_strings;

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
    make_comparator("auto const* col0 = static_cast<int const*>(slot_ptr(cols, 0u));\n"
                    "  return col0[lhs_row_idx] < col0[rhs_row_idx];"));
  dbcompiler::test::compile(code);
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

/// Runs a PrecompiledSortOperator over `columns` and returns the output position list.
std::vector<dbcompiler::SizeType> run_precompiled_sort(
  std::vector<std::unique_ptr<dbcompiler::Column>> columns,
  std::vector<dbcompiler::SortKey> keys,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  dbcompiler::PrecompiledSortOperator sort(std::move(keys));
  std::unique_ptr<dbcompiler::Table> result;
  auto const state = sort.execute(make_table(std::move(columns)), result, stream, mr);
  EXPECT_EQ(state, dbcompiler::OperatorState::finished);
  EXPECT_NE(result, nullptr);
  return get_pos_list(result->column(0), stream);
}

/// Single ascending INT32 key over reversed data: the output is the reverse permutation.
TEST_F(SortTest, PrecompiledAscendingInt32)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column({9, 8, 7, 6, 5, 4, 3, 2, 1, 0}, stream()));

  auto const pos_list = run_precompiled_sort(
    std::move(columns), {{0, /*ascending=*/true, /*nulls_first=*/false}}, stream(), mr());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{9, 8, 7, 6, 5, 4, 3, 2, 1, 0}));
}

/// Single descending INT32 key over already-ascending data: also the reverse permutation.
TEST_F(SortTest, PrecompiledDescendingInt32)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column({10, 20, 30, 40}, stream()));

  auto const pos_list = run_precompiled_sort(
    std::move(columns), {{0, /*ascending=*/false, /*nulls_first=*/false}}, stream(), mr());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{3, 2, 1, 0}));
}

/// Nulls-last ascending primary key with a descending secondary key. The null rows hold
/// non-sentinel data values (999, 777) that would order first if the comparator looked at values
/// instead of the validity mask; the two null rows tie on key 0 and are ordered by key 1.
TEST_F(SortTest, PrecompiledNullsLastWithSecondaryKey)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    make_int32_column_with_validity({3, 999, 1, 777, 2}, {1, 0, 1, 0, 1}, stream()));
  columns.push_back(make_int32_column({0, 10, 0, 20, 0}, stream()));

  auto const pos_list = run_precompiled_sort(std::move(columns),
                                             {{0, /*ascending=*/true, /*nulls_first=*/false},
                                              {1, /*ascending=*/false, /*nulls_first=*/false}},
                                             stream(),
                                             mr());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{2, 4, 0, 3, 1}));
}

/// Same data with nulls_first: the null rows lead, still ordered by the secondary key.
TEST_F(SortTest, PrecompiledNullsFirstWithSecondaryKey)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    make_int32_column_with_validity({3, 999, 1, 777, 2}, {1, 0, 1, 0, 1}, stream()));
  columns.push_back(make_int32_column({0, 10, 0, 20, 0}, stream()));

  auto const pos_list = run_precompiled_sort(std::move(columns),
                                             {{0, /*ascending=*/true, /*nulls_first=*/true},
                                              {1, /*ascending=*/false, /*nulls_first=*/false}},
                                             stream(),
                                             mr());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{3, 1, 2, 4, 0}));
}

/// NaN in a maskless FLOAT64 key is totally ordered after all non-NaN values, so it lands last
/// ascending and first descending.
TEST_F(SortTest, PrecompiledFloat64NanOrdersHighest)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_float64_column({2.5, std::nan(""), 1.0}, stream()));
  auto const ascending = run_precompiled_sort(
    std::move(columns), {{0, /*ascending=*/true, /*nulls_first=*/false}}, stream(), mr());
  EXPECT_EQ(ascending, (std::vector<dbcompiler::SizeType>{2, 0, 1}));

  std::vector<std::unique_ptr<dbcompiler::Column>> columns_desc;
  columns_desc.push_back(make_float64_column({2.5, std::nan(""), 1.0}, stream()));
  auto const descending = run_precompiled_sort(
    std::move(columns_desc), {{0, /*ascending=*/false, /*nulls_first=*/false}}, stream(), mr());
  EXPECT_EQ(descending, (std::vector<dbcompiler::SizeType>{1, 0, 2}));
}

/// BOOL primary key ascending with an INT64 secondary key descending, covering both dispatch
/// paths in one sort.
TEST_F(SortTest, PrecompiledBoolAndInt64Keys)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_bool_column({1, 0, 1, 0}, stream()));
  columns.push_back(make_int64_column({10, 20, 30, 40}, stream()));

  auto const pos_list = run_precompiled_sort(std::move(columns),
                                             {{0, /*ascending=*/true, /*nulls_first=*/false},
                                              {1, /*ascending=*/false, /*nulls_first=*/false}},
                                             stream(),
                                             mr());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{3, 1, 2, 0}));
}

/// STRING keys mixing inline (<= 6 bytes) and varlen-resident (> 6 bytes) strings, including an
/// empty string and a shared prefix crossing the inline boundary.
TEST_F(SortTest, PrecompiledStringKey)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    make_string_column({"banana", "apple", "watermelon-long", "apricot", ""}, stream(), mr()));

  auto const pos_list = run_precompiled_sort(
    std::move(columns), {{0, /*ascending=*/true, /*nulls_first=*/false}}, stream(), mr());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{4, 1, 3, 0, 2}));
}

/// A key column carrying an (uncompressed) position list: the comparator resolves the logical
/// values dictionary[codes[row]] = {75, 100, 50}, and the output composes the sorted order with
/// the existing position list, yielding physical indices codes[{2, 0, 1}] = {1, 2, 0}.
TEST_F(SortTest, PrecompiledPosListKey)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(
    make_dict_int32_column({100, 50, 75}, {2, 0, 1}, /*bitpack_codes=*/false, stream(), mr()));

  auto const pos_list = run_precompiled_sort(
    std::move(columns), {{0, /*ascending=*/true, /*nulls_first=*/false}}, stream(), mr());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{1, 2, 0}));
}

/// Randomized data large enough to exercise CUB's multi-tile merge path. Duplicates make ties
/// common, so the check validates the value order and the permutation property rather than a
/// fixed index sequence.
TEST_F(SortTest, PrecompiledLargeRandomInt32)
{
  constexpr dbcompiler::SizeType num_rows = 100'000;
  std::mt19937 generator(42);
  std::uniform_int_distribution<int32_t> distribution(0, 999);
  std::vector<int32_t> values(num_rows);
  for (int32_t& value : values) {
    value = distribution(generator);
  }

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(values, stream()));
  auto const pos_list = run_precompiled_sort(
    std::move(columns), {{0, /*ascending=*/true, /*nulls_first=*/false}}, stream(), mr());
  ASSERT_EQ(pos_list.size(), num_rows);

  std::vector<bool> seen(num_rows, false);
  for (dbcompiler::SizeType output_idx = 0; output_idx < num_rows; ++output_idx) {
    dbcompiler::SizeType const row_idx = pos_list[output_idx];
    ASSERT_LT(row_idx, num_rows);
    ASSERT_FALSE(seen[row_idx]) << "row " << row_idx << " appears twice";
    seen[row_idx] = true;
    if (output_idx > 0) { ASSERT_LE(values[pos_list[output_idx - 1]], values[row_idx]); }
  }
}

/// A 0-row input produces a 0-row output without launching any kernel.
TEST_F(SortTest, PrecompiledEmptyTable)
{
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column({}, stream()));

  dbcompiler::PrecompiledSortOperator sort({{0, /*ascending=*/true, /*nulls_first=*/false}});
  std::unique_ptr<dbcompiler::Table> result;
  auto const state = sort.execute(make_table(std::move(columns)), result, stream(), mr());
  EXPECT_EQ(state, dbcompiler::OperatorState::finished);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 0u);
}

/// Key validation: empty key lists are rejected.
TEST_F(SortTest, PrecompiledKeyValidation)
{ EXPECT_THROW(dbcompiler::PrecompiledSortOperator({}), dbcompiler::LogicError); }

/// More than 32 keys are supported because the precompiled comparator stores descriptors in a
/// dynamically allocated device buffer rather than ColumnLayout.
TEST_F(SortTest, PrecompiledMoreThanThirtyTwoKeys)
{
  constexpr int num_keys = 33;
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  std::vector<dbcompiler::SortKey> keys;
  columns.reserve(num_keys);
  keys.reserve(num_keys);

  for (int key_idx = 0; key_idx < num_keys - 1; ++key_idx) {
    columns.push_back(make_int32_column({0, 0, 0}, stream()));
    keys.push_back(
      {static_cast<dbcompiler::SizeType>(key_idx), /*ascending=*/true, /*nulls_first=*/false});
  }
  columns.push_back(make_int32_column({3, 1, 2}, stream()));
  keys.push_back(
    {static_cast<dbcompiler::SizeType>(num_keys - 1), /*ascending=*/true, /*nulls_first=*/false});

  auto const pos_list = run_precompiled_sort(std::move(columns), std::move(keys), stream(), mr());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{1, 2, 0}));
}

/// Compressed key columns are rejected: both a FOR-bitpack data buffer and a compressed
/// (DICT_FOR_BITPACK) position list.
TEST_F(SortTest, PrecompiledCompressedKeyRejected)
{
  {
    std::vector<std::unique_ptr<dbcompiler::Column>> columns;
    columns.push_back(make_for_bitpack_int32_column({4, 2, 3}, stream(), mr()));
    dbcompiler::PrecompiledSortOperator sort({{0, /*ascending=*/true, /*nulls_first=*/false}});
    std::unique_ptr<dbcompiler::Table> result;
    EXPECT_THROW(sort.execute(make_table(std::move(columns)), result, stream(), mr()),
                 dbcompiler::NotImplementedError);
  }
  {
    std::vector<std::unique_ptr<dbcompiler::Column>> columns;
    columns.push_back(
      make_dict_int32_column({100, 50, 75}, {2, 0, 1}, /*bitpack_codes=*/true, stream(), mr()));
    dbcompiler::PrecompiledSortOperator sort({{0, /*ascending=*/true, /*nulls_first=*/false}});
    std::unique_ptr<dbcompiler::Table> result;
    EXPECT_THROW(sort.execute(make_table(std::move(columns)), result, stream(), mr()),
                 dbcompiler::NotImplementedError);
  }
}

/// The precompiled global sort buffers chunks in execute(), then concatenates and sorts them in
/// finalize(). Position list indices refer to rows of the concatenated table.
TEST_F(SortTest, PrecompiledGlobalSort)
{
  dbcompiler::PrecompiledGlobalSortOperator global_sort(
    {{0, /*ascending=*/true, /*nulls_first=*/false}});

  std::vector<std::unique_ptr<dbcompiler::Column>> chunk1_columns;
  chunk1_columns.push_back(make_int32_column({5, 1}, stream()));
  std::vector<std::unique_ptr<dbcompiler::Column>> chunk2_columns;
  chunk2_columns.push_back(make_int32_column({3}, stream()));

  std::unique_ptr<dbcompiler::Table> output;
  global_sort.execute(make_table(std::move(chunk1_columns)), output, stream(), mr());
  EXPECT_EQ(output, nullptr);
  global_sort.execute(make_table(std::move(chunk2_columns)), output, stream(), mr());
  EXPECT_EQ(output, nullptr);

  global_sort.finalize(stream(), mr());
  std::unique_ptr<dbcompiler::Table> result = global_sort.release_result();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 3u);
  auto const pos_list = get_pos_list(result->column(0), stream());
  EXPECT_EQ(pos_list, (std::vector<dbcompiler::SizeType>{1, 2, 0}));
}

TEST_F(SortTest, PrecompiledGlobalSortSingleChunkResultIsSelfContained)
{
  // Concatenate normalizes a lone borrowed, position-list-encoded chunk into an owning table, so
  // the sorted result stays readable after the source column is destroyed.
  std::unique_ptr<dbcompiler::Column> source = make_string_column(
    {"zebra-long-value", "apple-long-value", "unselected-long-value"}, stream(), mr());
  std::unique_ptr<dbcompiler::Column> selected = source->view();
  selected->reindex(make_pos_list({0u, 1u}, stream(), mr()));
  std::size_t const source_varlen_size = selected->varlen_size();

  dbcompiler::PrecompiledGlobalSortOperator global_sort(
    {{0, /*ascending=*/true, /*nulls_first=*/false}});
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(std::move(selected));
  std::unique_ptr<dbcompiler::Table> output;
  global_sort.execute(make_table(std::move(columns)), output, stream(), mr());
  global_sort.finalize(stream(), mr());
  std::unique_ptr<dbcompiler::Table> result = global_sort.release_result();

  ASSERT_NE(result, nullptr);
  EXPECT_TRUE(result->column(0)->owns_varlen());
  // Concatenate compacts a position-list-backed chunk to the long-string bytes its rows
  // reference, so the unselected string's bytes are left behind.
  EXPECT_LT(result->column(0)->varlen_size(), source_varlen_size);
  source.reset();
  result->column(0)->materialize(stream(),
                                 mr(),
                                 dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                   dbcompiler::RowLayout::dense});
  EXPECT_EQ(read_strings(result->column(0), 2u, stream(), mr()),
            (std::vector<std::string>{"apple-long-value", "zebra-long-value"}));
}

TEST_F(SortTest, PrecompiledGlobalSortCompactsMultiChunkVarlen)
{
  std::unique_ptr<dbcompiler::Column> first_source =
    make_string_column({"zebra-long-value", "first-unselected-long-value"}, stream(), mr());
  std::unique_ptr<dbcompiler::Column> second_source =
    make_string_column({"apple-long-value", "second-unselected-long-value"}, stream(), mr());
  std::unique_ptr<dbcompiler::Column> first_selected  = first_source->view();
  std::unique_ptr<dbcompiler::Column> second_selected = second_source->view();
  first_selected->reindex(make_pos_list({0u}, stream(), mr()));
  second_selected->reindex(make_pos_list({0u}, stream(), mr()));
  std::size_t const concatenated_varlen_size =
    first_selected->varlen_size() + second_selected->varlen_size();

  dbcompiler::PrecompiledGlobalSortOperator global_sort(
    {{0, /*ascending=*/true, /*nulls_first=*/false}});
  std::vector<std::unique_ptr<dbcompiler::Column>> first_columns;
  first_columns.push_back(std::move(first_selected));
  std::vector<std::unique_ptr<dbcompiler::Column>> second_columns;
  second_columns.push_back(std::move(second_selected));
  std::unique_ptr<dbcompiler::Table> output;
  global_sort.execute(make_table(std::move(first_columns)), output, stream(), mr());
  global_sort.execute(make_table(std::move(second_columns)), output, stream(), mr());
  global_sort.finalize(stream(), mr());
  std::unique_ptr<dbcompiler::Table> result = global_sort.release_result();

  ASSERT_NE(result, nullptr);
  EXPECT_TRUE(result->column(0)->owns_varlen());
  // Each position-list-backed chunk contributes only its selected long strings, not the whole
  // borrowed source varlen it views.
  EXPECT_LT(result->column(0)->varlen_size(), concatenated_varlen_size);
  first_source.reset();
  second_source.reset();
  result->column(0)->materialize(stream(),
                                 mr(),
                                 dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                   dbcompiler::RowLayout::dense});
  EXPECT_EQ(read_strings(result->column(0), 2u, stream(), mr()),
            (std::vector<std::string>{"apple-long-value", "zebra-long-value"}));
}

TEST_F(SortTest, PrecompiledTopKOwnsCandidatesAfterExecute)
{
  dbcompiler::PrecompiledGlobalSortOperator top_k({{0, /*ascending=*/true, /*nulls_first=*/false}},
                                                  1);
  std::unique_ptr<dbcompiler::Column> source =
    make_string_column({"zebra-long-value", "apple-long-value"}, stream(), mr());
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(source->view());
  std::unique_ptr<dbcompiler::Table> output;
  top_k.execute(make_table(std::move(columns)), output, stream(), mr());
  EXPECT_EQ(output, nullptr);
  source.reset();

  top_k.finalize(stream(), mr());
  std::unique_ptr<dbcompiler::Table> result = top_k.release_result();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 1u);
  EXPECT_TRUE(result->column(0)->owns_varlen());
  result->column(0)->materialize(stream(),
                                 mr(),
                                 dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                   dbcompiler::RowLayout::dense});
  EXPECT_EQ(read_strings(result->column(0), 1u, stream(), mr()),
            (std::vector<std::string>{"apple-long-value"}));
}

TEST_F(SortTest, PrecompiledTopKRejectsExecuteAfterFinalizeBeforeReadingInput)
{
  // The key is out of range for the input below. The lifecycle error must take precedence
  // over descriptor validation, proving execute() rejects the call before processing its input.
  dbcompiler::PrecompiledGlobalSortOperator top_k({{1, /*ascending=*/true, /*nulls_first=*/false}},
                                                  1);
  top_k.finalize(stream(), mr());
  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column({1}, stream()));
  std::unique_ptr<dbcompiler::Table> output;
  try {
    top_k.execute(make_table(std::move(columns)), output, stream(), mr());
    FAIL() << "execute() must reject calls after finalize()";
  } catch (dbcompiler::LogicError const& error) {
    EXPECT_NE(std::string(error.what()).find("execute called after finalize()"), std::string::npos);
  }
}

/// A global sort that never received a chunk finalizes to a null result.
TEST_F(SortTest, PrecompiledGlobalSortNoInput)
{
  dbcompiler::PrecompiledGlobalSortOperator global_sort(
    {{0, /*ascending=*/true, /*nulls_first=*/false}});
  global_sort.finalize(stream(), mr());
  EXPECT_EQ(global_sort.release_result(), nullptr);
}

}  // namespace
