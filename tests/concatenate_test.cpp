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
#include <dbcompiler/primitive/concatenate.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Buffer;
using dbcompiler::Column;
using dbcompiler::concatenate;
using dbcompiler::DataType;
using dbcompiler::LogicError;
using dbcompiler::NotImplementedError;
using dbcompiler::SizeType;
using dbcompiler::Table;
using dbcompiler::test::make_bool_column;
using dbcompiler::test::make_decimal64_column;
using dbcompiler::test::make_dict_int32_column;
using dbcompiler::test::make_for_bitpack_int32_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int32_column_nullable_no_mask;
using dbcompiler::test::make_int32_column_with_validity;
using dbcompiler::test::make_int64_column;
using dbcompiler::test::make_pos_list;
using dbcompiler::test::make_string_column;
using dbcompiler::test::read_column;
using dbcompiler::test::read_int32_column;
using dbcompiler::test::read_strings;
using dbcompiler::test::read_validity;
using dbcompiler::test::single_col_table;

class ConcatenateTest : public dbcompiler::test::TestWithRmm {};

TEST_F(ConcatenateTest, EmptyVector)
{
  std::vector<std::unique_ptr<Table>> tables;
  auto result = concatenate(std::move(tables), stream(), mr());
  EXPECT_EQ(result->num_columns(), 0u);
  EXPECT_EQ(result->num_rows(), 0u);
}

TEST_F(ConcatenateTest, SingleTable)
{
  auto column                = make_int32_column({1, 2, 3}, stream());
  void const* const data_ptr = column->data();

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(column)));
  auto result = concatenate(std::move(tables), stream(), mr());

  // A lone table already in canonical form (dense, plain, owning) is moved through unchanged:
  // same buffer pointer, no position list added.
  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(result->column(0)->data(), data_ptr);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_int32_column(result->column(0), 3, stream()), (std::vector<int32_t>{1, 2, 3}));
}

TEST_F(ConcatenateTest, TwoTablesInt32)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_int32_column({1, 2, 3}, stream())));
  tables.push_back(single_col_table(make_int32_column({4, 5}, stream())));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 5u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_int32_column(result->column(0), 5, stream()),
            (std::vector<int32_t>{1, 2, 3, 4, 5}));
}

TEST_F(ConcatenateTest, ThreeTablesInt64)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_int64_column({10, 20}, stream())));
  tables.push_back(single_col_table(make_int64_column({30}, stream())));
  tables.push_back(single_col_table(make_int64_column({40, 50, 60}, stream())));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 6u);
  EXPECT_EQ(read_column<int64_t>(result->column(0), 6, stream()),
            (std::vector<int64_t>{10, 20, 30, 40, 50, 60}));
}

TEST_F(ConcatenateTest, MultipleColumns)
{
  std::vector<std::unique_ptr<Column>> cols0;
  cols0.push_back(make_int32_column({1, 2}, stream()));
  cols0.push_back(make_int64_column({10, 20}, stream()));
  std::vector<std::unique_ptr<Column>> cols1;
  cols1.push_back(make_int32_column({3}, stream()));
  cols1.push_back(make_int64_column({30}, stream()));

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(std::make_unique<Table>(2u, std::move(cols0)));
  tables.push_back(std::make_unique<Table>(1u, std::move(cols1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_columns(), 2u);
  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(read_int32_column(result->column(0), 3, stream()), (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(read_column<int64_t>(result->column(1), 3, stream()),
            (std::vector<int64_t>{10, 20, 30}));
}

TEST_F(ConcatenateTest, EmptyTablesMixed)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_int32_column({1, 2}, stream())));
  tables.push_back(single_col_table(make_int32_column({}, stream())));
  tables.push_back(single_col_table(make_int32_column({3}, stream())));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(read_int32_column(result->column(0), 3, stream()), (std::vector<int32_t>{1, 2, 3}));
}

TEST_F(ConcatenateTest, AllEmpty)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_int32_column({}, stream())));
  tables.push_back(single_col_table(make_int32_column({}, stream())));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_columns(), 1u);
  EXPECT_EQ(result->num_rows(), 0u);
  EXPECT_FALSE(result->column(0)->has_validity_mask());
}

TEST_F(ConcatenateTest, PosListEncodedInt32)
{
  // Two position-list-encoded chunks. Logical order resolves the indirection on materialize.
  auto col0 = make_int32_column({30, 10, 20}, stream());
  col0->reindex(make_pos_list({1, 2, 0}, stream(), mr()));  // -> 10, 20, 30
  auto col1 = make_int32_column({100, 200}, stream());
  col1->reindex(make_pos_list({1, 0}, stream(), mr()));  // -> 200, 100

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(col0)));
  tables.push_back(single_col_table(std::move(col1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 5u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);  // materialized, position-list-free
  EXPECT_EQ(read_int32_column(result->column(0), 5, stream()),
            (std::vector<int32_t>{10, 20, 30, 200, 100}));
}

TEST_F(ConcatenateTest, PosListEncodedInt64)
{
  auto col0 = make_int64_column({3, 1, 2}, stream());
  col0->reindex(make_pos_list({2, 0}, stream(), mr()));  // -> 2, 3
  auto col1 = make_int64_column({9, 8}, stream());
  col1->reindex(make_pos_list({0, 1}, stream(), mr()));  // -> 9, 8

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(col0)));
  tables.push_back(single_col_table(std::move(col1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 4u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_column<int64_t>(result->column(0), 4, stream()),
            (std::vector<int64_t>{2, 3, 9, 8}));
}

TEST_F(ConcatenateTest, MixedPosListAndPlain)
{
  auto col0 = make_int32_column({30, 10, 20}, stream());
  col0->reindex(make_pos_list({1, 2, 0}, stream(), mr()));  // -> 10, 20, 30
  auto col1 = make_int32_column({40, 50}, stream());        // plain, no position list

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(col0)));
  tables.push_back(single_col_table(std::move(col1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 5u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_int32_column(result->column(0), 5, stream()),
            (std::vector<int32_t>{10, 20, 30, 40, 50}));
}

TEST_F(ConcatenateTest, NullableMixedPosListAndPlainPreservesValidity)
{
  // Chunk 0 gathers both data and validity through its position list; chunk 1 is plain.
  auto col0 = make_int32_column_with_validity({100, 200}, {0, 1}, stream());
  col0->reindex(make_pos_list({1, 0}, stream(), mr()));  // -> (200, valid), (100, null)
  auto col1 = make_int32_column_with_validity({300, 400}, {1, 0}, stream());

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(col0)));
  tables.push_back(single_col_table(std::move(col1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 4u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(result->column(0)->has_validity_mask());
  EXPECT_EQ(read_int32_column(result->column(0), 4, stream()),
            (std::vector<int32_t>{200, 100, 300, 400}));
  EXPECT_EQ(read_validity(result->column(0), 4, stream()), (std::vector<uint8_t>{1, 0, 1, 0}));
}

TEST_F(ConcatenateTest, ShortStrings)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_string_column({"hi", "abc"}, stream(), mr())));
  tables.push_back(single_col_table(make_string_column({"xy", "z"}, stream(), mr())));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 4u);
  EXPECT_EQ(read_strings(result->column(0), 4, stream(), mr()),
            (std::vector<std::string>{"hi", "abc", "xy", "z"}));
}

TEST_F(ConcatenateTest, LongStrings)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(
    single_col_table(make_string_column({"alpha_long_one", "beta_long_two"}, stream(), mr())));
  tables.push_back(single_col_table(make_string_column({"gamma_long_three"}, stream(), mr())));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(read_strings(result->column(0), 3, stream(), mr()),
            (std::vector<std::string>{"alpha_long_one", "beta_long_two", "gamma_long_three"}));
}

TEST_F(ConcatenateTest, MixedShortAndLongStrings)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(
    single_col_table(make_string_column({"hi", "this is a long string"}, stream(), mr())));
  tables.push_back(
    single_col_table(make_string_column({"another long one here", "yo"}, stream(), mr())));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 4u);
  EXPECT_EQ(
    read_strings(result->column(0), 4, stream(), mr()),
    (std::vector<std::string>{"hi", "this is a long string", "another long one here", "yo"}));
}

TEST_F(ConcatenateTest, LongStringsWithPosList)
{
  // A position-list-encoded long-string chunk exercises the width-8 gather of StringView words
  // together with varlen compaction and offset rebasing across chunks.
  auto col0 =
    make_string_column({"alpha_long_one", "beta_long_two", "gamma_long_three"}, stream(), mr());
  col0->reindex(make_pos_list({2, 0}, stream(), mr()));  // -> "gamma_long_three", "alpha_long_one"
  auto col1 = make_string_column({"delta_long_four"}, stream(), mr());

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(col0)));
  tables.push_back(single_col_table(std::move(col1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_strings(result->column(0), 3, stream(), mr()),
            (std::vector<std::string>{"gamma_long_three", "alpha_long_one", "delta_long_four"}));
}

TEST_F(ConcatenateTest, TypeMismatchThrows)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_int32_column({1, 2}, stream())));
  tables.push_back(single_col_table(make_int64_column({3, 4}, stream())));
  EXPECT_THROW(concatenate(std::move(tables), stream(), mr()), LogicError);
}

TEST_F(ConcatenateTest, TotalRowCountOverflowThrows)
{
  // Two tables whose row counts each fit SizeType but together overflow it. Non-owning columns
  // fabricate the huge counts without real allocations; the guard must throw before any output
  // allocation or read, so the deliberately oversized buffer descriptors are never dereferenced.
  rmm::device_buffer dummy(sizeof(int32_t), stream(), mr());
  SizeType const huge_rows    = 3'000'000'000u;  // > 2^31 and < 2^32; two of these overflow.
  std::size_t const fake_size = static_cast<std::size_t>(huge_rows) * sizeof(int32_t);

  auto make_fake_table = [&]() {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(std::make_unique<Column>(
      DataType{DataType::INT32}, huge_rows, Buffer{dummy.data(), fake_size, mr()}));
    return std::make_unique<Table>(huge_rows, std::move(columns));
  };

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(make_fake_table());
  tables.push_back(make_fake_table());
  EXPECT_THROW(concatenate(std::move(tables), stream(), mr()), LogicError);
}

TEST_F(ConcatenateTest, BoolColumn)
{
  // The 1-byte gather path resolves a BOOL chunk's position list.
  auto col0 = make_bool_column({0, 1}, stream());
  col0->reindex(make_pos_list({1, 0}, stream(), mr()));  // -> 1, 0
  auto col1 = make_bool_column({1, 0, 1}, stream());

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(col0)));
  tables.push_back(single_col_table(std::move(col1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 5u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_column<uint8_t>(result->column(0), 5, stream()),
            (std::vector<uint8_t>{1, 0, 1, 0, 1}));
}

TEST_F(ConcatenateTest, Decimal64ScaleMismatchThrows)
{
  // Full DataType equality includes decimal scale, so differing scales must be rejected.
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_decimal64_column({1, 2}, /*scale=*/2, stream())));
  tables.push_back(single_col_table(make_decimal64_column({3, 4}, /*scale=*/3, stream())));
  EXPECT_THROW(concatenate(std::move(tables), stream(), mr()), LogicError);
}

TEST_F(ConcatenateTest, Decimal64SameScaleConcatenates)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_decimal64_column({1, 2}, /*scale=*/2, stream())));
  tables.push_back(single_col_table(make_decimal64_column({3}, /*scale=*/2, stream())));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(result->column(0)->type(), DataType(DataType::DECIMAL64, 2));
  EXPECT_EQ(read_column<int64_t>(result->column(0), 3, stream()), (std::vector<int64_t>{1, 2, 3}));
}

TEST_F(ConcatenateTest, MixedMaskAndNoMask)
{
  // One chunk carries a mask, the other does not. The output mask is materialized and the
  // mask-less chunk is filled all-valid.
  auto col0 = make_int32_column_with_validity({1, 2}, {1, 0}, stream());
  // Same type (INT32 nullable) but no materialized mask, so types still match.
  auto col1 = make_int32_column_nullable_no_mask({3, 4}, stream());

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(col0)));
  tables.push_back(single_col_table(std::move(col1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 4u);
  EXPECT_TRUE(result->column(0)->has_validity_mask());
  EXPECT_EQ(read_int32_column(result->column(0), 4, stream()), (std::vector<int32_t>{1, 2, 3, 4}));
  EXPECT_EQ(read_validity(result->column(0), 4, stream()), (std::vector<uint8_t>{1, 0, 1, 1}));
}

TEST_F(ConcatenateTest, NoInputHasMask_NoOutputMask)
{
  // Nullable-typed inputs with no materialized mask produce a mask-less output.
  auto col0 = make_int32_column_nullable_no_mask({1, 2}, stream());
  auto col1 = make_int32_column_nullable_no_mask({3, 4}, stream());

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(col0)));
  tables.push_back(single_col_table(std::move(col1)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 4u);
  EXPECT_FALSE(result->column(0)->has_validity_mask());
  EXPECT_EQ(read_int32_column(result->column(0), 4, stream()), (std::vector<int32_t>{1, 2, 3, 4}));
}

TEST_F(ConcatenateTest, CompressedDataColumnThrows)
{
  // Appending would read the packed payload as dense elements and drop the codec header, so
  // multi-chunk concatenation of a compressed data buffer must fail loudly instead.
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_for_bitpack_int32_column({1, 2, 3}, stream(), mr())));
  tables.push_back(single_col_table(make_for_bitpack_int32_column({4, 5}, stream(), mr())));
  EXPECT_THROW(concatenate(std::move(tables), stream(), mr()), NotImplementedError);
}

TEST_F(ConcatenateTest, CompressedPosListThrows)
{
  // DICT_FOR_BITPACK layout: dense dictionary data buffer, FOR-bitpacked position list of codes.
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(
    make_dict_int32_column({10, 20}, {0, 1, 0}, /*bitpack_codes=*/true, stream(), mr())));
  tables.push_back(single_col_table(
    make_dict_int32_column({10, 20}, {1, 1}, /*bitpack_codes=*/true, stream(), mr())));
  EXPECT_THROW(concatenate(std::move(tables), stream(), mr()), NotImplementedError);
}

TEST_F(ConcatenateTest, SingleTableWithPosListIsResolved)
{
  // The output shape is chunk-count-independent: a lone position-list-encoded input is gathered
  // into a dense owning column exactly as a multi-chunk merge would produce.
  auto column = make_int32_column({30, 10, 20}, stream());
  column->reindex(make_pos_list({1, 2, 0}, stream(), mr()));  // -> 10, 20, 30

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(column)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(result->column(0)->owns_data());
  EXPECT_EQ(read_int32_column(result->column(0), 3, stream()), (std::vector<int32_t>{10, 20, 30}));
}

TEST_F(ConcatenateTest, SingleNonOwningTableIsCopied)
{
  // The output owns its buffers on every path, so a lone dense view is copied into fresh owning
  // storage rather than moved through.
  auto owner                 = make_int32_column({7, 8, 9}, stream());
  void const* const data_ptr = owner->data();

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(owner->view()));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_NE(result->column(0)->data(), data_ptr);
  EXPECT_TRUE(result->column(0)->owns_data());
  owner.reset();
  EXPECT_EQ(read_int32_column(result->column(0), 3, stream()), (std::vector<int32_t>{7, 8, 9}));
}

TEST_F(ConcatenateTest, DenseBorrowedStringSliceCopiesWholeVarlen)
{
  // A dense row slice shares its source's complete varlen heap. Concatenation deliberately copies
  // the heap wholesale instead of compacting the two referenced strings.
  auto owner = single_col_table(
    make_string_column({"alpha_long_one", "beta_long_two", "gamma_long_three"}, stream(), mr()));
  std::size_t const source_varlen_size = owner->column(0)->varlen_size();
  auto selected                        = owner->view(1u, 3u, {0u});

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(std::move(selected));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 2u);
  EXPECT_TRUE(result->column(0)->owns_data());
  EXPECT_TRUE(result->column(0)->owns_varlen());
  EXPECT_EQ(result->column(0)->varlen_size(), source_varlen_size);
  owner.reset();
  EXPECT_EQ(read_strings(result->column(0), 2, stream(), mr()),
            (std::vector<std::string>{"beta_long_two", "gamma_long_three"}));
}

TEST_F(ConcatenateTest, DenseBorrowedStringChunksRebaseWholeVarlen)
{
  auto first_owner = single_col_table(
    make_string_column({"first_unused_long", "first_selected_long"}, stream(), mr()));
  auto second_owner = single_col_table(
    make_string_column({"second_unused_long", "second_selected_long"}, stream(), mr()));
  std::size_t const first_varlen_size  = first_owner->column(0)->varlen_size();
  std::size_t const second_varlen_size = second_owner->column(0)->varlen_size();
  std::size_t const expected_varlen_size =
    ((first_varlen_size + 3) & ~std::size_t{3}) + second_varlen_size;

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(first_owner->view(1u, 2u, {0u}));
  tables.push_back(second_owner->view(1u, 2u, {0u}));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 2u);
  EXPECT_TRUE(result->column(0)->owns_varlen());
  EXPECT_EQ(result->column(0)->varlen_size(), expected_varlen_size);
  first_owner.reset();
  second_owner.reset();
  EXPECT_EQ(read_strings(result->column(0), 2, stream(), mr()),
            (std::vector<std::string>{"first_selected_long", "second_selected_long"}));
}

TEST_F(ConcatenateTest, SingleTableWithPosListGathersValidity)
{
  // The lone-input normalization gathers the physical validity mask through the position list
  // just like the multi-chunk path.
  auto column = make_int32_column_with_validity({100, 200}, {0, 1}, stream());
  column->reindex(make_pos_list({1, 0}, stream(), mr()));  // -> (200, valid), (100, null)

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(column)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 2u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(result->column(0)->has_validity_mask());
  EXPECT_TRUE(result->column(0)->owns_validity());
  EXPECT_EQ(read_int32_column(result->column(0), 2, stream()), (std::vector<int32_t>{200, 100}));
  EXPECT_EQ(read_validity(result->column(0), 2, stream()), (std::vector<uint8_t>{1, 0}));
}

TEST_F(ConcatenateTest, SingleStringTableWithPosListCompactsVarlen)
{
  // Normalizing a lone string view compacts the referenced long-string bytes into an owning
  // buffer, so the result stays readable after the source column is destroyed and does not carry
  // the unselected string's bytes.
  auto source =
    make_string_column({"alpha_long_one", "beta_long_two", "gamma_long_three"}, stream(), mr());
  auto selected                        = source->view();
  std::size_t const source_varlen_size = selected->varlen_size();
  selected->reindex(make_pos_list({2, 0}, stream(), mr()));

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(selected)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 2u);
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(result->column(0)->owns_data());
  EXPECT_TRUE(result->column(0)->owns_varlen());
  EXPECT_LT(result->column(0)->varlen_size(), source_varlen_size);
  source.reset();
  EXPECT_EQ(read_strings(result->column(0), 2, stream(), mr()),
            (std::vector<std::string>{"gamma_long_three", "alpha_long_one"}));
}

TEST_F(ConcatenateTest, SingleTableMixedColumnsPreservesCanonicalColumn)
{
  // The lone-input rebuild is per column: a column already in canonical form keeps its buffers
  // while a position-list-backed sibling is resolved.
  auto canonical                       = make_int32_column({1, 2, 3}, stream());
  void const* const canonical_data_ptr = canonical->data();
  auto selected                        = make_int32_column({30, 10, 20}, stream());
  selected->reindex(make_pos_list({1, 2, 0}, stream(), mr()));  // -> 10, 20, 30

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(canonical));
  columns.push_back(std::move(selected));
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(std::make_unique<Table>(3u, std::move(columns)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 3u);
  EXPECT_EQ(result->column(0)->data(), canonical_data_ptr);
  EXPECT_EQ(result->column(1)->pos_list(), nullptr);
  EXPECT_TRUE(result->column(1)->owns_data());
  EXPECT_EQ(read_int32_column(result->column(0), 3, stream()), (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(read_int32_column(result->column(1), 3, stream()), (std::vector<int32_t>{10, 20, 30}));
}

TEST_F(ConcatenateTest, CompactsBorrowedVarlenAcrossChunks)
{
  // Each chunk views a larger source and selects one long string, so the output varlen holds only
  // the referenced bytes of both chunks rather than both whole source buffers.
  auto first_source =
    make_string_column({"first_selected_long", "first_unselected_long"}, stream(), mr());
  auto second_source =
    make_string_column({"second_selected_long", "second_unselected_long"}, stream(), mr());
  auto first  = first_source->view();
  auto second = second_source->view();
  first->reindex(make_pos_list({0}, stream(), mr()));
  second->reindex(make_pos_list({0}, stream(), mr()));
  std::size_t const source_varlen_total = first->varlen_size() + second->varlen_size();

  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(std::move(first)));
  tables.push_back(single_col_table(std::move(second)));
  auto result = concatenate(std::move(tables), stream(), mr());

  EXPECT_EQ(result->num_rows(), 2u);
  EXPECT_TRUE(result->column(0)->owns_varlen());
  EXPECT_LT(result->column(0)->varlen_size(), source_varlen_total);
  first_source.reset();
  second_source.reset();
  EXPECT_EQ(read_strings(result->column(0), 2, stream(), mr()),
            (std::vector<std::string>{"first_selected_long", "second_selected_long"}));
}

TEST_F(ConcatenateTest, SingleCompressedDataColumnThrows)
{
  // Compressed inputs are rejected on every path, so a plan that runs with one chunk cannot
  // silently start corrupting when the producer emits two.
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(make_for_bitpack_int32_column({1, 2, 3}, stream(), mr())));
  EXPECT_THROW(concatenate(std::move(tables), stream(), mr()), NotImplementedError);
}

TEST_F(ConcatenateTest, SingleCompressedPosListThrows)
{
  std::vector<std::unique_ptr<Table>> tables;
  tables.push_back(single_col_table(
    make_dict_int32_column({10, 20}, {0, 1, 0}, /*bitpack_codes=*/true, stream(), mr())));
  EXPECT_THROW(concatenate(std::move(tables), stream(), mr()), NotImplementedError);
}

}  // namespace
