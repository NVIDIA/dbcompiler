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
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

/// Wraps a predicate body in the dual-index `filter_predicate` signature that the filter kernel
/// expects and returns it as an NvrtcSource ready to hand to FilterCodeContainer. The include
/// provides the ColumnLayout accessors and the FOR-bitpack decode helpers. `preload_columns`
/// records the input columns the body reads from the staged shared-memory tile, which the code
/// container relays to every FilterOperator sharing it.
dbcompiler::NvrtcSource make_predicate(std::string const& body,
                                       std::vector<dbcompiler::SizeType> preload_columns = {})
{
  std::string source =
    "#include <dbcompiler/compression/for_bitpack_device.cuh>\n"
    "using namespace dbcompiler;\n"
    "extern \"C\" __device__ unsigned int filter_predicate(\n"
    "    ColumnLayout const* cols, void const* shared_base,\n"
    "    unsigned int local_idx, unsigned int global_idx) {\n"
    "  " +
    body + "\n}\n";
  return dbcompiler::NvrtcSource{std::move(source), "predicate.cu", std::move(preload_columns)};
}

/// Lowers an Expression AST to bitcode and wraps it as an NvvmSource ready to hand to
/// FilterCodeContainer. The test predicates reference column 0 as a plain (dense, global) column,
/// so a single all-dense descriptor suffices. `column_type` describes the *table* column, not the
/// expression: a nullable one owns a validity slot and a non-nullable one does not, so a predicate
/// reading validity has to be lowered against the nullable type or the emitter folds the test to
/// the constant "every row is valid".
dbcompiler::NvvmSource make_ast_predicate(dbcompiler::Expression const& expr,
                                          dbcompiler::DataType column_type = dbcompiler::DataType{
                                            dbcompiler::DataType::INT32})
{
  std::vector<dbcompiler::ColumnDescriptor> const input_columns{
    dbcompiler::ColumnDescriptor{.type = column_type}};
  return dbcompiler::emit_filter_bitcode(expr, input_columns);
}

/// The table type of a column carrying a validity mask, for `make_ast_predicate`.
inline dbcompiler::DataType const nullable_int32_type{dbcompiler::DataType::INT32,
                                                      /*nullable=*/true};

using dbcompiler::AccessClass;
using dbcompiler::test::make_decimal64_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_int32_column_nullable_no_mask;
using dbcompiler::test::make_int32_column_with_validity;

/// Prints the JIT compilation phase breakdown captured by FilterCodeContainer.
void print_jit_timings(std::string const& label, dbcompiler::JitTimings const& t)
{
  std::cout << "  [JIT " << label << "] "
            << "compile=" << t.compile_ms << "ms  "
            << "fatbin_load=" << t.fatbin_load_ms << "ms  "
            << "jitlink=" << t.jitlink_ms << "ms  "
            << "module_load=" << t.module_load_ms << "ms  "
            << "(ltoir=" << t.ltoir_size << "B, "
            << "kernel_obj=" << t.kernel_object_size << "B, "
            << "cubin=" << t.cubin_size << "B)\n";
}

/// Builds an owning STRING column following the 8-byte per-row layout from docs/strings.md.
///
/// Each row occupies exactly 8 bytes: 2-byte little-endian length followed by either inline
/// characters (len <= 6) or a 6-byte little-endian offset into the varlen buffer (len > 6).
std::unique_ptr<dbcompiler::Column> make_string_column(std::vector<std::string> const& host_strings,
                                                       rmm::cuda_stream_view stream)
{
  auto const num_rows = host_strings.size();
  std::vector<uint8_t> host_data(num_rows * 8, 0);
  std::vector<uint8_t> host_varlen;

  for (size_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    auto const& s   = host_strings[row_idx];
    auto const len  = static_cast<uint16_t>(s.size());
    auto* row_bytes = host_data.data() + row_idx * 8;
    row_bytes[0]    = static_cast<uint8_t>(len & 0xFF);
    row_bytes[1]    = static_cast<uint8_t>((len >> 8) & 0xFF);
    if (s.size() <= 6) {
      std::memcpy(row_bytes + 2, s.data(), s.size());
    } else {
      uint64_t const offset = host_varlen.size();
      for (int byte_idx = 0; byte_idx < 6; ++byte_idx) {
        row_bytes[2 + byte_idx] = static_cast<uint8_t>((offset >> (8 * byte_idx)) & 0xFF);
      }
      host_varlen.insert(host_varlen.end(), s.begin(), s.end());
    }
  }

  auto data_buf = std::make_unique<rmm::device_buffer>(host_data.data(), host_data.size(), stream);
  dbcompiler::Buffer varlen_buffer;
  if (!host_varlen.empty()) {
    auto varlen_buf =
      std::make_unique<rmm::device_buffer>(host_varlen.data(), host_varlen.size(), stream);
    varlen_buffer = dbcompiler::Buffer{std::move(varlen_buf)};
  }
  stream.synchronize();
  return std::make_unique<dbcompiler::Column>(dbcompiler::DataType{dbcompiler::DataType::STRING},
                                              static_cast<dbcompiler::SizeType>(num_rows),
                                              dbcompiler::Buffer{std::move(data_buf)},
                                              dbcompiler::Buffer{},
                                              std::move(varlen_buffer));
}

/// Copies a column's position list to host. Returns an empty vector when no list is attached.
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

class FilterTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    // Force the CUDA runtime to initialize the primary context so the driver API calls inside
    // LTOIRModule (cuModuleLoadData, etc.) find a current context.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }
};

TEST_F(FilterTest, AllRowsPass)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  dbcompiler::FilterCodeContainer code(make_predicate("return true;"));
  dbcompiler::test::compile(code);
  print_jit_timings("AllRowsPass", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  auto const state = filter.execute(std::move(table), result, stream(), mr());

  EXPECT_EQ(state, dbcompiler::OperatorState::finished);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), num_rows);
  ASSERT_EQ(result->num_columns(), 1);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), num_rows);
  std::sort(pos_list.begin(), pos_list.end());
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    EXPECT_EQ(pos_list[row_idx], row_idx);
  }
}

TEST_F(FilterTest, NoRowsPass)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  dbcompiler::FilterCodeContainer code(make_predicate("return false;"));
  dbcompiler::test::compile(code);
  print_jit_timings("NoRowsPass", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 0u);
  EXPECT_TRUE(get_pos_list(result->column(0), stream()).empty());
}

TEST_F(FilterTest, EvenRows)
{
  constexpr dbcompiler::SizeType num_rows     = 1000;
  constexpr dbcompiler::SizeType num_expected = 500;
  // Read column 0's int32 data from its global buffer at the absolute row index.
  dbcompiler::FilterCodeContainer code(
    make_predicate("auto const* col0 = static_cast<int const*>(slot_ptr(cols, 0u));\n"
                   "  return col0[global_idx] % 2 == 0;"));
  dbcompiler::test::compile(code);
  print_jit_timings("EvenRows", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), num_expected);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), num_expected);
  std::sort(pos_list.begin(), pos_list.end());
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_expected; ++row_idx) {
    EXPECT_EQ(pos_list[row_idx], row_idx * 2);
  }
}

// =====================================================================================
// NULL handling
// =====================================================================================

/// Standard SQL comparison semantics: NULL rows are filtered out by `> N`.
TEST_F(FilterTest, SkipsNullsOnComparison)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  dbcompiler::FilterCodeContainer code(
    make_predicate("auto const* v = static_cast<signed char const*>(slot_ptr(cols, 1u));\n"
                   "  if (v && !v[global_idx]) return false;\n"
                   "  auto const* c = static_cast<int const*>(slot_ptr(cols, 0u));\n"
                   "  return c[global_idx] > 500;"));
  dbcompiler::test::compile(code);
  print_jit_timings("SkipsNullsOnComparison", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);
  std::vector<uint8_t> validity(num_rows, 1);
  for (dbcompiler::SizeType row_idx = 1; row_idx < num_rows; row_idx += 2) {
    validity[row_idx] = 0;
  }

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column_with_validity(col_data, validity, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  // Even rows are valid; values > 500 in {502, 504, ..., 998} = 249 rows.
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 249u);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 249u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 502u + 2u * output_idx);
  }
}

/// `IS NULL` predicate keeps only the NULL rows.
TEST_F(FilterTest, IsNullKeepsOnlyNulls)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  dbcompiler::FilterCodeContainer code(
    make_predicate("auto const* v = static_cast<signed char const*>(slot_ptr(cols, 1u));\n"
                   "  return v && !v[global_idx];"));
  dbcompiler::test::compile(code);
  print_jit_timings("IsNullKeepsOnlyNulls", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);
  std::vector<uint8_t> validity(num_rows, 1);
  for (dbcompiler::SizeType row_idx = 1; row_idx < num_rows; row_idx += 2) {
    validity[row_idx] = 0;
  }

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column_with_validity(col_data, validity, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 500u);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 500u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 1u + 2u * output_idx);
  }
}

/// nullable schema without a materialized validity buffer: predicate must short-circuit
/// the NULL check when `columns[4*i+3] == nullptr`.
TEST_F(FilterTest, NullableNoMaskFastPath)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  dbcompiler::FilterCodeContainer code(
    make_predicate("auto const* v = static_cast<signed char const*>(slot_ptr(cols, 1u));\n"
                   "  if (v && !v[global_idx]) return false;\n"
                   "  auto const* c = static_cast<int const*>(slot_ptr(cols, 0u));\n"
                   "  return c[global_idx] > 500;"));
  dbcompiler::test::compile(code);
  print_jit_timings("NullableNoMaskFastPath", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column_nullable_no_mask(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  // No mask -> all rows valid; values > 500 in {501, 502, ..., 999} = 499 rows.
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 499u);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 499u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 501u + output_idx);
  }
}

// =====================================================================================
// String layouts (see docs/strings.md)
// =====================================================================================

/// Exercises the inline (<=6 byte) path. Predicate never touches the varlen buffer.
TEST_F(FilterTest, InlineStringEquals)
{
  constexpr dbcompiler::SizeType num_rows  = 500;
  constexpr dbcompiler::SizeType num_match = 100;
  std::vector<std::string> strings(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_match; ++row_idx) {
    strings[row_idx] = "abc";
  }
  for (dbcompiler::SizeType row_idx = num_match; row_idx < num_rows; ++row_idx) {
    strings[row_idx] = "xy";
  }

  dbcompiler::FilterCodeContainer code(
    make_predicate("auto const* data = static_cast<unsigned char const*>(slot_ptr(cols, 0u));\n"
                   "  auto const* row_bytes = data + global_idx * 8;\n"
                   "  unsigned short len = (unsigned short)row_bytes[0] |\n"
                   "                       ((unsigned short)row_bytes[1] << 8);\n"
                   "  if (len != 3) return false;\n"
                   "  return row_bytes[2] == 'a' && row_bytes[3] == 'b' && row_bytes[4] == 'c';"));
  dbcompiler::test::compile(code);
  print_jit_timings("InlineStringEquals", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_string_column(strings, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), num_match);
}

/// Exercises the long (>6 byte) path: predicate must decode the 6-byte LE offset and
/// dereference the varlen buffer.
TEST_F(FilterTest, LongStringPrefix)
{
  constexpr dbcompiler::SizeType num_rows  = 500;
  constexpr dbcompiler::SizeType num_match = 50;
  std::vector<std::string> strings(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_match; ++row_idx) {
    strings[row_idx] = "ApplePie123";  // 11 chars
  }
  for (dbcompiler::SizeType row_idx = num_match; row_idx < num_rows; ++row_idx) {
    strings[row_idx] = "BananaBread456";  // 14 chars
  }

  dbcompiler::FilterCodeContainer code(make_predicate(
    "auto const* data = static_cast<unsigned char const*>(slot_ptr(cols, 0u));\n"
    "  auto const* varlen = static_cast<unsigned char const*>(slot_ptr(cols, 1u));\n"
    "  auto const* row_bytes = data + global_idx * 8;\n"
    "  unsigned long long offset = 0;\n"
    "  for (int b = 0; b < 6; ++b) offset |= ((unsigned long long)row_bytes[2 + b]) << (8 * b);\n"
    "  return varlen[offset] == 'A';"));
  dbcompiler::test::compile(code);
  print_jit_timings("LongStringPrefix", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_string_column(strings, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), num_match);
}

/// Mixed inline + long in the same column. Predicate dispatches on `len`.
TEST_F(FilterTest, MixedShortAndLong)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  std::vector<std::string> strings(num_rows);
  // Quarter each: inline-match, inline-nomatch, long-match, long-nomatch.
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    switch (row_idx % 4) {
      case 0: strings[row_idx] = "a"; break;
      case 1: strings[row_idx] = "z"; break;
      case 2: strings[row_idx] = "applepie123"; break;
      case 3: strings[row_idx] = "zebrastripes"; break;
    }
  }

  dbcompiler::FilterCodeContainer code(make_predicate(
    "auto const* data = static_cast<unsigned char const*>(slot_ptr(cols, 0u));\n"
    "  auto const* row_bytes = data + global_idx * 8;\n"
    "  unsigned short len = (unsigned short)row_bytes[0] |\n"
    "                       ((unsigned short)row_bytes[1] << 8);\n"
    "  if (len == 0) return false;\n"
    "  unsigned char first;\n"
    "  if (len <= 6) {\n"
    "    first = row_bytes[2];\n"
    "  } else {\n"
    "    auto const* varlen = static_cast<unsigned char const*>(slot_ptr(cols, 1u));\n"
    "    unsigned long long offset = 0;\n"
    "    for (int b = 0; b < 6; ++b) offset |= ((unsigned long long)row_bytes[2 + b]) << (8 * b);\n"
    "    first = varlen[offset];\n"
    "  }\n"
    "  return first == 'a';"));
  dbcompiler::test::compile(code);
  print_jit_timings("MixedShortAndLong", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_string_column(strings, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  // 250 rows of "a" + 250 rows of "applepie123" = 500.
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 500u);
}

/// Boundary: empty string (len=0) and max-length string (len=65535).
TEST_F(FilterTest, EmptyAndMaxLen)
{
  std::vector<std::string> strings;
  strings.emplace_back("");          // len 0
  strings.emplace_back("middle");    // len 6, inline
  strings.emplace_back(65535, 'z');  // len 65535, long
  auto const num_rows = static_cast<dbcompiler::SizeType>(strings.size());

  dbcompiler::FilterCodeContainer code(
    make_predicate("auto const* data = static_cast<unsigned char const*>(slot_ptr(cols, 0u));\n"
                   "  auto const* row_bytes = data + global_idx * 8;\n"
                   "  unsigned short len = (unsigned short)row_bytes[0] |\n"
                   "                       ((unsigned short)row_bytes[1] << 8);\n"
                   "  return len > 0 && len < 65535;"));
  dbcompiler::test::compile(code);
  print_jit_timings("EmptyAndMaxLen", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_string_column(strings, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 1u);
  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 1u);
  EXPECT_EQ(pos_list[0], 1u);
}

// =====================================================================================
// Expression AST path (libNVVM): end-to-end from AST through cubin
// =====================================================================================

/// Drives the new FilterCodeContainer(Expression const&) ctor end to end and verifies the
/// produced pos_list matches the hand-computed expectation. Covers the simplest AST shape.
TEST_F(FilterTest, SimpleGreaterThanViaAst)
{
  constexpr dbcompiler::SizeType num_rows  = 1000;
  constexpr dbcompiler::SizeType num_match = 499;  // values 501..999

  // AST: col0 > 500
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_500 = std::make_shared<dbcompiler::LiteralExpression>(500);
  dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, col0, lit_500};

  dbcompiler::FilterCodeContainer code{make_ast_predicate(predicate)};
  dbcompiler::test::compile(code);
  print_jit_timings("SimpleGreaterThanViaAst", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), num_match);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), num_match);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 501u + output_idx);
  }
}

TEST_F(FilterTest, StringLiteralEqualityViaAst)
{
  using namespace dbcompiler;
  DataType const string_type{DataType::STRING};
  auto column_for_status = std::make_shared<ColumnRefExpression>(0u, string_type);
  auto status_literal    = std::make_shared<LiteralExpression>(LiteralExpression::string("F"));
  auto status_equal =
    std::make_shared<BinaryExpression>(BinaryOperator::EQUAL, column_for_status, status_literal);
  auto column_for_nation = std::make_shared<ColumnRefExpression>(0u, string_type);
  auto nation_literal =
    std::make_shared<LiteralExpression>(LiteralExpression::string("SAUDI ARABIA"));
  auto nation_equal =
    std::make_shared<BinaryExpression>(BinaryOperator::EQUAL, column_for_nation, nation_literal);
  BinaryExpression predicate{BinaryOperator::LOGICAL_OR, status_equal, nation_equal};

  FilterCodeContainer code{make_ast_predicate(predicate, string_type)};
  dbcompiler::test::compile(code);
  FilterOperator filter(&code);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_string_column({"F", "O", "SAUDI ARABIA", "SAUDI", "X"}, stream()));
  std::unique_ptr<Table> input =
    std::make_unique<Table>(static_cast<SizeType>(5), std::move(columns));
  std::unique_ptr<Table> result;
  filter.execute(std::move(input), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 2);
  std::vector<SizeType> positions = get_pos_list(result->column(0), stream());
  std::sort(positions.begin(), positions.end());
  EXPECT_EQ(positions, (std::vector<SizeType>{0u, 2u}));
}

TEST_F(FilterTest, StringContainsLiteralViaAst)
{
  using namespace dbcompiler;
  DataType const string_type{DataType::STRING};
  auto column = std::make_shared<ColumnRefExpression>(0u, string_type);
  StringMatchExpression predicate{column, {"green"}};

  FilterCodeContainer code{make_ast_predicate(predicate, string_type)};
  dbcompiler::test::compile(code);
  FilterOperator filter(&code);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(test::make_string_column(
    {"forest green part", "blue", "green", "greener", "gree"}, stream(), mr()));
  std::unique_ptr<Table> input =
    std::make_unique<Table>(static_cast<SizeType>(5), std::move(columns));
  std::unique_ptr<Table> result;
  filter.execute(std::move(input), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 3);
  std::vector<SizeType> positions = get_pos_list(result->column(0), stream());
  std::sort(positions.begin(), positions.end());
  EXPECT_EQ(positions, (std::vector<SizeType>{0u, 2u, 3u}));
}

TEST_F(FilterTest, StringMatchMatchesReferenceAcrossAlignmentsAndAllocationBoundaries)
{
  using namespace dbcompiler;
  std::vector<std::vector<std::string>> patterns{{},
                                                 {""},
                                                 {"green"},
                                                 {"a", "b", "c"},
                                                 {"a", "b", "c", "d"},
                                                 {"ab", "ab", "ab"},
                                                 {"aba", "ba", "ba"},
                                                 {"", "a", "", "b", "", "c", ""},
                                                 {"Customer", "Complaints"},
                                                 {"special", "requests"},
                                                 {"aba", "ba"},
                                                 {"", "a"},
                                                 {"a", ""},
                                                 {"", ""},
                                                 {"%", "_"},
                                                 {std::string("\0a", 2), std::string("\xff\0", 2)}};
  for (std::size_t length : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 65u}) {
    patterns.push_back({std::string(length, 'a') + 'b', std::string(length, 'c') + 'd'});
    patterns.push_back({std::string(length, 'a') + 'b'});
  }
  patterns.emplace_back(16, "ab");
  std::mt19937 random{42};
  for (std::vector<std::string> const& segments : patterns) {
    SCOPED_TRACE(::testing::PrintToString(segments));
    auto column = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
    StringMatchExpression const predicate{column, segments};
    FilterCodeContainer code{make_ast_predicate(predicate, DataType{DataType::STRING})};
    dbcompiler::test::compile(code);
    FilterOperator filter{&code};
    std::string const adjacent = std::accumulate(segments.begin(), segments.end(), std::string{});
    std::string const reversed = std::accumulate(segments.rbegin(), segments.rend(), std::string{});
    std::vector<std::string> strings{"",
                                     "a",
                                     "ab",
                                     "aba",
                                     "abab",
                                     "ababa",
                                     "abcdef",
                                     adjacent,
                                     reversed,
                                     adjacent + adjacent,
                                     "Complaints Customer",
                                     "customer Complaints"};
    strings.insert(strings.end(), segments.begin(), segments.end());
    for (std::size_t start = 0; start < 4; ++start) {
      for (std::size_t gap = 0; gap < 8; ++gap) {
        for (std::size_t tail = 0; tail < 4; ++tail) {
          std::string value(start, 'x');
          for (std::size_t segment_idx = 0; segment_idx < segments.size(); ++segment_idx) {
            if (segment_idx > 0) { value += std::string(gap, 'x'); }
            value += segments[segment_idx];
          }
          strings.push_back(value + std::string(tail, 'x'));
        }
      }
    }
    for (std::size_t row_idx = 0; row_idx < 100; ++row_idx) {
      std::string value(random() % 40, 'a');
      for (char& byte : value) {
        byte = static_cast<char>('a' + random() % 4);
      }
      strings.push_back(std::move(value));
    }
    // Align the final row to 256 bytes and end it exactly at the allocation boundary. In the
    // eight-byte pattern case the benchmark's unconditional final lookahead reads the next word.
    std::size_t varlen_size = 0;
    for (std::string const& value : strings) {
      if (value.size() > 6) { varlen_size += (value.size() + 3) & ~std::size_t{3}; }
    }
    strings.push_back(std::string(512 - varlen_size % 256, 'x'));
    strings.push_back(std::string(256 - adjacent.size(), 'x') + adjacent);
    std::vector<SizeType> expected;
    for (SizeType row_idx = 0; row_idx < strings.size(); ++row_idx) {
      bool matches       = true;
      std::size_t cursor = 0;
      for (std::string const& segment : segments) {
        std::size_t const position = strings[row_idx].find(segment, cursor);
        if (position == std::string::npos) {
          matches = false;
          break;
        }
        cursor = position + segment.size();
      }
      if (matches) { expected.push_back(row_idx); }
    }
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(test::make_string_column(strings, stream(), mr()));
    auto input = std::make_unique<Table>(static_cast<SizeType>(strings.size()), std::move(columns));
    std::unique_ptr<Table> result;
    filter.execute(std::move(input), result, stream(), mr());
    if (result == nullptr) {
      EXPECT_TRUE(expected.empty());
      continue;
    }
    std::vector<SizeType> positions = get_pos_list(result->column(0), stream());
    std::sort(positions.begin(), positions.end());
    EXPECT_EQ(positions, expected);
  }
}

TEST_F(FilterTest, NotStringMatchComposesWithShortCircuitAndInlineSubstring)
{
  using namespace dbcompiler;
  auto text   = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
  auto prefix = std::make_shared<BinaryExpression>(
    BinaryOperator::STARTS_WITH,
    text,
    std::make_shared<LiteralExpression>(LiteralExpression::string("a")));
  auto substring = std::make_shared<SubstringExpression>(text, 1, 6);
  auto match     = std::make_shared<StringMatchExpression>(
    substring, std::vector<std::string>{"a", "b", "c", "d"});
  auto negated = std::make_shared<UnaryExpression>(UnaryOperator::LOGICAL_NOT, match);
  BinaryExpression const predicate{BinaryOperator::LOGICAL_AND, prefix, negated};
  FilterCodeContainer code{make_ast_predicate(predicate, DataType{DataType::STRING})};
  dbcompiler::test::compile(code);
  FilterOperator filter{&code};
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(test::make_string_column(
    {"", "abcd", "abxcd", "abxxxxcd", "axyz", "ab", "xyz", "abxxcd trailing"}, stream(), mr()));
  auto input = std::make_unique<Table>(8, std::move(columns));
  std::unique_ptr<Table> result;
  filter.execute(std::move(input), result, stream(), mr());
  ASSERT_NE(result, nullptr);
  std::vector<SizeType> positions = get_pos_list(result->column(0), stream());
  std::sort(positions.begin(), positions.end());
  EXPECT_EQ(positions, (std::vector<SizeType>{3, 4, 5}));
}

TEST_F(FilterTest, StringStartsWithLiteralShortAndLongInputsViaShortCircuitAst)
{
  using namespace dbcompiler;
  DataType const int32_type{DataType::INT32};
  DataType const string_type{DataType::STRING};
  auto size         = std::make_shared<ColumnRefExpression>(0u, int32_type);
  auto minimum_size = std::make_shared<LiteralExpression>(1);
  auto size_matches =
    std::make_shared<BinaryExpression>(BinaryOperator::GREATER_EQUAL, size, minimum_size);
  auto name         = std::make_shared<ColumnRefExpression>(1u, string_type);
  auto prefix       = std::make_shared<LiteralExpression>(LiteralExpression::string("forest"));
  auto name_matches = std::make_shared<BinaryExpression>(BinaryOperator::STARTS_WITH, name, prefix);
  BinaryExpression predicate{BinaryOperator::LOGICAL_AND, size_matches, name_matches};

  std::vector<ColumnDescriptor> const input_columns{ColumnDescriptor{.type = int32_type},
                                                    ColumnDescriptor{.type = string_type}};
  FilterCodeContainer code{emit_filter_bitcode(predicate, input_columns)};
  dbcompiler::test::compile(code);
  FilterOperator filter(&code);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column({1, 1, 1, 0, 1, 1, 1}, stream()));
  columns.push_back(make_string_column(
    {"forest", "forest green", "fore", "forest hidden", "forestry", "Forest", "forest"}, stream()));
  std::unique_ptr<Table> input =
    std::make_unique<Table>(static_cast<SizeType>(7), std::move(columns));
  std::unique_ptr<Table> result;
  filter.execute(std::move(input), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 4);
  std::vector<SizeType> positions = get_pos_list(result->column(0), stream());
  std::sort(positions.begin(), positions.end());
  EXPECT_EQ(positions, (std::vector<SizeType>{0u, 1u, 4u, 6u}));
}

TEST_F(FilterTest, DecimalCastUpscalesIntegerAndDownscalesTowardZero)
{
  using namespace dbcompiler;
  auto integer = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto integer_decimal =
    std::make_shared<CastExpression>(integer, DataType{DataType::DECIMAL64, /*scale=*/2});
  auto integer_threshold =
    std::make_shared<LiteralExpression>(LiteralExpression::decimal64(450, /*scale=*/2));
  BinaryExpression integer_predicate{
    BinaryOperator::GREATER_EQUAL, integer_decimal, integer_threshold};
  std::vector<ColumnDescriptor> const integer_input_columns{
    ColumnDescriptor{.type = DataType{DataType::INT32}}};
  FilterCodeContainer integer_code{emit_filter_bitcode(integer_predicate, integer_input_columns)};
  dbcompiler::test::compile(integer_code);
  FilterOperator integer_filter(&integer_code);
  std::vector<std::unique_ptr<Column>> integer_columns;
  integer_columns.push_back(make_int32_column({-5, 4, 5, 6}, stream()));
  std::unique_ptr<Table> integer_input =
    std::make_unique<Table>(static_cast<SizeType>(4), std::move(integer_columns));
  std::unique_ptr<Table> integer_result;
  integer_filter.execute(std::move(integer_input), integer_result, stream(), mr());

  ASSERT_NE(integer_result, nullptr);
  std::vector<SizeType> integer_positions = get_pos_list(integer_result->column(0), stream());
  std::sort(integer_positions.begin(), integer_positions.end());
  EXPECT_EQ(integer_positions, (std::vector<SizeType>{2u, 3u}));

  auto decimal =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::DECIMAL64, /*scale=*/4});
  auto rescaled =
    std::make_shared<CastExpression>(decimal, DataType{DataType::DECIMAL64, /*scale=*/2});
  auto negative_threshold =
    std::make_shared<LiteralExpression>(LiteralExpression::decimal64(-450, /*scale=*/2));
  BinaryExpression decimal_predicate{BinaryOperator::EQUAL, rescaled, negative_threshold};
  std::vector<ColumnDescriptor> const decimal_input_columns{
    ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/4}}};
  FilterCodeContainer decimal_code{emit_filter_bitcode(decimal_predicate, decimal_input_columns)};
  dbcompiler::test::compile(decimal_code);
  FilterOperator decimal_filter(&decimal_code);
  std::vector<std::unique_ptr<Column>> decimal_columns;
  decimal_columns.push_back(
    make_decimal64_column({-45100, -45099, -44999, 45099}, /*scale=*/4, stream()));
  std::unique_ptr<Table> decimal_input =
    std::make_unique<Table>(static_cast<SizeType>(4), std::move(decimal_columns));
  std::unique_ptr<Table> decimal_result;
  decimal_filter.execute(std::move(decimal_input), decimal_result, stream(), mr());

  ASSERT_NE(decimal_result, nullptr);
  EXPECT_EQ(get_pos_list(decimal_result->column(0), stream()), (std::vector<SizeType>{1u}));
}

TEST_F(FilterTest, StringEndsWithLiteralShortAndLongInputsViaShortCircuitAst)
{
  using namespace dbcompiler;
  DataType const int32_type{DataType::INT32};
  DataType const string_type{DataType::STRING};
  auto size         = std::make_shared<ColumnRefExpression>(0u, int32_type);
  auto target_size  = std::make_shared<LiteralExpression>(15);
  auto size_matches = std::make_shared<BinaryExpression>(BinaryOperator::EQUAL, size, target_size);
  auto type         = std::make_shared<ColumnRefExpression>(1u, string_type);
  auto suffix       = std::make_shared<LiteralExpression>(LiteralExpression::string("BRASS"));
  auto type_matches = std::make_shared<BinaryExpression>(BinaryOperator::ENDS_WITH, type, suffix);
  BinaryExpression predicate{BinaryOperator::LOGICAL_AND, size_matches, type_matches};

  std::vector<ColumnDescriptor> const input_columns{ColumnDescriptor{.type = int32_type},
                                                    ColumnDescriptor{.type = string_type}};
  FilterCodeContainer code{emit_filter_bitcode(predicate, input_columns)};
  dbcompiler::test::compile(code);
  FilterOperator filter(&code);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column({15, 15, 15, 15, 10, 15, 15}, stream()));
  columns.push_back(make_string_column(
    {"BRASS", "XBRASS", "BRAS", "POLISHED BRASS", "BURNISHED BRASS", "BURNISHED COPPER", "BRASSX"},
    stream()));
  std::unique_ptr<Table> input =
    std::make_unique<Table>(static_cast<SizeType>(7), std::move(columns));
  std::unique_ptr<Table> result;
  filter.execute(std::move(input), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 3);
  std::vector<SizeType> positions = get_pos_list(result->column(0), stream());
  std::sort(positions.begin(), positions.end());
  EXPECT_EQ(positions, (std::vector<SizeType>{0u, 1u, 3u}));
}

/// Differential equivalence: compiling the same predicate via the AST path
/// (emit_filter_bitcode + libNVVM) versus the source-string path (NVRTC) must produce
/// byte-identical pos_lists.
/// This is the central invariant the whole AST-to-cubin pipeline is built around.
TEST_F(FilterTest, BoundedRangeViaAstDifferentialVsNvrtc)
{
  constexpr dbcompiler::SizeType num_rows     = 1000;
  constexpr dbcompiler::SizeType num_expected = 699;  // values 101..799

  // Build the same predicate two ways.
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col_a    = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_100  = std::make_shared<dbcompiler::LiteralExpression>(100);
  auto gt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col_a, lit_100);
  auto col_b   = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_800 = std::make_shared<dbcompiler::LiteralExpression>(800);
  auto lt      = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::LESS, col_b, lit_800);
  dbcompiler::BinaryExpression ast_predicate{dbcompiler::BinaryOperator::LOGICAL_AND, gt, lt};

  auto const source_predicate = make_predicate(
    "auto const* col0 = static_cast<int const*>(slot_ptr(cols, 0u));\n"
    "  return col0[global_idx] > 100 && col0[global_idx] < 800;");

  dbcompiler::FilterCodeContainer ast_code{make_ast_predicate(ast_predicate)};
  dbcompiler::FilterCodeContainer src_code{source_predicate};
  dbcompiler::test::compile(ast_code);
  dbcompiler::test::compile(src_code);
  print_jit_timings("AstPath", ast_code.jit_timings());
  print_jit_timings("NvrtcPath", src_code.jit_timings());

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  auto run_filter = [&](dbcompiler::FilterCodeContainer const& code) {
    dbcompiler::FilterOperator filter(&code);
    std::vector<std::unique_ptr<dbcompiler::Column>> columns;
    columns.push_back(make_int32_column(col_data, stream()));
    auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));
    std::unique_ptr<dbcompiler::Table> result;
    filter.execute(std::move(table), result, stream(), mr());
    auto pos_list = get_pos_list(result->column(0), stream());
    std::sort(pos_list.begin(), pos_list.end());
    return pos_list;
  };

  auto const ast_pos_list = run_filter(ast_code);
  auto const src_pos_list = run_filter(src_code);

  // Core invariant: the two compile paths produce identical output for the same predicate
  // on the same data.
  ASSERT_EQ(ast_pos_list.size(), src_pos_list.size());
  EXPECT_EQ(ast_pos_list, src_pos_list);

  // Sanity-check both paths against the hand-computed expected set.
  ASSERT_EQ(ast_pos_list.size(), num_expected);
  for (size_t output_idx = 0; output_idx < ast_pos_list.size(); ++output_idx) {
    EXPECT_EQ(ast_pos_list[output_idx], 101u + output_idx);
  }
}

/// AST equivalent of `SkipsNullsOnComparison`: `IsNotNull(col0) AND (col0 > 500)`. The pos_list
/// must match the NVRTC counterpart byte for byte.
TEST_F(FilterTest, SkipsNullsOnComparisonViaAst)
{
  constexpr dbcompiler::SizeType num_rows = 1000;

  auto col_type     = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col_for_null = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto is_not_null  = std::make_shared<dbcompiler::UnaryExpression>(
    dbcompiler::UnaryOperator::IS_NOT_NULL, col_for_null);
  auto col_for_cmp = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_500     = std::make_shared<dbcompiler::LiteralExpression>(500);
  auto gt          = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col_for_cmp, lit_500);
  dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::LOGICAL_AND, is_not_null, gt};

  dbcompiler::FilterCodeContainer code{make_ast_predicate(predicate, nullable_int32_type)};
  dbcompiler::test::compile(code);
  print_jit_timings("SkipsNullsOnComparisonViaAst", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);
  std::vector<uint8_t> validity(num_rows, 1);
  for (dbcompiler::SizeType row_idx = 1; row_idx < num_rows; row_idx += 2) {
    validity[row_idx] = 0;
  }

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column_with_validity(col_data, validity, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  // Same expectation as the NVRTC SkipsNullsOnComparison test: 249 rows, {502, 504, ..., 998}.
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 249u);
  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 249u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 502u + 2u * output_idx);
  }
}

/// AST equivalent of `IsNullKeepsOnlyNulls`: just `IsNull(col0)`.
TEST_F(FilterTest, IsNullKeepsOnlyNullsViaAst)
{
  constexpr dbcompiler::SizeType num_rows = 1000;

  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression predicate{dbcompiler::UnaryOperator::IS_NULL, col0};

  dbcompiler::FilterCodeContainer code{make_ast_predicate(predicate, nullable_int32_type)};
  dbcompiler::test::compile(code);
  print_jit_timings("IsNullKeepsOnlyNullsViaAst", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);
  std::vector<uint8_t> validity(num_rows, 1);
  for (dbcompiler::SizeType row_idx = 1; row_idx < num_rows; row_idx += 2) {
    validity[row_idx] = 0;
  }

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column_with_validity(col_data, validity, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  // All odd rows are NULL: {1, 3, ..., 999} = 500 rows.
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 500u);
  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 500u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 1u + 2u * output_idx);
  }
}

/// AST equivalent of `NullableNoMaskFastPath`: same predicate as the SkipsNulls test, but on
/// a column whose validity buffer is not materialized. Exercises the emitter's `validity_ptr
/// == nullptr` branch which falls through to "all rows valid".
TEST_F(FilterTest, NullableNoMaskFastPathViaAst)
{
  constexpr dbcompiler::SizeType num_rows = 1000;

  auto col_type     = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col_for_null = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto is_not_null  = std::make_shared<dbcompiler::UnaryExpression>(
    dbcompiler::UnaryOperator::IS_NOT_NULL, col_for_null);
  auto col_for_cmp = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_500     = std::make_shared<dbcompiler::LiteralExpression>(500);
  auto gt          = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col_for_cmp, lit_500);
  dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::LOGICAL_AND, is_not_null, gt};

  dbcompiler::FilterCodeContainer code{make_ast_predicate(predicate, nullable_int32_type)};
  dbcompiler::test::compile(code);
  print_jit_timings("NullableNoMaskFastPathViaAst", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column_nullable_no_mask(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  // No mask -> all rows valid; values > 500 = {501, ..., 999} = 499 rows.
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 499u);
  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 499u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 501u + output_idx);
  }
}

/// Benchmark only -- no correctness assertions. Compiles a trivial predicate twice via
/// the AST + libNVVM path back to back. The first compile pays the one-time cost of
/// dlopening libnvvm, libnvJitLink, and the kernel .o page cache miss; the second compile
/// reuses all of that warm state. Lives in its own TEST_F so ctest gives it a fresh
/// process where everything actually starts cold (sibling tests in the same process would
/// have already warmed nvJitLink and the file cache).
TEST_F(FilterTest, JitTimingsAstColdAndWarm)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_500 = std::make_shared<dbcompiler::LiteralExpression>(500);
  dbcompiler::BinaryExpression ast_predicate{dbcompiler::BinaryOperator::GREATER, col0, lit_500};

  dbcompiler::FilterCodeContainer ast_cold{make_ast_predicate(ast_predicate)};
  dbcompiler::test::compile(ast_cold);
  print_jit_timings("AST cold", ast_cold.jit_timings());

  dbcompiler::FilterCodeContainer ast_warm{make_ast_predicate(ast_predicate)};
  dbcompiler::test::compile(ast_warm);
  print_jit_timings("AST warm", ast_warm.jit_timings());
}

/// Symmetric counterpart to JitTimingsAstColdAndWarm for the NVRTC source path. Compared
/// against the AST test, the cold-vs-cold and warm-vs-warm pairs are now apples to
/// apples: each test starts in its own process with all JIT libraries and the kernel .o
/// page cache untouched.
TEST_F(FilterTest, JitTimingsNvrtcColdAndWarm)
{
  auto const src = make_predicate(
    "auto const* col0 = static_cast<int const*>(slot_ptr(cols, 0u));\n"
    "  return col0[global_idx] > 500;");

  dbcompiler::FilterCodeContainer nvrtc_cold{src};
  dbcompiler::test::compile(nvrtc_cold);
  print_jit_timings("NVRTC cold", nvrtc_cold.jit_timings());

  dbcompiler::FilterCodeContainer nvrtc_warm{src};
  dbcompiler::test::compile(nvrtc_warm);
  print_jit_timings("NVRTC warm", nvrtc_warm.jit_timings());
}

// =====================================================================================
// Chained filters: pos_list composition + validity sharing invariants
// =====================================================================================

/// Two filters back-to-back. The second filter receives a column that already carries a
/// pos_list. Verifies that:
///   1. The composed pos_list contains the correct physical row indices.
///   2. The data and validity buffers are never copied (pointer identity preserved).
TEST_F(FilterTest, ChainedFiltersComposePositionList)
{
  constexpr dbcompiler::SizeType num_rows = 1000;

  // Same predicate logic for both stages, parameterized by a literal threshold. The two stages do
  // not share a source: stage 2's input carries a position list and stage 1's does not, which both
  // adds the position-list slot and pushes the nullable column's validity from slot 1 to slot 2.
  // Resolving the row through the list is a property of the schema the fragment is compiled
  // against, not a runtime branch on a possibly-null pointer.
  auto make_threshold_predicate = [](char const* cmp, int threshold, bool has_pos_list) {
    std::string const read_phys =
      has_pos_list ? "auto const* p = static_cast<unsigned int const*>(slot_ptr(cols, 1u));\n"
                     "  auto phys = p[global_idx];\n"
                   : "auto phys = global_idx;\n";
    char const* validity_slot = has_pos_list ? "2u" : "1u";
    return read_phys + "  auto const* v = static_cast<signed char const*>(slot_ptr(cols, " +
           validity_slot +
           "));\n"
           "  if (v && !v[phys]) return false;\n"
           "  auto const* c = static_cast<int const*>(slot_ptr(cols, 0u));\n"
           "  return c[phys] " +
           cmp + " " + std::to_string(threshold) + ";";
  };

  dbcompiler::FilterCodeContainer code1(
    make_predicate(make_threshold_predicate(">", 100, /*has_pos_list=*/false)));
  dbcompiler::test::compile(code1);
  print_jit_timings("Chained.Stage1", code1.jit_timings());
  dbcompiler::FilterCodeContainer code2(
    make_predicate(make_threshold_predicate("<", 800, /*has_pos_list=*/true)));
  dbcompiler::test::compile(code2);
  print_jit_timings("Chained.Stage2", code2.jit_timings());
  dbcompiler::FilterOperator filter1(&code1);
  dbcompiler::FilterOperator filter2(&code2);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);
  std::vector<uint8_t> validity(num_rows, 1);
  for (dbcompiler::SizeType row_idx = 1; row_idx < num_rows; row_idx += 2) {
    validity[row_idx] = 0;
  }

  auto original_col               = make_int32_column_with_validity(col_data, validity, stream());
  void const* const original_data = original_col->data();
  void const* const original_validity = original_col->validity();

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(std::move(original_col));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  // Stage 1: even rows with value > 100 = {102, 104, ..., 998} = 449 rows.
  std::unique_ptr<dbcompiler::Table> intermediate;
  filter1.execute(std::move(table), intermediate, stream(), mr());
  ASSERT_NE(intermediate, nullptr);
  EXPECT_EQ(intermediate->num_rows(), 449u);
  EXPECT_EQ(intermediate->column(0)->data(), original_data);
  EXPECT_EQ(intermediate->column(0)->validity(), original_validity);
  ASSERT_NE(intermediate->column(0)->pos_list(), nullptr);

  // Stage 2: even rows with 100 < value < 800 = {102, 104, ..., 798} = 349 rows.
  std::unique_ptr<dbcompiler::Table> result;
  filter2.execute(std::move(intermediate), result, stream(), mr());
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 349u);
  EXPECT_EQ(result->column(0)->data(), original_data);
  EXPECT_EQ(result->column(0)->validity(), original_validity);

  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 349u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 102u + 2u * output_idx);
  }
}

// =====================================================================================
// Compressed (FOR-bitpack) inputs and TMA preloading through the dual-index ABI
// =====================================================================================

/// Filters a FOR-bitpacked column with the predicate decoding from global memory, then resolves
/// the resulting pos-list-over-compressed-data table through Column::materialize's decode-gather.
TEST_F(FilterTest, BitpackedColumnGlobalDecodeAndMaterialize)
{
  constexpr dbcompiler::SizeType num_rows = 5000;  // several tiles plus a ragged tail
  dbcompiler::FilterCodeContainer code(
    make_predicate("return decode_for_bitpack_slot_i32(cols, slot_ptr(cols, 0u), 0u, global_idx)\n"
                   "         % 5 == 0;"));
  dbcompiler::test::compile(code);
  print_jit_timings("BitpackedColumnGlobalDecodeAndMaterialize", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  // values[row_idx] = 100 + row_idx, so min_val = 100 exercises the FOR offset and
  // (value % 5 == 0) passes exactly the rows where row_idx % 5 == 0.
  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 100);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(dbcompiler::test::make_for_bitpack_column(
    col_data, dbcompiler::DataType{dbcompiler::DataType::INT32}, stream(), mr()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 1000u);
  auto const pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 1000u);
  {
    auto sorted = pos_list;
    std::sort(sorted.begin(), sorted.end());
    for (size_t output_idx = 0; output_idx < sorted.size(); ++output_idx) {
      EXPECT_EQ(sorted[output_idx], 5u * output_idx);
    }
  }

  // Materialize gather-decodes the bitpacked data at the (unsorted) pos-list order.
  result->column(0)->materialize(stream(),
                                 mr(),
                                 dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                   dbcompiler::RowLayout::dense});
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  auto const values = dbcompiler::test::read_int32_column(result->column(0), 1000u, stream());
  for (size_t output_idx = 0; output_idx < values.size(); ++output_idx) {
    EXPECT_EQ(values[output_idx], static_cast<int32_t>(100u + pos_list[output_idx]));
  }
}

/// Same filter as above, but the bitpacked column is TMA-staged into shared memory and the
/// predicate decodes the tile slice at the tile-local row.
TEST_F(FilterTest, BitpackedColumnPreloadedDecode)
{
  constexpr dbcompiler::SizeType num_rows = 5000;
  dbcompiler::FilterCodeContainer code(make_predicate(
    "return decode_for_bitpack_slot_i32(\n"
    "           cols, preload_slot_ptr(cols, shared_base, 0u), 0u, local_idx) % 5 == 0;",
    /*preload_columns=*/{0u}));
  dbcompiler::test::compile(code);
  print_jit_timings("BitpackedColumnPreloadedDecode", code.jit_timings());
  dbcompiler::FilterOperator filter(&code);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 100);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(dbcompiler::test::make_for_bitpack_column(
    col_data, dbcompiler::DataType{dbcompiler::DataType::INT32}, stream(), mr()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 1000u);
  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 1000u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 5u * output_idx);
  }
}

/// Builds the LLVM predicate `column 0 <op> literal` over a single LINEAR-encoded column.
/// The returned source records `preload_columns`, so the container relays the staged set to the
/// `FilterOperator` automatically.
dbcompiler::NvvmSource make_linear_ast_predicate(
  dbcompiler::DataType column_type,
  dbcompiler::BinaryOperator comparison,
  dbcompiler::LiteralExpression literal,
  std::vector<dbcompiler::SizeType> preload_columns = {})
{
  using namespace dbcompiler;
  std::vector<ColumnDescriptor> const descriptors{
    ColumnDescriptor{.type = column_type, .value_spec = linear_spec()}};
  auto column = std::make_shared<ColumnRefExpression>(0u, column_type);
  BinaryExpression predicate{
    comparison, column, std::make_shared<LiteralExpression>(std::move(literal))};
  return emit_filter_bitcode(predicate, descriptors, preload_columns);
}

/// Row indices of `values` satisfying `predicate`, computed on the host from the values the encoder
/// was given. Deliberately avoids `decode_linear()`, which would let a decoder bug pass unnoticed.
template <typename T, typename Predicate>
std::vector<dbcompiler::SizeType> expected_rows(std::vector<T> const& values, Predicate predicate)
{
  std::vector<dbcompiler::SizeType> rows;
  for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
    if (predicate(values[row_idx])) { rows.push_back(static_cast<dbcompiler::SizeType>(row_idx)); }
  }
  return rows;
}

/// A declining column whose noise makes the encoder pick a negative slope and a residual width
/// that is not a divisor of 32, so some residuals straddle a packed-word boundary.
std::vector<int32_t> declining_under_noise(dbcompiler::SizeType num_rows)
{
  std::vector<int32_t> values(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    values[row_idx] = 1000000 - 37 * row_idx + (row_idx * 37 + 11) % 301;
  }
  return values;
}

/// Fails if the encoder stops producing the line `declining_under_noise` is written around, rather
/// than letting the coverage silently thin out.
void expect_negative_slope_with_cross_word_residuals(dbcompiler::Column const& column)
{
  dbcompiler::LinearMetadata const line = column.data_sequence().slot(0).metadata.linear;
  EXPECT_LT(line.slope, 0);
  ASSERT_GT(line.bit_width, 0u);
  EXPECT_NE(32u % line.bit_width, 0u);
}

/// LINEAR INT32 read from global memory through generated LLVM IR.
TEST_F(FilterTest, LinearInt32ColumnGlobalDecode)
{
  using namespace dbcompiler;
  constexpr SizeType num_rows       = 5000;  // several tiles plus a ragged tail
  constexpr int32_t threshold_value = 900000;

  std::vector<int32_t> const col_data = declining_under_noise(num_rows);
  FilterCodeContainer code{make_linear_ast_predicate(
    DataType{DataType::INT32}, BinaryOperator::GREATER, LiteralExpression{threshold_value})};
  dbcompiler::test::compile(code);
  print_jit_timings("LinearInt32ColumnGlobalDecode", code.jit_timings());
  FilterOperator filter(&code);

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(dbcompiler::test::make_linear_int32_column(col_data, stream(), mr()));
  expect_negative_slope_with_cross_word_residuals(*columns.back());
  auto table = std::make_unique<Table>(num_rows, std::move(columns));

  std::unique_ptr<Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  std::vector<SizeType> const expected =
    expected_rows(col_data, [](int32_t value) { return value > threshold_value; });
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), static_cast<SizeType>(expected.size()));
  std::vector<SizeType> pos_list = get_pos_list(result->column(0), stream());
  std::sort(pos_list.begin(), pos_list.end());
  EXPECT_EQ(pos_list, expected);
}

/// The same column staged into shared memory, where the residual is read at the tile-local row
/// while the line is evaluated at the global row. Reusing one index for both decodes every tile
/// after the first against the wrong point on the line, so the surviving rows must match exactly.
TEST_F(FilterTest, LinearInt32ColumnStagedDecode)
{
  using namespace dbcompiler;
  constexpr SizeType num_rows       = 5000;
  constexpr int32_t threshold_value = 900000;

  std::vector<int32_t> const col_data = declining_under_noise(num_rows);
  FilterCodeContainer code{make_linear_ast_predicate(DataType{DataType::INT32},
                                                     BinaryOperator::GREATER,
                                                     LiteralExpression{threshold_value},
                                                     /*preload_columns=*/{0u})};
  dbcompiler::test::compile(code);
  print_jit_timings("LinearInt32ColumnStagedDecode", code.jit_timings());
  FilterOperator filter(&code);

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(dbcompiler::test::make_linear_int32_column(col_data, stream(), mr()));
  expect_negative_slope_with_cross_word_residuals(*columns.back());
  auto table = std::make_unique<Table>(num_rows, std::move(columns));

  std::unique_ptr<Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  std::vector<SizeType> const expected =
    expected_rows(col_data, [](int32_t value) { return value > threshold_value; });
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), static_cast<SizeType>(expected.size()));
  std::vector<SizeType> pos_list = get_pos_list(result->column(0), stream());
  std::sort(pos_list.begin(), pos_list.end());
  EXPECT_EQ(pos_list, expected);
}

/// LINEAR INT64 over an exactly linear column, whose residual width is zero: the decode must
/// return the line at full 64-bit width without touching the empty payload.
TEST_F(FilterTest, LinearInt64ExactLineGlobalDecode)
{
  using namespace dbcompiler;
  constexpr SizeType num_rows       = 3000;
  constexpr int64_t first_value     = 4000000000000;
  constexpr int64_t step            = -7777777;
  constexpr int64_t threshold_value = 3990000000000;

  std::vector<int64_t> col_data(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    col_data[row_idx] = first_value + step * row_idx;
  }

  FilterCodeContainer code{make_linear_ast_predicate(
    DataType{DataType::INT64}, BinaryOperator::LESS, LiteralExpression::int64(threshold_value))};
  dbcompiler::test::compile(code);
  print_jit_timings("LinearInt64ExactLineGlobalDecode", code.jit_timings());
  FilterOperator filter(&code);

  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(dbcompiler::test::make_linear_int64_column(col_data, stream(), mr()));
  LinearMetadata const metadata = columns.back()->data_sequence().slot(0).metadata.linear;
  ASSERT_EQ(metadata.bit_width, 0u);
  ASSERT_EQ(metadata.slope, step);
  auto table = std::make_unique<Table>(num_rows, std::move(columns));

  std::unique_ptr<Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  std::vector<SizeType> const expected =
    expected_rows(col_data, [](int64_t value) { return value < threshold_value; });
  ASSERT_NE(result, nullptr);
  ASSERT_FALSE(expected.empty());
  EXPECT_EQ(result->num_rows(), static_cast<SizeType>(expected.size()));
  std::vector<SizeType> pos_list = get_pos_list(result->column(0), stream());
  std::sort(pos_list.begin(), pos_list.end());
  EXPECT_EQ(pos_list, expected);
}

/// TMA-stages a dense (uncompressed) column and reads it from the shared tile at the tile-local
/// row, with a non-default tile size.
TEST_F(FilterTest, PreloadedDenseColumn)
{
  constexpr dbcompiler::SizeType num_rows = 10000;
  dbcompiler::FilterCodeContainer code(
    make_predicate("auto const* col0 =\n"
                   "    static_cast<int const*>(preload_slot_ptr(cols, shared_base, 0u));\n"
                   "  return col0[local_idx] > 500;",
                   /*preload_columns=*/{0u}));
  dbcompiler::test::compile(code);
  print_jit_timings("PreloadedDenseColumn", code.jit_timings());
  dbcompiler::FilterOperator filter(&code, /*tile_rows=*/512);

  std::vector<int32_t> col_data(num_rows);
  std::iota(col_data.begin(), col_data.end(), 0);

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(make_int32_column(col_data, stream()));
  auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

  std::unique_ptr<dbcompiler::Table> result;
  filter.execute(std::move(table), result, stream(), mr());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->num_rows(), 9499u);
  auto pos_list = get_pos_list(result->column(0), stream());
  ASSERT_EQ(pos_list.size(), 9499u);
  std::sort(pos_list.begin(), pos_list.end());
  for (size_t output_idx = 0; output_idx < pos_list.size(); ++output_idx) {
    EXPECT_EQ(pos_list[output_idx], 501u + output_idx);
  }
}

}  // namespace
