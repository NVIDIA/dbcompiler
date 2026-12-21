/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compile_utilities.hpp"
#include "test_utils.hpp"

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/reduce.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using dbcompiler::test::make_dict_int32_column;
using dbcompiler::test::make_for_bitpack_decimal64_column;
using dbcompiler::test::make_for_bitpack_int32_column;
using dbcompiler::test::make_int32_table;

/// Copies the int64 scalar in row 0 of `column` back to the host.
int64_t read_int64_scalar(dbcompiler::Column const* column, cuda::stream_ref stream)
{
  int64_t host_value = 0;
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    &host_value, column->data(), sizeof(int64_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return host_value;
}

/// Copies the signed 128-bit scalar in row 0 of `column` back to the host.
__int128 read_int128_scalar(dbcompiler::Column const* column, cuda::stream_ref stream)
{
  __int128 host_value = 0;
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    &host_value, column->data(), sizeof(__int128), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return host_value;
}

/// Copies the int32 scalar in row 0 of `column` back to the host.
int32_t read_int32_scalar(dbcompiler::Column const* column, cuda::stream_ref stream)
{
  int32_t host_value = 0;
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    &host_value, column->data(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return host_value;
}

// Host mirror of the MultiAggregate device state layout.
struct MultiAggState {
  int64_t sum;
  int32_t min;
  int32_t pad;
  int64_t count;
};

static_assert(sizeof(MultiAggState) == 24);

class ReduceTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    // Force the CUDA runtime to initialize the primary context so the driver API calls inside
    // LTOIRModule find a current context.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }

  static dbcompiler::ReduceCodeContainer make_sum_int32_code()
  {
    std::string const init_src    = R"(
extern "C" __device__ void aggregate_init(void* aggregate) {
  *static_cast<long long*>(aggregate) = 0;
}
)";
    std::string const update_src  = R"(
#include <dbcompiler/nvrtc/table.hpp>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  // No columns are staged here, so the value column is read from global memory at global_idx.
  auto const* col = static_cast<int const*>(slot_ptr(cols, 0u));
  // CUDA's atomicAdd has no signed-long-long overload, but unsigned long long add has
  // identical two's-complement bit semantics, so reinterpret the pointer/value.
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(static_cast<long long>(col[global_idx])));
}
)";
    std::string const merge_src   = R"(
extern "C" __device__ void aggregate_merge(void* dst, void const* src) {
  atomicAdd(static_cast<unsigned long long*>(dst),
            *static_cast<unsigned long long const*>(src));
}
)";
    std::string const extract_src = R"(
extern "C" __device__ void aggregate_extract(void const* state,
                                             void* const* output_cols) {
  static_cast<long long*>(output_cols[0u])[0] =
      *static_cast<long long const*>(state);
}
)";

    return dbcompiler::ReduceCodeContainer(
      dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
      dbcompiler::NvrtcSource{update_src, "aggregate_update.cu"},
      dbcompiler::NvrtcSource{merge_src, "aggregate_merge.cu"},
      dbcompiler::NvrtcSource{extract_src, "aggregate_extract.cu"});
  }

  /// Same SUM(INT32) -> INT64 aggregate as make_sum_int32_code, but constructed via the
  /// 5-arg NVRTC ctor with a caller-supplied filter predicate source. Used to verify the
  /// filtered code path end-to-end without involving the LLVM emitter.
  static dbcompiler::ReduceCodeContainer make_sum_int32_code_with_filter(
    std::string const& filter_src)
  {
    std::string const init_src    = R"(
extern "C" __device__ void aggregate_init(void* aggregate) {
  *static_cast<long long*>(aggregate) = 0;
}
)";
    std::string const update_src  = R"(
#include <dbcompiler/nvrtc/table.hpp>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  auto const* col = static_cast<int const*>(slot_ptr(cols, 0u));
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(static_cast<long long>(col[global_idx])));
}
)";
    std::string const merge_src   = R"(
extern "C" __device__ void aggregate_merge(void* dst, void const* src) {
  atomicAdd(static_cast<unsigned long long*>(dst),
            *static_cast<unsigned long long const*>(src));
}
)";
    std::string const extract_src = R"(
extern "C" __device__ void aggregate_extract(void const* state,
                                             void* const* output_cols) {
  static_cast<long long*>(output_cols[0u])[0] =
      *static_cast<long long const*>(state);
}
)";

    return dbcompiler::ReduceCodeContainer(
      dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
      dbcompiler::NvrtcSource{update_src, "aggregate_update.cu"},
      dbcompiler::NvrtcSource{merge_src, "aggregate_merge.cu"},
      dbcompiler::NvrtcSource{extract_src, "aggregate_extract.cu"},
      dbcompiler::NvrtcSource{filter_src, "filter_predicate.cu"});
  }

  static dbcompiler::ReduceCodeContainer make_multi_agg_code()
  {
    std::string const init_src    = R"(
struct AggState { long long sum; int min; int pad; long long count; };
extern "C" __device__ void aggregate_init(void* aggregate) {
  auto* s = static_cast<AggState*>(aggregate);
  s->sum = 0;
  s->min = 0x7FFFFFFF;
  s->pad = 0;
  s->count = 0;
}
)";
    std::string const update_src  = R"(
#include <dbcompiler/nvrtc/table.hpp>

using namespace dbcompiler;

struct AggState { long long sum; int min; int pad; long long count; };
extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  auto* s = static_cast<AggState*>(aggregate);
  auto const* col = static_cast<int const*>(slot_ptr(cols, 0u));
  int const v = col[global_idx];
  atomicAdd(reinterpret_cast<unsigned long long*>(&s->sum),
            static_cast<unsigned long long>(static_cast<long long>(v)));
  atomicMin(&s->min, v);
  atomicAdd(reinterpret_cast<unsigned long long*>(&s->count), 1ULL);
}
)";
    std::string const merge_src   = R"(
struct AggState { long long sum; int min; int pad; long long count; };
extern "C" __device__ void aggregate_merge(void* dst, void const* src) {
  auto* d = static_cast<AggState*>(dst);
  auto const* s = static_cast<AggState const*>(src);
  atomicAdd(reinterpret_cast<unsigned long long*>(&d->sum),
            static_cast<unsigned long long>(s->sum));
  atomicMin(&d->min, s->min);
  atomicAdd(reinterpret_cast<unsigned long long*>(&d->count),
            static_cast<unsigned long long>(s->count));
}
)";
    std::string const extract_src = R"(
struct AggState { long long sum; int min; int pad; long long count; };
extern "C" __device__ void aggregate_extract(void const* state,
                                             void* const* output_cols) {
  auto const* s = static_cast<AggState const*>(state);
  static_cast<long long*>(output_cols[0u])[0] = s->sum;
  static_cast<int*>(output_cols[1u])[0]       = s->min;
  static_cast<long long*>(output_cols[2u])[0] = s->count;
}
)";

    return dbcompiler::ReduceCodeContainer(
      dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
      dbcompiler::NvrtcSource{update_src, "aggregate_update.cu"},
      dbcompiler::NvrtcSource{merge_src, "aggregate_merge.cu"},
      dbcompiler::NvrtcSource{extract_src, "aggregate_extract.cu"});
  }
};

TEST_F(ReduceTest, SumInt32SingleChunk)
{
  constexpr dbcompiler::SizeType num_rows = 1000;
  auto code                               = make_sum_int32_code();
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, sizeof(int64_t), {dbcompiler::DataType{dbcompiler::DataType::INT64}}, stream(), mr());

  std::vector<int32_t> input_data(num_rows);
  std::iota(input_data.begin(), input_data.end(), 1);  // 1..num_rows

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(make_int32_table(input_data, stream()), dummy_output, stream(), mr());
  EXPECT_EQ(dummy_output, nullptr);

  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1u);
  ASSERT_EQ(result->num_columns(), 1);

  int64_t const expected = static_cast<int64_t>(num_rows) * (num_rows + 1) / 2;
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

/// End-to-end verification that the new filtered NVRTC ctor wires filter_predicate
/// through the accumulate kernel so predicate-false rows do not contribute. SUM(col)
/// over 1..100 is 5050 unfiltered; with the col%2==0 predicate it must be 2550
/// (2 + 4 + ... + 100). A wrong answer here means either the kernel's `if` guard is
/// not honored or the filter source did not link into the filtered accumulate kernel.
TEST_F(ReduceTest, SumInt32WithPredicateNvrtc)
{
  std::string const filter_src = R"(
#include <dbcompiler/nvrtc/table.hpp>

using namespace dbcompiler;

extern "C" __device__ unsigned int filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto const* col = static_cast<int const*>(slot_ptr(cols, 0u));
  return (col[global_idx] % 2) == 0;
}
)";
  auto code                    = make_sum_int32_code_with_filter(filter_src);
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, sizeof(int64_t), {dbcompiler::DataType{dbcompiler::DataType::INT64}}, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 100;
  std::vector<int32_t> input_data(num_rows);
  std::iota(input_data.begin(), input_data.end(), 1);  // 1..100

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(make_int32_table(input_data, stream()), dummy_output, stream(), mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  // 2 + 4 + ... + 100 = 2 * (1 + 2 + ... + 50) = 2550.
  constexpr int64_t expected = 2550;
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

/// End-to-end verification for the unfiltered libNVVM reduce constructor via the dedicated
/// emit_reduce API. Builds only the aggregate bitcode (no filter), feeds it into the 1-arg
/// NVVM ReduceCodeContainer ctor which binds the filter-free accumulate kernel, and confirms
/// SUM(col) over 1..100 includes every row.
TEST_F(ReduceTest, SumInt32NvvmUnfiltered)
{
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(nullptr, aggregates, {{col_for_agg->type()}});

  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 100;
  std::vector<int32_t> input_data(num_rows);
  std::iota(input_data.begin(), input_data.end(), 1);  // 1..100

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(make_int32_table(input_data, stream()), dummy_output, stream(), mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  constexpr int64_t expected = 5050;
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

TEST_F(ReduceTest, SumInt64NvvmUnfiltered)
{
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT64});
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(nullptr, aggregates, {{col_for_agg->type()}});
  ASSERT_EQ(bitcode.output_column_types.size(), 1u);
  EXPECT_EQ(bitcode.output_column_types[0], dbcompiler::DataType{dbcompiler::DataType::INT64});

  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  std::vector<int64_t> const input_data{int64_t{1} << 40, -(int64_t{1} << 39), int64_t{7}};
  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(
    dbcompiler::test::single_col_table(dbcompiler::test::make_int64_column(input_data, stream())),
    dummy_output,
    stream(),
    mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  int64_t const expected = std::accumulate(input_data.begin(), input_data.end(), int64_t{0});
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

/// SUM over a FOR-bitpacked INT32 column with no preload. Exercises the DualIndexAccess global
/// decode branch: the emitted aggregate_update reads packed words from buffer_ptr at global_idx and
/// reconstructs `min + delta`. A decode bug (wrong word stitch, mask, or min) changes the sum.
TEST_F(ReduceTest, SumInt32ForBitpackGlobalNvvm)
{
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(
    nullptr,
    aggregates,
    {{.type = col_for_agg->type(), .value_spec = dbcompiler::for_bitpack_spec()}});
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  // Values in [1000, 1000 + num_rows): a nonzero min so the FOR reference subtraction matters, and
  // a bounded delta range so the encoder picks a bit_width well under 32.
  constexpr dbcompiler::SizeType num_rows = 1000;
  std::vector<int32_t> input_data(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    input_data[row_idx] = 1000 + static_cast<int32_t>(row_idx);
  }

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(
    dbcompiler::test::single_col_table(make_for_bitpack_int32_column(input_data, stream(), mr())),
    dummy_output,
    stream(),
    mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  int64_t const expected = std::accumulate(input_data.begin(), input_data.end(), int64_t{0});
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

/// SUM over a FOR-bitpacked INT32 column that is also TMA-staged. Exercises the DualIndexAccess
/// preload decode branch: the value is decoded from the shared tile slice at local_idx. num_rows
/// spans several 1024-row tiles, so the later tiles have local_idx != global_idx -- a mis-staged
/// tile or a decode that used the wrong index would miss the host reference.
TEST_F(ReduceTest, SumInt32ForBitpackPreloadNvvm)
{
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(
    nullptr,
    aggregates,
    {{.type = col_for_agg->type(), .value_spec = dbcompiler::for_bitpack_spec()}},
    /*preload_columns=*/{0u});
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 4 * 1024 + 1;
  std::vector<int32_t> input_data(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    // Bounded, non-period-aligned delta range (997 is prime and != tile_rows) so a wrong tile or
    // index produces a different value than the host reference below.
    input_data[row_idx] = 1000 + static_cast<int32_t>(row_idx % 997);
  }

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(
    dbcompiler::test::single_col_table(make_for_bitpack_int32_column(input_data, stream(), mr())),
    dummy_output,
    stream(),
    mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  int64_t const expected = std::accumulate(input_data.begin(), input_data.end(), int64_t{0});
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

/// SUM over a FOR-bitpacked DECIMAL64 (i64) column read from global memory. The wide value range
/// forces a packed width (~51 bits) at which values at nonzero in-word offsets span three 32-bit
/// words -- exercising the i64 third-word decode path that the INT32 tests above never reach.
TEST_F(ReduceTest, SumDecimal64ForBitpackGlobalNvvm)
{
  constexpr int32_t scale = 2;
  auto const dec_type     = dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, scale);
  auto col_for_agg        = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(
    nullptr,
    aggregates,
    {{.type = col_for_agg->type(), .value_spec = dbcompiler::for_bitpack_spec()}});
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 2000;
  std::vector<int64_t> input_raw(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    // A wide, monotonic delta range forces a ~51-bit packed width (well above 32).
    input_raw[row_idx] = static_cast<int64_t>(row_idx) << 40;
  }

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(dbcompiler::test::single_col_table(
                   make_for_bitpack_decimal64_column(input_raw, scale, stream(), mr())),
                 dummy_output,
                 stream(),
                 mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  int64_t const expected = std::accumulate(input_raw.begin(), input_raw.end(), int64_t{0});
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

/// Same wide FOR-bitpacked DECIMAL64 SUM, but TMA-staged: the i64 three-word decode runs against
/// the shared tile slice at local_idx across several tile boundaries.
TEST_F(ReduceTest, SumDecimal64ForBitpackPreloadNvvm)
{
  constexpr int32_t scale = 2;
  auto const dec_type     = dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, scale);
  auto col_for_agg        = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(
    nullptr,
    aggregates,
    {{.type = col_for_agg->type(), .value_spec = dbcompiler::for_bitpack_spec()}},
    /*preload_columns=*/{0u});
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 4 * 1024 + 7;
  std::vector<int64_t> input_raw(num_rows);
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    // Bounded but wide delta range so the packed width stays above 32 without overflowing the i64
    // accumulator across all rows.
    input_raw[row_idx] = static_cast<int64_t>(row_idx % 2000) << 40;
  }

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(dbcompiler::test::single_col_table(
                   make_for_bitpack_decimal64_column(input_raw, scale, stream(), mr())),
                 dummy_output,
                 stream(),
                 mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  int64_t const expected = std::accumulate(input_raw.begin(), input_raw.end(), int64_t{0});
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

/// Builds a dictionary-encoded INT32 input and its expected SUM: a 613-entry dictionary (prime, so
/// no alignment with the 1024-row tile) and codes striding through it with a coprime step, so a
/// mis-decoded code or a wrong gather changes the sum.
struct DictSumInput {
  std::vector<int32_t> dict_values;
  std::vector<dbcompiler::SizeType> codes;
  int64_t expected_sum = 0;

  explicit DictSumInput(dbcompiler::SizeType num_rows) : codes(num_rows)
  {
    constexpr dbcompiler::SizeType dict_size = 613;
    dict_values.resize(dict_size);
    for (dbcompiler::SizeType entry_idx = 0; entry_idx < dict_size; ++entry_idx) {
      dict_values[entry_idx] = 100000 + 7 * static_cast<int32_t>(entry_idx);
    }
    for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      codes[row_idx] = (row_idx * 31) % dict_size;
      expected_sum += dict_values[codes[row_idx]];
    }
  }
};

/// SUM over a dictionary-encoded INT32 column whose FOR-bitpacked position list is read from
/// global memory (no preload). Exercises the DualIndexAccess position-list path: decode the i32
/// code at global_idx, then gather the value from the uncompressed dictionary data buffer.
TEST_F(ReduceTest, SumInt32DictForBitpackGlobalNvvm)
{
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(nullptr,
                                         aggregates,
                                         {{.type          = col_for_agg->type(),
                                           .has_pos_list  = true,
                                           .pos_list_spec = dbcompiler::for_bitpack_spec()}});
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 1000;
  DictSumInput const input{num_rows};

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(dbcompiler::test::single_col_table(make_dict_int32_column(
                   input.dict_values, input.codes, /*bitpack_codes=*/true, stream(), mr())),
                 dummy_output,
                 stream(),
                 mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), input.expected_sum);
}

/// SUM over a dictionary-encoded INT32 column whose FOR-bitpacked position list is TMA-staged: the
/// position-list slot (not the data slot) is bulk-copied per tile, the code is decoded from the
/// shared slice at local_idx, and the value is gathered from global memory. num_rows spans several
/// 1024-row tiles, so a mis-staged slot or a decode at the wrong index misses the host reference.
TEST_F(ReduceTest, SumInt32DictForBitpackPreloadNvvm)
{
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(nullptr,
                                         aggregates,
                                         {{.type          = col_for_agg->type(),
                                           .has_pos_list  = true,
                                           .pos_list_spec = dbcompiler::for_bitpack_spec()}},
                                         /*preload_columns=*/{0u});
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 4 * 1024 + 3;
  DictSumInput const input{num_rows};

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(dbcompiler::test::single_col_table(make_dict_int32_column(
                   input.dict_values, input.codes, /*bitpack_codes=*/true, stream(), mr())),
                 dummy_output,
                 stream(),
                 mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), input.expected_sum);
}

/// SUM over a dictionary-encoded INT32 column whose dense (uncompressed) position list is
/// TMA-staged: the staged slice holds plain u32 codes read at local_idx, with no bitpack decode.
TEST_F(ReduceTest, SumInt32DictDensePreloadNvvm)
{
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(nullptr,
                                         aggregates,
                                         {{.type = col_for_agg->type(), .has_pos_list = true}},
                                         /*preload_columns=*/{0u});
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 4 * 1024 + 3;
  DictSumInput const input{num_rows};

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(dbcompiler::test::single_col_table(make_dict_int32_column(
                   input.dict_values, input.codes, /*bitpack_codes=*/false, stream(), mr())),
                 dummy_output,
                 stream(),
                 mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), input.expected_sum);
}

/// End-to-end verification of the full LLVM emit -> libNVVM -> filtered reduce path.
/// Constructs a predicate (col0 > 50) and a SUM(col0) aggregate as ASTs, runs them
/// through emit_reduce to produce two NvvmSource bitcodes,
/// feeds them into the new 2-arg NVVM ReduceCodeContainer ctor, and runs the operator
/// over 1..100. Expected SUM = 51 + 52 + ... + 100 = 3775. A wrong answer surfaces
/// either the emitted aggregate IR (init/update/merge/extract), the emitted filter IR,
/// or the kernel's filter_predicate gate.
TEST_F(ReduceTest, SumInt32WithPredicateNvvm)
{
  // Predicate AST: col0 > 50.
  auto col_for_pred = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto threshold = std::make_shared<dbcompiler::LiteralExpression>(50);
  dbcompiler::BinaryExpression predicate{
    dbcompiler::BinaryOperator::GREATER, col_for_pred, threshold};

  // Aggregate AST: SUM(col0). A bare ColumnRefExpression on the same column drives the per-row
  // contribution that aggregate_update is built around.
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  // Emit aggregate + filter bitcodes, then plumb them into the filtered NVVM ctor. The
  // emitter reports the SUM-output rule via output_column_types so the test no longer
  // mirrors it manually (SUM(INT32) -> INT64 here).
  auto bitcode = dbcompiler::emit_reduce(&predicate, aggregates, {{col_for_agg->type()}});
  ASSERT_EQ(bitcode.output_column_types.size(), 1u);
  EXPECT_EQ(bitcode.output_column_types[0], dbcompiler::DataType{dbcompiler::DataType::INT64});

  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source),
                                       std::move(bitcode.filter_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  constexpr dbcompiler::SizeType num_rows = 100;
  std::vector<int32_t> input_data(num_rows);
  std::iota(input_data.begin(), input_data.end(), 1);  // 1..100

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(make_int32_table(input_data, stream()), dummy_output, stream(), mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  // 51 + 52 + ... + 100 = 5050 - 1275 = 3775.
  constexpr int64_t expected = 3775;
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

/// DECIMAL64 SUM end-to-end. Predicate filters by a decimal threshold; the aggregate
/// computes SUM of a DECIMAL64(scale=2) column. The emitter preserves the operand
/// scale (SUM(DECIMAL64(s)) -> DECIMAL64(s)) and reports it via output_column_types.
/// IR storage stays i64 for both the INT32->INT64 and the DECIMAL64->DECIMAL64 path,
/// so the same atomicrmw add inside aggregate_update covers both.
TEST_F(ReduceTest, SumDecimal64WithPredicateNvvm)
{
  constexpr int32_t scale = 2;
  auto const dec_type     = dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, scale);

  // Predicate AST: col0 > 2.50 (raw 250 at scale 2).
  auto col_for_pred = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  auto threshold    = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(/*raw=*/250, scale));
  dbcompiler::BinaryExpression predicate{
    dbcompiler::BinaryOperator::GREATER, col_for_pred, threshold};

  // Aggregate AST: SUM(col0). The output type must come back as DECIMAL64(s=2).
  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM}};

  auto bitcode = dbcompiler::emit_reduce(&predicate, aggregates, {{col_for_agg->type()}});
  ASSERT_EQ(bitcode.output_column_types.size(), 1u);
  EXPECT_EQ(bitcode.output_column_types[0], dec_type);

  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source),
                                       std::move(bitcode.filter_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  // Five rows: 1.00, 2.00, 3.00, 4.00, 5.00 (raw 100, 200, 300, 400, 500). Predicate
  // keeps the last three (> 2.50). Expected SUM = 3.00 + 4.00 + 5.00 = 12.00 -> raw 1200.
  std::vector<int64_t> const input_raw = {100, 200, 300, 400, 500};
  std::size_t const bytes              = input_raw.size() * sizeof(int64_t);
  auto input_buffer = std::make_unique<rmm::device_buffer>(input_raw.data(), bytes, stream());
  stream().sync();
  std::vector<std::unique_ptr<dbcompiler::Column>> input_columns;
  input_columns.push_back(
    std::make_unique<dbcompiler::Column>(dec_type,
                                         static_cast<dbcompiler::SizeType>(input_raw.size()),
                                         dbcompiler::Buffer{std::move(input_buffer)}));
  auto input_table = std::make_unique<dbcompiler::Table>(
    static_cast<dbcompiler::SizeType>(input_raw.size()), std::move(input_columns));

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(std::move(input_table), dummy_output, stream(), mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  // read_int64_scalar reads 8 bytes; DECIMAL64 storage is int64 so we get the raw value.
  constexpr int64_t expected_raw = 1200;
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected_raw);
}

/// Multi-aggregate emitted path: SUM(col), AVG(col), and COUNT(*) over a filtered DECIMAL64
/// column. The layout builder deduplicates the three aggregates onto two partial slots (SUM and
/// AVG share the sum-of-col partial; AVG and COUNT share the count partial), so a wrong layout,
/// update, merge, or output-to-partial mapping changes at least one of the three outputs.
TEST_F(ReduceTest, MultiAggregateNvvm)
{
  constexpr int32_t scale = 2;
  auto const dec_type     = dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, scale);

  // Predicate AST: col0 > 2.50 (raw 250 at scale 2).
  auto col_for_pred = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  auto threshold    = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(/*raw=*/250, scale));
  dbcompiler::BinaryExpression predicate{
    dbcompiler::BinaryOperator::GREATER, col_for_pred, threshold};

  // Distinct ColumnRefExpression objects naming the same column, so the SUM/AVG partial sharing
  // relies on expression equivalence rather than pointer identity.
  auto col_for_sum = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  auto col_for_avg = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_sum, dbcompiler::AggregationNode::AggregateFunction::SUM},
    {col_for_avg, dbcompiler::AggregationNode::AggregateFunction::AVG},
    {nullptr, dbcompiler::AggregationNode::AggregateFunction::COUNT}};

  auto bitcode = dbcompiler::emit_reduce(&predicate, aggregates, {{dec_type}});
  EXPECT_EQ(bitcode.state_size, 16);  // one shared sum partial + one shared count partial
  ASSERT_EQ(bitcode.output_column_types.size(), 3u);
  EXPECT_EQ(bitcode.output_column_types[0], dec_type);
  EXPECT_EQ(bitcode.output_column_types[1], dec_type);
  EXPECT_EQ(bitcode.output_column_types[2], dbcompiler::DataType{dbcompiler::DataType::INT64});

  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source),
                                       std::move(bitcode.filter_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  // Rows 1.00 .. 5.00; the predicate keeps 3.00, 4.00, 5.00. Expected SUM raw 1200, AVG raw 400,
  // COUNT 3.
  std::vector<int64_t> const input_raw = {100, 200, 300, 400, 500};
  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(dbcompiler::test::single_col_table(
                   dbcompiler::test::make_decimal64_column(input_raw, scale, stream())),
                 dummy_output,
                 stream(),
                 mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();
  ASSERT_EQ(result->num_columns(), 3);

  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), int64_t{1200});
  EXPECT_EQ(read_int64_scalar(result->column(1), stream()), int64_t{400});
  EXPECT_EQ(read_int64_scalar(result->column(2), stream()), int64_t{3});
}

/// A filter that matches no rows must extract every aggregate's zero state. In particular AVG's
/// extract divides by a guarded divisor, so the zero count yields 0 rather than the undefined
/// behavior of an integer division by zero.
TEST_F(ReduceTest, MultiAggregateZeroMatchingRowsNvvm)
{
  constexpr int32_t scale = 2;
  auto const dec_type     = dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, scale);

  // Predicate AST: col0 > 100.00 (raw 10000), above every input row.
  auto col_for_pred = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  auto threshold    = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(/*raw=*/10000, scale));
  dbcompiler::BinaryExpression predicate{
    dbcompiler::BinaryOperator::GREATER, col_for_pred, threshold};

  auto col_for_agg = std::make_shared<dbcompiler::ColumnRefExpression>(0u, dec_type);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::SUM},
    {col_for_agg, dbcompiler::AggregationNode::AggregateFunction::AVG},
    {nullptr, dbcompiler::AggregationNode::AggregateFunction::COUNT}};

  auto bitcode = dbcompiler::emit_reduce(&predicate, aggregates, {{dec_type}});
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source),
                                       std::move(bitcode.filter_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  std::vector<int64_t> const input_raw = {100, 200, 300, 400, 500};
  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(dbcompiler::test::single_col_table(
                   dbcompiler::test::make_decimal64_column(input_raw, scale, stream())),
                 dummy_output,
                 stream(),
                 mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), int64_t{0});
  EXPECT_EQ(read_int64_scalar(result->column(1), stream()), int64_t{0});
  EXPECT_EQ(read_int64_scalar(result->column(2), stream()), int64_t{0});
}

TEST_F(ReduceTest, DecimalExtremaNvvmAcrossChunks)
{
  constexpr int32_t scale = 4;
  dbcompiler::DataType const decimal_type{dbcompiler::DataType::DECIMAL64, scale};
  auto revenue = std::make_shared<dbcompiler::ColumnRefExpression>(0u, decimal_type);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {revenue, dbcompiler::AggregationNode::AggregateFunction::MIN},
    {revenue, dbcompiler::AggregationNode::AggregateFunction::MAX}};

  dbcompiler::ReduceBitcode bitcode =
    dbcompiler::emit_reduce(nullptr, aggregates, {{decimal_type}});
  ASSERT_EQ(bitcode.output_column_types.size(), 2u);
  EXPECT_EQ(bitcode.output_column_types[0], decimal_type);
  EXPECT_EQ(bitcode.output_column_types[1], decimal_type);

  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  std::vector<std::vector<int64_t>> const chunks{{-9000, -3000}, {-12000, -7000}, {-420, -4200}};
  std::unique_ptr<dbcompiler::Table> unused_output;
  for (std::vector<int64_t> const& chunk : chunks) {
    reduce.execute(dbcompiler::test::single_col_table(
                     dbcompiler::test::make_decimal64_column(chunk, scale, stream())),
                   unused_output,
                   stream(),
                   mr());
  }
  reduce.finalize(stream(), mr());
  std::unique_ptr<dbcompiler::Table> result = reduce.release_result();

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1u);
  EXPECT_EQ(result->column(0)->type(), decimal_type);
  EXPECT_EQ(result->column(1)->type(), decimal_type);
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), int64_t{-12000});
  EXPECT_EQ(read_int64_scalar(result->column(1), stream()), int64_t{-420});
}

TEST_F(ReduceTest, Decimal128ExtremaNvvmAcrossChunks)
{
  // Raising the scale by 18 places moves every nonzero value beyond 64 bits, and the mixed signs
  // put the answers in different high words. The comparison must therefore use both words.
  constexpr int32_t wide_scale = 18;
  dbcompiler::DataType const narrow_type{dbcompiler::DataType::DECIMAL64, /*scale=*/0};
  dbcompiler::DataType const wide_type{dbcompiler::DataType::DECIMAL128, wide_scale};
  auto revenue      = std::make_shared<dbcompiler::ColumnRefExpression>(0u, narrow_type);
  auto wide_revenue = std::make_shared<dbcompiler::CastExpression>(revenue, wide_type);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {wide_revenue, dbcompiler::AggregationNode::AggregateFunction::MIN},
    {wide_revenue, dbcompiler::AggregationNode::AggregateFunction::MAX}};

  dbcompiler::ReduceBitcode bitcode = dbcompiler::emit_reduce(nullptr, aggregates, {{narrow_type}});
  ASSERT_EQ(bitcode.output_column_types.size(), 2u);
  EXPECT_EQ(bitcode.output_column_types[0], wide_type);
  EXPECT_EQ(bitcode.output_column_types[1], wide_type);

  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  std::vector<std::vector<int64_t>> const chunks{{-9000, 3000}, {-12000, 7000}, {420, -4200}};
  std::unique_ptr<dbcompiler::Table> unused_output;
  for (std::vector<int64_t> const& chunk : chunks) {
    reduce.execute(dbcompiler::test::single_col_table(
                     dbcompiler::test::make_decimal64_column(chunk, 0, stream())),
                   unused_output,
                   stream(),
                   mr());
  }
  reduce.finalize(stream(), mr());
  std::unique_ptr<dbcompiler::Table> result = reduce.release_result();

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1u);
  constexpr __int128 scale_factor = 1'000'000'000'000'000'000;
  EXPECT_EQ(read_int128_scalar(result->column(0), stream()), -12000 * scale_factor);
  EXPECT_EQ(read_int128_scalar(result->column(1), stream()), 7000 * scale_factor);
}

TEST_F(ReduceTest, Decimal128ExtremaStayAlignedBehindAnotherAggregate)
{
  // A 128-bit extremum must start on a 16-byte boundary. COUNT(*) is asked for first and would
  // push the minimum onto an odd slot, and the five slots would put every second per-thread state
  // on an odd slot as well. The layout moves both extrema to the front and pads the state to six
  // slots. A value that ended up misaligned would fail the kernel with a misaligned-address error.
  constexpr int32_t wide_scale = 18;
  dbcompiler::DataType const narrow_type{dbcompiler::DataType::DECIMAL64, /*scale=*/0};
  dbcompiler::DataType const wide_type{dbcompiler::DataType::DECIMAL128, wide_scale};
  auto revenue      = std::make_shared<dbcompiler::ColumnRefExpression>(0u, narrow_type);
  auto wide_revenue = std::make_shared<dbcompiler::CastExpression>(revenue, wide_type);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {nullptr, dbcompiler::AggregationNode::AggregateFunction::COUNT},
    {wide_revenue, dbcompiler::AggregationNode::AggregateFunction::MIN},
    {wide_revenue, dbcompiler::AggregationNode::AggregateFunction::MAX}};

  dbcompiler::ReduceBitcode bitcode = dbcompiler::emit_reduce(nullptr, aggregates, {{narrow_type}});
  ASSERT_EQ(bitcode.state_size, static_cast<dbcompiler::SizeType>(6 * sizeof(int64_t)));

  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  // Enough rows that every thread of a block folds some into its own state.
  constexpr int64_t rows_per_chunk = 5000;
  int64_t num_rows                 = 0;
  int64_t smallest                 = std::numeric_limits<int64_t>::max();
  int64_t largest                  = std::numeric_limits<int64_t>::min();
  std::unique_ptr<dbcompiler::Table> unused_output;
  for (int64_t chunk_idx = 0; chunk_idx < 3; ++chunk_idx) {
    std::vector<int64_t> chunk(rows_per_chunk);
    for (int64_t row_idx = 0; row_idx < rows_per_chunk; ++row_idx) {
      // Spread the values over both signs without sorting them.
      int64_t const value = (row_idx * 7919 + chunk_idx * 104729) % 20011 - 10005;
      chunk[row_idx]      = value;
      smallest            = std::min(smallest, value);
      largest             = std::max(largest, value);
    }
    num_rows += rows_per_chunk;
    reduce.execute(dbcompiler::test::single_col_table(
                     dbcompiler::test::make_decimal64_column(chunk, 0, stream())),
                   unused_output,
                   stream(),
                   mr());
  }
  reduce.finalize(stream(), mr());
  std::unique_ptr<dbcompiler::Table> result = reduce.release_result();

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1u);
  constexpr __int128 scale_factor = 1'000'000'000'000'000'000;
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), num_rows);
  EXPECT_EQ(read_int128_scalar(result->column(1), stream()), smallest * scale_factor);
  EXPECT_EQ(read_int128_scalar(result->column(2), stream()), largest * scale_factor);
}

TEST_F(ReduceTest, SumInt32MultiChunk)
{
  auto code = make_sum_int32_code();
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, sizeof(int64_t), {dbcompiler::DataType{dbcompiler::DataType::INT64}}, stream(), mr());

  std::vector<std::vector<int32_t>> chunks = {
    {1, 2, 3, 4, 5},
    {10, 20, 30},
    {100, 200, 300, 400},
  };

  int64_t expected = 0;
  for (auto const& chunk : chunks) {
    expected += std::accumulate(chunk.begin(), chunk.end(), int64_t{0});
    std::unique_ptr<dbcompiler::Table> dummy_output;
    reduce.execute(make_int32_table(chunk, stream()), dummy_output, stream(), mr());
  }

  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected);
}

TEST_F(ReduceTest, MultiAggregate)
{
  auto code = make_multi_agg_code();
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(&code,
                                    sizeof(MultiAggState),
                                    {dbcompiler::DataType{dbcompiler::DataType::INT64},
                                     dbcompiler::DataType{dbcompiler::DataType::INT32},
                                     dbcompiler::DataType{dbcompiler::DataType::INT64}},
                                    stream(),
                                    mr());

  constexpr dbcompiler::SizeType num_rows = 5000;
  std::vector<int32_t> input_data(num_rows);
  // Mix positive and negative so min is non-trivial.
  for (dbcompiler::SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    input_data[row_idx] = static_cast<int32_t>(row_idx) - 1234;
  }

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(make_int32_table(input_data, stream()), dummy_output, stream(), mr());
  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();

  int64_t const expected_sum   = std::accumulate(input_data.begin(), input_data.end(), int64_t{0});
  int32_t const expected_min   = *std::min_element(input_data.begin(), input_data.end());
  int64_t const expected_count = num_rows;

  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), expected_sum);
  EXPECT_EQ(read_int32_scalar(result->column(1), stream()), expected_min);
  EXPECT_EQ(read_int64_scalar(result->column(2), stream()), expected_count);
}

TEST_F(ReduceTest, EmptyChunks)
{
  auto code = make_sum_int32_code();
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, sizeof(int64_t), {dbcompiler::DataType{dbcompiler::DataType::INT64}}, stream(), mr());

  // Three zero-row inputs.
  for (int i = 0; i < 3; ++i) {
    std::unique_ptr<dbcompiler::Table> dummy_output;
    reduce.execute(make_int32_table({}, stream()), dummy_output, stream(), mr());
  }

  // Also exercise the nullptr-input path.
  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(nullptr, dummy_output, stream(), mr());
  EXPECT_EQ(dummy_output, nullptr);

  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), int64_t{0});
}

TEST_F(ReduceTest, ParallelExecute)
{
  auto code = make_sum_int32_code();
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, sizeof(int64_t), {dbcompiler::DataType{dbcompiler::DataType::INT64}}, stream(), mr());
  // Ensure the construction-time init kernel is done before threads start launching their own
  // streams.
  stream().sync();

  constexpr int num_threads             = 4;
  constexpr dbcompiler::SizeType chunk  = 5000;
  constexpr int64_t expected_per_thread = static_cast<int64_t>(chunk) * (chunk - 1) / 2;

  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
    threads.emplace_back([&, thread_idx] {
      rmm::cuda_stream local_stream;
      std::vector<int32_t> data(chunk);
      std::iota(data.begin(), data.end(), 0);  // 0..chunk-1
      (void)thread_idx;
      std::unique_ptr<dbcompiler::Table> dummy_output;
      reduce.execute(make_int32_table(data, cuda::stream_ref{local_stream}),
                     dummy_output,
                     cuda::stream_ref{local_stream},
                     this->mr());
      local_stream.synchronize();
    });
  }
  for (auto& t : threads) {
    t.join();
  }

  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()),
            static_cast<int64_t>(num_threads) * expected_per_thread);
}

TEST_F(ReduceTest, LargeStateSizeRejected)
{
  auto code = make_sum_int32_code();
  dbcompiler::test::compile(code);
  // 1024 bytes exceeds the per-thread private-state cap (reduce_internal::max_private_state_bytes).
  constexpr dbcompiler::SizeType too_large = 1024;
  EXPECT_THROW(
    dbcompiler::ReduceOperator(
      &code, too_large, {dbcompiler::DataType{dbcompiler::DataType::INT64}}, stream(), mr()),
    dbcompiler::LogicError);
}

TEST_F(ReduceTest, FinalizeIsSingleUse)
{
  auto code = make_sum_int32_code();
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, sizeof(int64_t), {dbcompiler::DataType{dbcompiler::DataType::INT64}}, stream(), mr());

  std::unique_ptr<dbcompiler::Table> dummy_output;
  reduce.execute(make_int32_table({1, 2, 3}, stream()), dummy_output, stream(), mr());

  reduce.finalize(stream(), mr());
  auto result = reduce.release_result();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), int64_t{6});

  // After finalize() the operator is dead: any further execute() or finalize() must throw.
  EXPECT_THROW(reduce.finalize(stream(), mr()), dbcompiler::LogicError);
  EXPECT_THROW(reduce.execute(make_int32_table({4, 5}, stream()), dummy_output, stream(), mr()),
               dbcompiler::LogicError);
}

TEST_F(ReduceTest, CountNullablePositionedColumn)
{
  dbcompiler::DataType const nullable_int32{dbcompiler::DataType::INT32, /*nullable=*/true};
  auto column = dbcompiler::test::make_int32_column_with_validity(
    {10, dbcompiler::int32_null_sentinel, 30, dbcompiler::int32_null_sentinel},
    {1, 0, 1, 0},
    stream());
  column->reindex(dbcompiler::test::make_pos_list({3, 2, 1, 0}, stream(), mr()));
  std::unique_ptr<dbcompiler::Table> input = dbcompiler::test::single_col_table(std::move(column));

  auto count_column = std::make_shared<dbcompiler::ColumnRefExpression>(0u, nullable_int32);
  std::vector<dbcompiler::AggregationNode::Aggregate> const aggregates{
    {nullptr, dbcompiler::AggregationNode::AggregateFunction::COUNT},
    {count_column, dbcompiler::AggregationNode::AggregateFunction::COUNT}};
  dbcompiler::ReduceBitcode bitcode =
    dbcompiler::emit_reduce(nullptr, aggregates, input->column_descriptors());
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source)};
  dbcompiler::test::compile(code);
  dbcompiler::ReduceOperator reduce(
    &code, bitcode.state_size, bitcode.output_column_types, stream(), mr());

  std::unique_ptr<dbcompiler::Table> ignored;
  reduce.execute(std::move(input), ignored, stream(), mr());
  reduce.finalize(stream(), mr());
  std::unique_ptr<dbcompiler::Table> result = reduce.release_result();

  EXPECT_EQ(read_int64_scalar(result->column(0), stream()), 4);
  EXPECT_EQ(read_int64_scalar(result->column(1), stream()), 2);
}

}  // namespace
