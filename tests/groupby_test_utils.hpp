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

#pragma once

#include "test_utils.hpp"

#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/table/table.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dbcompiler::test::groupby {

struct GroupResult {
  int32_t key;
  int64_t sum;
  int64_t count;
};

struct StringGroupResult {
  std::string key;
  int64_t sum;
  int64_t count;
};

inline std::string const int32_hasher_source = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto const* keys = static_cast<int const*>(column_data(cols->buffer_ptr, 0));
  return xxhash32(static_cast<unsigned int>(keys[global_idx]), 0u);
}
)";

inline std::string const int32_comparator_source = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  auto const* lhs_keys = static_cast<int const*>(column_data(lhs_cols->buffer_ptr, 0));
  auto const* rhs_keys = static_cast<int const*>(column_data(rhs_cols->buffer_ptr, 0));
  return lhs_keys[lhs_global_idx] == rhs_keys[rhs_global_idx];
}
)";

// Common preamble prepended to every aggregate fragment: the table-access helpers plus the
// AggState layout shared by aggregate_init, aggregate_update, and aggregate_extract.
inline std::string const agg_preamble_source = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

struct AggState {
  long long sum;
  long long count;
};
)";

inline std::string const init_source = agg_preamble_source + R"(
extern "C" __device__ void aggregate_init(void* state) {
  auto* agg = static_cast<AggState*>(state);
  agg->sum = 0;
  agg->count = 0;
}
)";

inline std::string const raw_update_source = agg_preamble_source + R"(
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto* agg = static_cast<AggState*>(state);
  auto const* values = static_cast<long long const*>(column_data(cols->buffer_ptr, 1));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->sum),
            static_cast<unsigned long long>(values[global_idx]));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->count), 1ULL);
}
)";

inline std::string const partial_update_source = agg_preamble_source + R"(
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto* agg = static_cast<AggState*>(state);
  auto const* sums = static_cast<long long const*>(column_data(cols->buffer_ptr, 1));
  auto const* counts = static_cast<long long const*>(column_data(cols->buffer_ptr, 2));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->sum),
            static_cast<unsigned long long>(sums[global_idx]));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->count),
            static_cast<unsigned long long>(counts[global_idx]));
}
)";

inline std::string const extract_source = agg_preamble_source + R"(
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  static_cast<int*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<int const*>(column_data(input_cols->buffer_ptr, 0))[input_global_idx];
  auto const* agg = static_cast<AggState const*>(state);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] = agg->sum;
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] = agg->count;
}
)";

inline std::string const even_key_filter_source = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto const* keys = static_cast<int const*>(column_data(cols->buffer_ptr, 0));
  return (keys[global_idx] % 2) == 0;
}
)";

inline std::string string_key_hasher_source(SizeType source_col_idx)
{
  return R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  constexpr unsigned int source_col_idx = )" +
         std::to_string(source_col_idx) + R"(;
  auto const* views =
    static_cast<unsigned long long const*>(column_data(cols->buffer_ptr, source_col_idx));
  return fnv1a_string(
    views[global_idx], column_varlen(cols->buffer_ptr, source_col_idx), 2166136261u);
}
)";
}

inline std::string string_key_comparator_source(SizeType source_col_idx)
{
  return R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  constexpr unsigned int source_col_idx = )" +
         std::to_string(source_col_idx) + R"(;
  return string_column_equal(lhs_cols->buffer_ptr,
                             source_col_idx,
                             lhs_global_idx,
                             rhs_cols->buffer_ptr,
                             source_col_idx,
                             rhs_global_idx);
}
)";
}

inline std::string const mapped_string_raw_update_source = agg_preamble_source + R"(
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto* agg = static_cast<AggState*>(state);
  auto const* values = static_cast<long long const*>(column_data(cols->buffer_ptr, 2));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->sum),
            static_cast<unsigned long long>(values[global_idx]));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->count), 1ULL);
}
)";

inline std::string mapped_string_local_extract_source(SizeType source_col_idx)
{
  return agg_preamble_source + R"(
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  constexpr unsigned int source_col_idx = )" +
         std::to_string(source_col_idx) + R"(;
  auto const* input_views =
    static_cast<unsigned long long const*>(column_data(input_cols->buffer_ptr, source_col_idx));
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    input_views[input_global_idx];
  auto const* agg = static_cast<AggState const*>(state);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] = agg->sum;
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] = agg->count;
}
)";
}

inline std::string const string_global_extract_source = agg_preamble_source + R"(
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  auto const* agg = static_cast<AggState const*>(state);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] = agg->sum;
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] = agg->count;
}
)";

inline constexpr SizeType agg_state_size = 16;

inline std::vector<SizeType> key_input_column_indices() { return {0}; }

inline std::vector<DataType> key_types() { return {DataType{DataType::INT32}}; }

inline std::vector<SizeType> mapped_string_key_input_column_indices() { return {1}; }

inline std::vector<SizeType> string_key_input_column_indices() { return {0}; }

inline std::vector<DataType> string_key_types() { return {DataType{DataType::STRING}}; }

inline std::vector<DataType> output_agg_types()
{ return {DataType{DataType::INT64}, DataType{DataType::INT64}}; }

inline std::unique_ptr<Table> make_key_value_table(std::vector<int32_t> const& keys,
                                                   std::vector<int64_t> const& values,
                                                   rmm::cuda_stream_view stream)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(keys, stream));
  columns.push_back(make_int64_column(values, stream));
  return std::make_unique<Table>(static_cast<SizeType>(keys.size()), std::move(columns));
}

inline std::unique_ptr<Table> make_mapped_string_value_table(std::vector<std::string> const& keys,
                                                             std::vector<int64_t> const& values,
                                                             rmm::cuda_stream_view stream,
                                                             rmm::device_async_resource_ref mr)
{
  std::vector<int32_t> filler(keys.size(), 7);
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(filler, stream));
  columns.push_back(make_string_column(keys, stream, mr));
  columns.push_back(make_int64_column(values, stream));
  return std::make_unique<Table>(static_cast<SizeType>(keys.size()), std::move(columns));
}

inline std::vector<GroupResult> read_results(Table const& table, rmm::cuda_stream_view stream)
{
  std::vector<int32_t> keys   = read_column<int32_t>(table.column(0), table.num_rows(), stream);
  std::vector<int64_t> sums   = read_column<int64_t>(table.column(1), table.num_rows(), stream);
  std::vector<int64_t> counts = read_column<int64_t>(table.column(2), table.num_rows(), stream);

  std::vector<GroupResult> results(table.num_rows());
  for (SizeType row_idx = 0; row_idx < table.num_rows(); ++row_idx) {
    results[row_idx] = {keys[row_idx], sums[row_idx], counts[row_idx]};
  }
  std::sort(results.begin(), results.end(), [](GroupResult const& lhs, GroupResult const& rhs) {
    return lhs.key < rhs.key;
  });
  return results;
}

inline std::vector<std::string> read_string_column(Column const* column,
                                                   SizeType num_rows,
                                                   rmm::cuda_stream_view stream,
                                                   rmm::device_async_resource_ref mr)
{
  auto buffers = convert_string_column_to_offsets<int32_t>(
    static_cast<unsigned long long const*>(column->data()),
    static_cast<char const*>(column->varlen()),
    num_rows,
    stream,
    mr);

  std::vector<int32_t> offsets(static_cast<std::size_t>(num_rows) + 1);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(offsets.data(),
                                      buffers.offsets->data(),
                                      offsets.size() * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));

  std::vector<char> chars(buffers.total_chars);
  if (!chars.empty()) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      chars.data(), buffers.chars->data(), chars.size(), cudaMemcpyDeviceToHost, stream.value()));
  }
  stream.synchronize();

  std::vector<std::string> result(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    int32_t const length = offsets[row_idx + 1] - offsets[row_idx];
    if (length > 0) { result[row_idx] = std::string(chars.data() + offsets[row_idx], length); }
  }
  return result;
}

inline std::vector<StringGroupResult> read_string_results(Table const& table,
                                                          rmm::cuda_stream_view stream,
                                                          rmm::device_async_resource_ref mr)
{
  std::vector<std::string> keys = read_string_column(table.column(0), table.num_rows(), stream, mr);
  std::vector<int64_t> sums     = read_column<int64_t>(table.column(1), table.num_rows(), stream);
  std::vector<int64_t> counts   = read_column<int64_t>(table.column(2), table.num_rows(), stream);

  std::vector<StringGroupResult> results(table.num_rows());
  for (SizeType row_idx = 0; row_idx < table.num_rows(); ++row_idx) {
    results[row_idx] = {keys[row_idx], sums[row_idx], counts[row_idx]};
  }
  std::sort(
    results.begin(), results.end(), [](StringGroupResult const& lhs, StringGroupResult const& rhs) {
      return lhs.key < rhs.key;
    });
  return results;
}

inline LocalGroupbyCodeContainer make_local_code(bool use_preagg = false)
{
  return LocalGroupbyCodeContainer{NvrtcSource{int32_hasher_source, "row_hash.cu"},
                                   NvrtcSource{int32_comparator_source, "row_equal.cu"},
                                   NvrtcSource{init_source, "aggregate_init.cu"},
                                   NvrtcSource{raw_update_source, "aggregate_update.cu"},
                                   NvrtcSource{extract_source, "aggregate_extract.cu"},
                                   use_preagg};
}

inline LocalGroupbyCodeContainer make_mapped_string_local_code(bool use_preagg = false)
{
  constexpr SizeType source_col_idx = 1;
  return LocalGroupbyCodeContainer{
    NvrtcSource{string_key_hasher_source(source_col_idx), "row_hash.cu"},
    NvrtcSource{string_key_comparator_source(source_col_idx), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{mapped_string_raw_update_source, "aggregate_update.cu"},
    NvrtcSource{mapped_string_local_extract_source(source_col_idx), "aggregate_extract.cu"},
    use_preagg};
}

inline LocalGroupbyCodeContainer make_filtered_local_code(bool use_preagg = false)
{
  return LocalGroupbyCodeContainer{NvrtcSource{int32_hasher_source, "row_hash.cu"},
                                   NvrtcSource{int32_comparator_source, "row_equal.cu"},
                                   NvrtcSource{init_source, "aggregate_init.cu"},
                                   NvrtcSource{raw_update_source, "aggregate_update.cu"},
                                   NvrtcSource{extract_source, "aggregate_extract.cu"},
                                   NvrtcSource{even_key_filter_source, "filter_predicate.cu"},
                                   use_preagg};
}

inline GlobalGroupbyCodeContainer make_mapped_string_global_raw_code()
{
  constexpr SizeType source_col_idx = 1;
  return GlobalGroupbyCodeContainer{
    NvrtcSource{string_key_hasher_source(source_col_idx), "row_hash.cu"},
    NvrtcSource{string_key_comparator_source(source_col_idx), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{mapped_string_raw_update_source, "aggregate_update.cu"},
    NvrtcSource{string_global_extract_source, "aggregate_extract.cu"}};
}

inline GlobalGroupbyCodeContainer make_string_global_partial_code()
{
  constexpr SizeType source_col_idx = 0;
  return GlobalGroupbyCodeContainer{
    NvrtcSource{string_key_hasher_source(source_col_idx), "row_hash.cu"},
    NvrtcSource{string_key_comparator_source(source_col_idx), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{partial_update_source, "aggregate_update.cu"},
    NvrtcSource{string_global_extract_source, "aggregate_extract.cu"}};
}

inline GlobalGroupbyCodeContainer make_global_raw_code()
{
  return GlobalGroupbyCodeContainer{NvrtcSource{int32_hasher_source, "row_hash.cu"},
                                    NvrtcSource{int32_comparator_source, "row_equal.cu"},
                                    NvrtcSource{init_source, "aggregate_init.cu"},
                                    NvrtcSource{raw_update_source, "aggregate_update.cu"},
                                    NvrtcSource{extract_source, "aggregate_extract.cu"}};
}

inline GlobalGroupbyCodeContainer make_global_partial_code()
{
  return GlobalGroupbyCodeContainer{NvrtcSource{int32_hasher_source, "row_hash.cu"},
                                    NvrtcSource{int32_comparator_source, "row_equal.cu"},
                                    NvrtcSource{init_source, "aggregate_init.cu"},
                                    NvrtcSource{partial_update_source, "aggregate_update.cu"},
                                    NvrtcSource{extract_source, "aggregate_extract.cu"}};
}

}  // namespace dbcompiler::test::groupby
