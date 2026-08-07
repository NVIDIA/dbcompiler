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

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/table/table.hpp>

#include <algorithm>
#include <cstdint>
#include <format>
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

// The fragments below address `ColumnLayout` by slot, so each fixture states the shape of the table
// its fragments run against and splices the resolved slots into the source -- the same thing
// `FragmentBuilder` does for a query, done by hand because these fragments are hand-written. Every
// table here is dense (no position lists) and non-nullable, so a column's slots are its value slot
// plus, for STRING, a varlen slot.
inline SlotMap dense_slot_map(std::vector<DataType> const& column_types)
{
  std::vector<ColumnDescriptor> descriptors;
  descriptors.reserve(column_types.size());
  for (DataType const type : column_types) {
    descriptors.push_back(ColumnDescriptor{.type = type});
  }
  return make_slot_map(descriptors);
}

inline DataType const int32_type{DataType::INT32};
inline DataType const int64_type{DataType::INT64};
inline DataType const string_type{DataType::STRING};

inline std::string int32_hasher_source(unsigned int key_slot)
{
  return std::format(R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {{
  auto const* keys = static_cast<int const*>(slot_ptr(cols, {}u));
  return xxhash32(static_cast<unsigned int>(keys[global_idx]), 0u);
}}
)",
                     key_slot);
}

inline std::string int32_comparator_source(unsigned int key_slot)
{
  return std::format(R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {{
  auto const* lhs_keys = static_cast<int const*>(slot_ptr(lhs_cols, {0}u));
  auto const* rhs_keys = static_cast<int const*>(slot_ptr(rhs_cols, {0}u));
  return lhs_keys[lhs_global_idx] == rhs_keys[rhs_global_idx];
}}
)",
                     key_slot);
}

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

inline std::string raw_update_source(unsigned int value_slot)
{
  return agg_preamble_source + std::format(R"(
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {{
  auto* agg = static_cast<AggState*>(state);
  auto const* values = static_cast<long long const*>(slot_ptr(cols, {}u));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->sum),
            static_cast<unsigned long long>(values[global_idx]));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->count), 1ULL);
}}
)",
                                           value_slot);
}

inline std::string partial_update_source(unsigned int sum_slot, unsigned int count_slot)
{
  return agg_preamble_source + std::format(R"(
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {{
  auto* agg = static_cast<AggState*>(state);
  auto const* sums = static_cast<long long const*>(slot_ptr(cols, {}u));
  auto const* counts = static_cast<long long const*>(slot_ptr(cols, {}u));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->sum),
            static_cast<unsigned long long>(sums[global_idx]));
  atomicAdd(reinterpret_cast<unsigned long long*>(&agg->count),
            static_cast<unsigned long long>(counts[global_idx]));
}}
)",
                                           sum_slot,
                                           count_slot);
}

inline std::string extract_source(unsigned int key_slot)
{
  // Writes resolve through the output table's own shape (INT32 key, INT64 sum, INT64 count) exactly
  // as reads resolve through the input's, so neither side guesses at slot arithmetic.
  SlotMap const out = dense_slot_map({int32_type, int64_type, int64_type});
  return agg_preamble_source + std::format(R"(
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void* const* output_cols,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {{
  static_cast<int*>(output_cols[{1}u])[output_row_idx] =
    static_cast<int const*>(slot_ptr(input_cols, {0}u))[input_global_idx];
  auto const* agg = static_cast<AggState const*>(state);
  static_cast<long long*>(output_cols[{2}u])[output_row_idx] = agg->sum;
  static_cast<long long*>(output_cols[{3}u])[output_row_idx] = agg->count;
}}
)",
                                           key_slot,
                                           out.columns[0].data,
                                           out.columns[1].data,
                                           out.columns[2].data);
}

inline std::string even_key_filter_source(unsigned int key_slot)
{
  return std::format(R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {{
  auto const* keys = static_cast<int const*>(slot_ptr(cols, {}u));
  return (keys[global_idx] % 2) == 0;
}}
)",
                     key_slot);
}

inline std::string string_key_hasher_source(unsigned int key_slot, unsigned int key_varlen_slot)
{
  return std::format(R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {{
  auto const* views = static_cast<unsigned long long const*>(slot_ptr(cols, {}u));
  auto const* chars = static_cast<char const*>(slot_ptr(cols, {}u));
  return fnv1a_string(views[global_idx], chars, 2166136261u);
}}
)",
                     key_slot,
                     key_varlen_slot);
}

inline std::string string_key_comparator_source(unsigned int key_slot, unsigned int key_varlen_slot)
{
  return std::format(R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {{
  auto const* lhs_views = static_cast<unsigned long long const*>(slot_ptr(lhs_cols, {0}u));
  auto const* rhs_views = static_cast<unsigned long long const*>(slot_ptr(rhs_cols, {0}u));
  return string_view_equal(lhs_views[lhs_global_idx],
                           static_cast<char const*>(slot_ptr(lhs_cols, {1}u)),
                           rhs_views[rhs_global_idx],
                           static_cast<char const*>(slot_ptr(rhs_cols, {1}u)));
}}
)",
                     key_slot,
                     key_varlen_slot);
}

inline std::string mapped_string_local_extract_source(unsigned int key_slot)
{
  // The output is (STRING key, INT64 sum, INT64 count). The key owns a varlen slot even though this
  // fragment writes only its word, so the aggregates land at slots 2 and 3, not 1 and 2.
  SlotMap const out = dense_slot_map({string_type, int64_type, int64_type});
  return agg_preamble_source + std::format(R"(
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void* const* output_cols,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {{
  auto const* input_views = static_cast<unsigned long long const*>(slot_ptr(input_cols, {0}u));
  static_cast<unsigned long long*>(output_cols[{1}u])[output_row_idx] =
    input_views[input_global_idx];
  auto const* agg = static_cast<AggState const*>(state);
  static_cast<long long*>(output_cols[{2}u])[output_row_idx] = agg->sum;
  static_cast<long long*>(output_cols[{3}u])[output_row_idx] = agg->count;
}}
)",
                                           key_slot,
                                           out.columns[0].data,
                                           out.columns[1].data,
                                           out.columns[2].data);
}

inline std::string string_global_extract_source()
{
  SlotMap const out = dense_slot_map({string_type, int64_type, int64_type});
  return agg_preamble_source + std::format(R"(
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void* const* output_cols,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {{
  static_cast<unsigned long long*>(output_cols[{0}u])[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  auto const* agg = static_cast<AggState const*>(state);
  static_cast<long long*>(output_cols[{1}u])[output_row_idx] = agg->sum;
  static_cast<long long*>(output_cols[{2}u])[output_row_idx] = agg->count;
}}
)",
                                           out.columns[0].data,
                                           out.columns[1].data,
                                           out.columns[2].data);
}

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

// (INT32 key, INT64 value): the shape `make_key_value_table` builds.
inline SlotMap key_value_slots() { return dense_slot_map({int32_type, int64_type}); }

// (INT32 key, INT64 sum, INT64 count): a local groupby's output, and a partial aggregation's input.
inline SlotMap int32_partial_slots()
{ return dense_slot_map({int32_type, int64_type, int64_type}); }

// (INT32 filler, STRING key, INT64 value): the shape `make_mapped_string_value_table` builds. The
// key sits behind the filler and carries a varlen slot, so the value lands at slot 3, not 2 --
// exactly the arithmetic a hand-written fragment must not guess at.
inline SlotMap mapped_string_slots()
{ return dense_slot_map({int32_type, string_type, int64_type}); }

// (STRING key, INT64 sum, INT64 count): a string-keyed local groupby's output.
inline SlotMap string_partial_slots()
{ return dense_slot_map({string_type, int64_type, int64_type}); }

inline LocalGroupbyCodeContainer make_local_code(bool use_preagg = false)
{
  SlotMap const slots = key_value_slots();
  return LocalGroupbyCodeContainer{
    NvrtcSource{int32_hasher_source(slots.columns[0].data), "row_hash.cu"},
    NvrtcSource{int32_comparator_source(slots.columns[0].data), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{raw_update_source(slots.columns[1].data), "aggregate_update.cu"},
    NvrtcSource{extract_source(slots.columns[0].data), "aggregate_extract.cu"},
    use_preagg};
}

inline LocalGroupbyCodeContainer make_mapped_string_local_code(bool use_preagg = false)
{
  SlotMap const slots    = mapped_string_slots();
  ColumnSlots const& key = slots.columns[1];
  return LocalGroupbyCodeContainer{
    NvrtcSource{string_key_hasher_source(key.data, key.varlen), "row_hash.cu"},
    NvrtcSource{string_key_comparator_source(key.data, key.varlen), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{raw_update_source(slots.columns[2].data), "aggregate_update.cu"},
    NvrtcSource{mapped_string_local_extract_source(key.data), "aggregate_extract.cu"},
    use_preagg};
}

inline LocalGroupbyCodeContainer make_filtered_local_code(bool use_preagg = false)
{
  SlotMap const slots = key_value_slots();
  return LocalGroupbyCodeContainer{
    NvrtcSource{int32_hasher_source(slots.columns[0].data), "row_hash.cu"},
    NvrtcSource{int32_comparator_source(slots.columns[0].data), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{raw_update_source(slots.columns[1].data), "aggregate_update.cu"},
    NvrtcSource{extract_source(slots.columns[0].data), "aggregate_extract.cu"},
    NvrtcSource{even_key_filter_source(slots.columns[0].data), "filter_predicate.cu"},
    use_preagg};
}

inline GlobalGroupbyCodeContainer make_mapped_string_global_raw_code()
{
  SlotMap const slots    = mapped_string_slots();
  ColumnSlots const& key = slots.columns[1];
  return GlobalGroupbyCodeContainer{
    NvrtcSource{string_key_hasher_source(key.data, key.varlen), "row_hash.cu"},
    NvrtcSource{string_key_comparator_source(key.data, key.varlen), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{raw_update_source(slots.columns[2].data), "aggregate_update.cu"},
    NvrtcSource{string_global_extract_source(), "aggregate_extract.cu"}};
}

inline GlobalGroupbyCodeContainer make_string_global_partial_code()
{
  SlotMap const slots    = string_partial_slots();
  ColumnSlots const& key = slots.columns[0];
  return GlobalGroupbyCodeContainer{
    NvrtcSource{string_key_hasher_source(key.data, key.varlen), "row_hash.cu"},
    NvrtcSource{string_key_comparator_source(key.data, key.varlen), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{partial_update_source(slots.columns[1].data, slots.columns[2].data),
                "aggregate_update.cu"},
    NvrtcSource{string_global_extract_source(), "aggregate_extract.cu"}};
}

inline GlobalGroupbyCodeContainer make_global_raw_code()
{
  SlotMap const slots = key_value_slots();
  return GlobalGroupbyCodeContainer{
    NvrtcSource{int32_hasher_source(slots.columns[0].data), "row_hash.cu"},
    NvrtcSource{int32_comparator_source(slots.columns[0].data), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{raw_update_source(slots.columns[1].data), "aggregate_update.cu"},
    NvrtcSource{extract_source(slots.columns[0].data), "aggregate_extract.cu"}};
}

inline GlobalGroupbyCodeContainer make_global_partial_code()
{
  SlotMap const slots = int32_partial_slots();
  return GlobalGroupbyCodeContainer{
    NvrtcSource{int32_hasher_source(slots.columns[0].data), "row_hash.cu"},
    NvrtcSource{int32_comparator_source(slots.columns[0].data), "row_equal.cu"},
    NvrtcSource{init_source, "aggregate_init.cu"},
    NvrtcSource{partial_update_source(slots.columns[1].data, slots.columns[2].data),
                "aggregate_update.cu"},
    NvrtcSource{extract_source(slots.columns[0].data), "aggregate_extract.cu"}};
}

}  // namespace dbcompiler::test::groupby
