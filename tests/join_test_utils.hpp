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

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

// Shared fixtures for the join test suites. The three caller-supplied fragments are written once in
// logical (left, right) order, exactly as a query would: `row_hash_left` hashes the left table's
// key, `row_hash_right` hashes the right table's key (the two must agree for equal keys), and
// `row_predicate(left, right)` decides a match (key equality plus any residual). The code
// containers route the hashers per variant and the probe kernels keep `row_predicate`'s operands
// logical, so the same fragments serve build-left, build-right, and distinct-inner unchanged.
namespace dbcompiler::test::join {

// Resolves a logical row index to a physical one through a column's optional position list, so the
// fragments work whether or not the input is dict/position-list indirected.
inline std::string const join_preamble = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

__device__ inline unsigned int resolve_row(void const* const* columns,
                                           unsigned int col_idx,
                                           unsigned int row_idx) {
  unsigned int const* pos = column_pos_list(columns, col_idx);
  return pos ? pos[row_idx] : row_idx;
}
)";

// ---- INT32 single-column key (key in column 0 on both sides) ----

inline NvrtcSource int32_left_hasher()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ unsigned int row_hash_left(void const* const* columns,
                                                 unsigned int row_idx) {
  auto const* keys = static_cast<int const*>(column_data(columns, 0));
  return xxhash32(static_cast<unsigned int>(keys[resolve_row(columns, 0, row_idx)]), 0u);
}
)",
                     "row_hash_left.cu"};
}

inline NvrtcSource int32_right_hasher()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ unsigned int row_hash_right(void const* const* columns,
                                                  unsigned int row_idx) {
  auto const* keys = static_cast<int const*>(column_data(columns, 0));
  return xxhash32(static_cast<unsigned int>(keys[resolve_row(columns, 0, row_idx)]), 0u);
}
)",
                     "row_hash_right.cu"};
}

inline NvrtcSource int32_equality_predicate()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
  auto const* left_keys  = static_cast<int const*>(column_data(left_columns, 0));
  auto const* right_keys = static_cast<int const*>(column_data(right_columns, 0));
  return left_keys[resolve_row(left_columns, 0, left_row_idx)] ==
         right_keys[resolve_row(right_columns, 0, right_row_idx)];
}
)",
                     "row_predicate.cu"};
}

// Equality on the column-0 key plus a residual: right.value (column 1) strictly greater than
// left.value (column 1). The residual is asymmetric, so it only yields the intended result if the
// kernel feeds (left, right) in logical order -- which exposes any comparator argument-order bug.
inline NvrtcSource int32_residual_predicate()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
  unsigned int const left_row  = resolve_row(left_columns, 0, left_row_idx);
  unsigned int const right_row = resolve_row(right_columns, 0, right_row_idx);
  auto const* left_keys  = static_cast<int const*>(column_data(left_columns, 0));
  auto const* right_keys = static_cast<int const*>(column_data(right_columns, 0));
  if (left_keys[left_row] != right_keys[right_row]) { return false; }
  auto const* left_vals  = static_cast<int const*>(column_data(left_columns, 1));
  auto const* right_vals = static_cast<int const*>(column_data(right_columns, 1));
  return right_vals[right_row] > left_vals[left_row];
}
)",
                     "row_predicate.cu"};
}

// ---- STRING single-column key (key in column 0 on both sides) ----

inline NvrtcSource string_left_hasher()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ unsigned int row_hash_left(void const* const* columns,
                                                 unsigned int row_idx) {
  auto const* views = static_cast<unsigned long long const*>(column_data(columns, 0));
  return fnv1a_string(views[resolve_row(columns, 0, row_idx)], column_varlen(columns, 0),
                      2166136261u);
}
)",
                     "row_hash_left.cu"};
}

inline NvrtcSource string_right_hasher()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ unsigned int row_hash_right(void const* const* columns,
                                                  unsigned int row_idx) {
  auto const* views = static_cast<unsigned long long const*>(column_data(columns, 0));
  return fnv1a_string(views[resolve_row(columns, 0, row_idx)], column_varlen(columns, 0),
                      2166136261u);
}
)",
                     "row_hash_right.cu"};
}

inline NvrtcSource string_equality_predicate()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
  return string_column_equal(left_columns, 0, resolve_row(left_columns, 0, left_row_idx),
                             right_columns, 0, resolve_row(right_columns, 0, right_row_idx));
}
)",
                     "row_predicate.cu"};
}

// ---- Dual-index probe fragments for the distinct-key inner join (ColumnLayout ABI) ----
// Same logic as the single-index left/predicate helpers above, but on the distinct-key probe
// kernel's dual-index ABI: the left (probe) side reads via `read_probe_row` (the shared tile when a
// column is preloaded, else global at the position-list-resolved absolute row); the right (build)
// side reads a ColumnLayout at the absolute build row. Strings are never preloaded (read global).
//
// The runtime-dispatch read helpers below are test-only: one fragment runs unchanged across
// operator preload configurations (the TMA A/B tests compare preload vs. no-preload runs of the
// same fragment). Query fragments instead bake in each column's read path at generation time, so
// do not move these into the production NVRTC headers.
inline std::string const dual_join_preamble = join_preamble + R"(
__device__ inline unsigned int resolve_row(ColumnLayout const* cols,
                                           unsigned int col_idx,
                                           unsigned int row_idx) {
  unsigned int const* pos = column_pos_list(cols, col_idx);
  return pos ? pos[row_idx] : row_idx;
}

// Reads column `col_idx`'s fixed-width value for a probe row on the dual-index ABI. Three cases:
// the column's dense data slice is preloaded -> read the shared tile at `local_idx`; the column's
// position list is preloaded -> resolve the physical row from the staged position list at
// `local_idx`, then read the underlying data from global; not preloaded -> read the global buffer
// at the position-list-resolved absolute row `global_idx`.
template <typename T>
__device__ inline T read_probe_row(ColumnLayout const* cols,
                                   void const* shared_base,
                                   unsigned int col_idx,
                                   unsigned int local_idx,
                                   unsigned int global_idx) {
  if (cols->shared_offset[4 * col_idx] != column_layout_not_preloaded) {
    return preload_column_data<T>(cols, shared_base, col_idx)[local_idx];
  }
  if (cols->shared_offset[4 * col_idx + 2] != column_layout_not_preloaded) {
    unsigned int const* const staged_pos =
      static_cast<unsigned int const*>(preload_column_pos_list(cols, shared_base, col_idx));
    return static_cast<T const*>(column_data(cols, col_idx))[staged_pos[local_idx]];
  }
  return static_cast<T const*>(column_data(cols, col_idx))[resolve_row(cols, col_idx, global_idx)];
}
)";

// `dual_join_preamble` plus the FOR-bitpack analog of `read_probe_row`: staged -> decode from the
// shared tile, else decode from the global packed blob at the position-list-resolved absolute row.
inline std::string const bitpack_dual_join_preamble = dual_join_preamble + R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

template <typename T>
__device__ inline T read_probe_row_for_bitpack(ColumnLayout const* cols,
                                               void const* shared_base,
                                               unsigned int col_idx,
                                               unsigned int local_idx,
                                               unsigned int global_idx) {
  if (cols->shared_offset[4 * col_idx] != column_layout_not_preloaded) {
    return decode_for_bitpack_staged_data<T>(cols, shared_base, col_idx, local_idx);
  }
  return decode_for_bitpack_global_data<T>(cols, col_idx, resolve_row(cols, col_idx, global_idx));
}
)";

inline NvrtcSource int32_left_hasher_dual()
{
  return NvrtcSource{dual_join_preamble + R"(
extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols, void const* shared_base,
                                                 unsigned int local_idx, unsigned int global_idx) {
  return xxhash32(
    static_cast<unsigned int>(read_probe_row<int>(cols, shared_base, 0, local_idx, global_idx)), 0u);
}
)",
                     "row_hash_left.cu"};
}

inline NvrtcSource int32_equality_predicate_dual()
{
  return NvrtcSource{dual_join_preamble + R"(
extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
  int const left_key = read_probe_row<int>(left_cols, left_shared, 0, left_local_idx, left_global_idx);
  auto const* right_keys = static_cast<int const*>(column_data(right_cols, 0));
  return left_key == right_keys[resolve_row(right_cols, 0, right_row_idx)];
}
)",
                     "row_predicate.cu"};
}

inline NvrtcSource int32_residual_predicate_dual()
{
  return NvrtcSource{dual_join_preamble + R"(
extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
  unsigned int const right_row = resolve_row(right_cols, 0, right_row_idx);
  int const left_key = read_probe_row<int>(left_cols, left_shared, 0, left_local_idx, left_global_idx);
  auto const* right_keys = static_cast<int const*>(column_data(right_cols, 0));
  if (left_key != right_keys[right_row]) { return false; }
  int const left_val = read_probe_row<int>(left_cols, left_shared, 1, left_local_idx, left_global_idx);
  auto const* right_vals = static_cast<int const*>(column_data(right_cols, 1));
  return right_vals[right_row] > left_val;
}
)",
                     "row_predicate.cu"};
}

// Dual-index probe fragments for a FOR-bitpack-encoded INT32 key column (mirrors the int32 dual
// fragments but decodes the left key via `read_probe_row_for_bitpack`: the staged shared tile when
// preloaded, else the global packed blob). The right (build) key is uncompressed.
inline NvrtcSource int32_left_hasher_for_bitpack_dual()
{
  return NvrtcSource{bitpack_dual_join_preamble + R"(
extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols, void const* shared_base,
                                                 unsigned int local_idx, unsigned int global_idx) {
  return xxhash32(static_cast<unsigned int>(
    read_probe_row_for_bitpack<int>(cols, shared_base, 0, local_idx, global_idx)), 0u);
}
)",
                     "row_hash_left.cu"};
}

inline NvrtcSource int32_equality_predicate_for_bitpack_dual()
{
  return NvrtcSource{bitpack_dual_join_preamble + R"(
extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
  int const left_key =
    read_probe_row_for_bitpack<int>(left_cols, left_shared, 0, left_local_idx, left_global_idx);
  auto const* right_keys = static_cast<int const*>(column_data(right_cols, 0));
  return left_key == right_keys[resolve_row(right_cols, 0, right_row_idx)];
}
)",
                     "row_predicate.cu"};
}

inline NvrtcSource string_left_hasher_dual()
{
  return NvrtcSource{dual_join_preamble + R"(
extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols, void const* shared_base,
                                                 unsigned int local_idx, unsigned int global_idx) {
  auto const* views = static_cast<unsigned long long const*>(column_data(cols, 0));
  return fnv1a_string(views[resolve_row(cols, 0, global_idx)], column_varlen(cols, 0), 2166136261u);
}
)",
                     "row_hash_left.cu"};
}

inline NvrtcSource string_equality_predicate_dual()
{
  return NvrtcSource{dual_join_preamble + R"(
extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
  return string_column_equal(left_cols, 0, resolve_row(left_cols, 0, left_global_idx),
                             right_cols, 0, resolve_row(right_cols, 0, right_row_idx));
}
)",
                     "row_predicate.cu"};
}

// ---- Composite / expression key: left.a (col 0) + left.b (col 1) == right.c (col 0) ----
// Each side hashes a different column set/count, so this confirms no key-index/type mapping is
// needed -- the key is whatever the fragments compute.

inline NvrtcSource composite_left_hasher()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ unsigned int row_hash_left(void const* const* columns,
                                                 unsigned int row_idx) {
  unsigned int const row = resolve_row(columns, 0, row_idx);
  auto const* a = static_cast<int const*>(column_data(columns, 0));
  auto const* b = static_cast<int const*>(column_data(columns, 1));
  return xxhash32(static_cast<unsigned int>(a[row] + b[row]), 0u);
}
)",
                     "row_hash_left.cu"};
}

inline NvrtcSource composite_right_hasher()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ unsigned int row_hash_right(void const* const* columns,
                                                  unsigned int row_idx) {
  auto const* c = static_cast<int const*>(column_data(columns, 0));
  return xxhash32(static_cast<unsigned int>(c[resolve_row(columns, 0, row_idx)]), 0u);
}
)",
                     "row_hash_right.cu"};
}

inline NvrtcSource composite_equality_predicate()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
  unsigned int const left_row = resolve_row(left_columns, 0, left_row_idx);
  auto const* a = static_cast<int const*>(column_data(left_columns, 0));
  auto const* b = static_cast<int const*>(column_data(left_columns, 1));
  auto const* c = static_cast<int const*>(column_data(right_columns, 0));
  return (a[left_row] + b[left_row]) == c[resolve_row(right_columns, 0, right_row_idx)];
}
)",
                     "row_predicate.cu"};
}

// ---- Multi-column key: (col 0, col 1) compared element-wise on both sides ----

inline std::string multi_column_hasher(char const* function_name)
{
  return join_preamble + R"(
extern "C" __device__ unsigned int )" +
         function_name + R"((void const* const* columns, unsigned int row_idx) {
  unsigned int const row = resolve_row(columns, 0, row_idx);
  auto const* key0 = static_cast<int const*>(column_data(columns, 0));
  auto const* key1 = static_cast<int const*>(column_data(columns, 1));
  unsigned int hash = xxhash32(static_cast<unsigned int>(key0[row]), 0u);
  return xxhash32(static_cast<unsigned int>(key1[row]), hash);
}
)";
}

inline NvrtcSource multi_column_left_hasher()
{ return NvrtcSource{multi_column_hasher("row_hash_left"), "row_hash_left.cu"}; }

inline NvrtcSource multi_column_right_hasher()
{ return NvrtcSource{multi_column_hasher("row_hash_right"), "row_hash_right.cu"}; }

inline NvrtcSource multi_column_equality_predicate()
{
  return NvrtcSource{join_preamble + R"(
extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
  unsigned int const left_row  = resolve_row(left_columns, 0, left_row_idx);
  unsigned int const right_row = resolve_row(right_columns, 0, right_row_idx);
  auto const* left_key0  = static_cast<int const*>(column_data(left_columns, 0));
  auto const* left_key1  = static_cast<int const*>(column_data(left_columns, 1));
  auto const* right_key0 = static_cast<int const*>(column_data(right_columns, 0));
  auto const* right_key1 = static_cast<int const*>(column_data(right_columns, 1));
  return left_key0[left_row] == right_key0[right_row] &&
         left_key1[left_row] == right_key1[right_row];
}
)",
                     "row_predicate.cu"};
}

// ---- Table builders ----

// Builds an int32 table from one column per supplied vector (all the same length).
inline std::unique_ptr<Table> make_int32_table(std::vector<std::vector<int32_t>> const& columns,
                                               rmm::cuda_stream_view stream)
{
  SizeType const num_rows = columns.empty() ? 0 : static_cast<SizeType>(columns[0].size());
  std::vector<std::unique_ptr<Column>> cols;
  cols.reserve(columns.size());
  for (auto const& column : columns) {
    cols.push_back(make_int32_column(column, stream));
  }
  return std::make_unique<Table>(num_rows, std::move(cols));
}

// Builds a (STRING key, int32 id) table.
inline std::unique_ptr<Table> make_string_id_table(std::vector<std::string> const& keys,
                                                   std::vector<int32_t> const& ids,
                                                   rmm::cuda_stream_view stream,
                                                   rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<Column>> cols;
  cols.push_back(make_string_column(keys, stream, mr));
  cols.push_back(make_int32_column(ids, stream));
  return std::make_unique<Table>(static_cast<SizeType>(keys.size()), std::move(cols));
}

// ---- Result readers ----

// Resolves a position-list-backed fixed-width column to its logical values: out[i] = data[pos[i]].
template <typename T>
std::vector<T> gather_pos_list_column(Column const* column, rmm::cuda_stream_view stream)
{
  SizeType const num_rows = column->num_rows();
  if (num_rows == 0) { return {}; }

  auto const& pos_list = column->pos_list();
  std::vector<SizeType> host_pos(num_rows);
  if (pos_list) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_pos.data(),
                                        pos_list->indices(),
                                        static_cast<std::size_t>(num_rows) * sizeof(SizeType),
                                        cudaMemcpyDeviceToHost,
                                        stream.value()));
  } else {
    std::iota(host_pos.begin(), host_pos.end(), 0u);
  }

  std::size_t const physical_count = column->data_size() / sizeof(T);
  std::vector<T> host_physical(physical_count);
  if (physical_count > 0) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_physical.data(),
                                        column->data(),
                                        physical_count * sizeof(T),
                                        cudaMemcpyDeviceToHost,
                                        stream.value()));
  }
  stream.synchronize();

  std::vector<T> result(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    result[row_idx] = host_physical[host_pos[row_idx]];
  }
  return result;
}

// Convenience: gather a column's logical values and return them sorted (joins do not preserve a
// meaningful row order, so tests compare against sorted expectations).
template <typename T>
std::vector<T> gather_sorted(Column const* column, rmm::cuda_stream_view stream)
{
  std::vector<T> values = gather_pos_list_column<T>(column, stream);
  std::sort(values.begin(), values.end());
  return values;
}

}  // namespace dbcompiler::test::join
