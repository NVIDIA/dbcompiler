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
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <format>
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

// Shared preamble: the table accessors plus the slot-based row read every fragment below uses.
inline std::string const join_preamble = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

// Reads a column's fixed-width value on the dual-index ABI. `data_slot` holds the values;
// `row_slot` is the slot the current row addresses -- the same slot for a dense column, the column's
// position list for an indirected one. When `row_slot` is staged, read it from the shared tile at
// `local_idx`; otherwise read it from global at `global_idx`. An indirected column then gathers the
// value from `data_slot`, which is never staged.
template <typename T>
__device__ inline T read_probe_row(ColumnLayout const* cols,
                                   void const* shared_base,
                                   unsigned int data_slot,
                                   unsigned int row_slot,
                                   unsigned int local_idx,
                                   unsigned int global_idx) {
  bool const staged = slot_is_preloaded(cols, row_slot);
  void const* const row_base =
    staged ? preload_slot_ptr(cols, shared_base, row_slot) : slot_ptr(cols, row_slot);
  unsigned int const row = staged ? local_idx : global_idx;
  if (data_slot == row_slot) { return static_cast<T const*>(row_base)[row]; }
  unsigned int const phys = static_cast<unsigned int const*>(row_base)[row];
  return static_cast<T const*>(slot_ptr(cols, data_slot))[phys];
}
)";

/// Slot assignment of a table of `num_columns` dense INT32 columns, each indirected through a
/// position list when `has_pos_list`: the shape `make_int32_table` builds, optionally reindexed.
inline SlotMap int32_table_slots(SizeType num_columns, bool has_pos_list = false)
{
  ColumnDescriptor descriptor{.type = DataType{DataType::INT32}, .has_pos_list = has_pos_list};
  return make_slot_map(std::vector<ColumnDescriptor>(num_columns, descriptor));
}

/// Slot assignment of the (STRING key, INT32 id) shape `make_string_id_table` builds. The key owns
/// a varlen slot, so the id lands at slot 2.
inline SlotMap string_id_table_slots()
{
  return make_slot_map({ColumnDescriptor{.type = DataType{DataType::STRING}},
                        ColumnDescriptor{.type = DataType{DataType::INT32}}});
}

/// The `read_probe_row` argument pair for probe column `col_idx`: its value slot, then the slot its
/// rows address.
inline std::string probe_row_slots(SlotMap const& probe, SizeType col_idx)
{
  ColumnSlots const& slots    = probe.columns[col_idx];
  unsigned int const row_slot = slots.pos_list == no_slot ? slots.data : slots.pos_list;
  return std::format("{}u, {}u", slots.data, row_slot);
}

// `join_preamble` plus the FOR-bitpack analog of `read_probe_row` for a dense column: staged
// -> decode from the shared tile, else decode from the global packed blob.
inline std::string const bitpack_join_preamble = join_preamble + R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

template <typename T>
__device__ inline T decode_slot(ColumnLayout const*, void const*, unsigned int, unsigned int);
template <>
__device__ inline int decode_slot<int>(ColumnLayout const* cols, void const* base,
                                       unsigned int slot, unsigned int idx) {
  return decode_for_bitpack_slot_i32(cols, base, slot, idx);
}
template <>
__device__ inline long long decode_slot<long long>(ColumnLayout const* cols, void const* base,
                                                   unsigned int slot, unsigned int idx) {
  return decode_for_bitpack_slot_i64(cols, base, slot, idx);
}

template <typename T>
__device__ inline T read_probe_row_for_bitpack(ColumnLayout const* cols,
                                               void const* shared_base,
                                               unsigned int data_slot,
                                               unsigned int local_idx,
                                               unsigned int global_idx) {
  bool const staged = slot_is_preloaded(cols, data_slot);
  void const* const base =
    staged ? preload_slot_ptr(cols, shared_base, data_slot) : slot_ptr(cols, data_slot);
  return decode_slot<T>(cols, base, data_slot, staged ? local_idx : global_idx);
}
)";

/// Returns `source` with `preload_columns` recorded as the set the fragment reads from the staged
/// shared-memory tile. The code containers pick the staged set up from their sources, so the TMA
/// A/B tests stamp one fragment text two ways instead of passing a set to the operator.
inline NvrtcSource with_preload(NvrtcSource source, std::vector<SizeType> preload_columns)
{
  source.preload_columns = std::move(preload_columns);
  return source;
}

// ---- INT32 single-column key (key in column 0 on both sides) ----
//
// These fragments address `ColumnLayout` by slot, so each factory is parameterized by the shape of
// the table it runs against and splices the resolved slots into the source. Whether a probe column
// indirects through a position list is part of that shape: it decides both which slot the row
// addresses and where every later column's slots land, so the dense and indirected forms are
// different sources. Preload staging is not part of the shape -- it moves a buffer without
// renumbering slots -- so one source serves both sides of the TMA A/B tests, which is what the
// runtime dispatch in `read_probe_row` is for; only the `preload_columns` stamp differs (see
// `with_preload`).

inline NvrtcSource int32_left_hasher(bool probe_has_pos_list = false)
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2, probe_has_pos_list);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols, void const* shared_base,
                                                 unsigned int local_idx, unsigned int global_idx) {{
  return xxhash32(static_cast<unsigned int>(
    read_probe_row<int>(cols, shared_base, {}, local_idx, global_idx)), 0u);
}}
)",
                                                 probe_row_slots(probe, 0)),
                     "row_hash_left.cu"};
}

// The build side is always dense: it is the output of the build concatenation or a stored chunk.
inline NvrtcSource int32_right_hasher()
{
  SlotMap const build = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_right(ColumnLayout const* cols, void const* shared_base,
                                                  unsigned int local_idx,
                                                  unsigned int global_idx) {{
  auto const* keys = static_cast<int const*>(slot_ptr(cols, {}u));
  return xxhash32(static_cast<unsigned int>(keys[global_idx]), 0u);
}}
)",
                                                 build.columns[0].data),
                     "row_hash_right.cu"};
}

inline NvrtcSource int32_equality_predicate(bool probe_has_pos_list = false)
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2, probe_has_pos_list);
  SlotMap const build = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_predicate(ColumnLayout const* left_cols,
                                         void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {{
  int const left_key =
    read_probe_row<int>(left_cols, left_shared, {}, left_local_idx, left_global_idx);
  auto const* right_keys = static_cast<int const*>(slot_ptr(right_cols, {}u));
  return left_key == right_keys[right_row_idx];
}}
)",
                                                 probe_row_slots(probe, 0),
                                                 build.columns[0].data),
                     "row_predicate.cu"};
}

// Equality on the column-0 key plus a residual: right.value (column 1) strictly greater than
// left.value (column 1). The residual is asymmetric, so it only yields the intended result if the
// kernel feeds (left, right) in logical order -- which exposes any comparator argument-order bug.
inline NvrtcSource int32_residual_predicate()
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2);
  SlotMap const build = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_predicate(ColumnLayout const* left_cols,
                                         void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {{
  int const left_key =
    read_probe_row<int>(left_cols, left_shared, {}, left_local_idx, left_global_idx);
  auto const* right_keys = static_cast<int const*>(slot_ptr(right_cols, {}u));
  if (left_key != right_keys[right_row_idx]) {{ return false; }}
  int const left_val =
    read_probe_row<int>(left_cols, left_shared, {}, left_local_idx, left_global_idx);
  auto const* right_vals = static_cast<int const*>(slot_ptr(right_cols, {}u));
  return right_vals[right_row_idx] > left_val;
}}
)",
                                                 probe_row_slots(probe, 0),
                                                 build.columns[0].data,
                                                 probe_row_slots(probe, 1),
                                                 build.columns[1].data),
                     "row_predicate.cu"};
}

// ---- STRING single-column key (key in column 0 on both sides) ----
// Strings are never preloaded, so both sides read the StringView word and varlen base from global.

inline NvrtcSource string_left_hasher()
{
  SlotMap const probe = string_id_table_slots();
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols, void const* shared_base,
                                                 unsigned int local_idx, unsigned int global_idx) {{
  auto const* views = static_cast<unsigned long long const*>(slot_ptr(cols, {0}u));
  return fnv1a_string(views[global_idx], static_cast<char const*>(slot_ptr(cols, {1}u)),
                      2166136261u);
}}
)",
                                                 probe.columns[0].data,
                                                 probe.columns[0].varlen),
                     "row_hash_left.cu"};
}

inline NvrtcSource string_right_hasher()
{
  SlotMap const build = string_id_table_slots();
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_right(ColumnLayout const* cols, void const* shared_base,
                                                  unsigned int local_idx,
                                                  unsigned int global_idx) {{
  auto const* views = static_cast<unsigned long long const*>(slot_ptr(cols, {0}u));
  return fnv1a_string(views[global_idx], static_cast<char const*>(slot_ptr(cols, {1}u)),
                      2166136261u);
}}
)",
                                                 build.columns[0].data,
                                                 build.columns[0].varlen),
                     "row_hash_right.cu"};
}

inline NvrtcSource string_equality_predicate()
{
  SlotMap const probe = string_id_table_slots();
  SlotMap const build = string_id_table_slots();
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_predicate(ColumnLayout const* left_cols,
                                         void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {{
  auto const* left_views  = static_cast<unsigned long long const*>(slot_ptr(left_cols, {0}u));
  auto const* right_views = static_cast<unsigned long long const*>(slot_ptr(right_cols, {2}u));
  return string_view_equal(left_views[left_global_idx],
                           static_cast<char const*>(slot_ptr(left_cols, {1}u)),
                           right_views[right_row_idx],
                           static_cast<char const*>(slot_ptr(right_cols, {3}u)));
}}
)",
                                                 probe.columns[0].data,
                                                 probe.columns[0].varlen,
                                                 build.columns[0].data,
                                                 build.columns[0].varlen),
                     "row_predicate.cu"};
}

// ---- FOR-bitpack probe fragments ----
// The probe column is FOR-bitpack encoded, so its value is decoded on read rather than loaded.

inline NvrtcSource int32_left_hasher_for_bitpack()
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{bitpack_join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols, void const* shared_base,
                                                 unsigned int local_idx, unsigned int global_idx) {{
  return xxhash32(static_cast<unsigned int>(
    read_probe_row_for_bitpack<int>(cols, shared_base, {}u, local_idx, global_idx)), 0u);
}}
)",
                                                         probe.columns[0].data),
                     "row_hash_left.cu"};
}

inline NvrtcSource int32_equality_predicate_for_bitpack()
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2);
  SlotMap const build = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{bitpack_join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_predicate(ColumnLayout const* left_cols,
                                         void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {{
  int const left_key = read_probe_row_for_bitpack<int>(
    left_cols, left_shared, {}u, left_local_idx, left_global_idx);
  auto const* right_keys = static_cast<int const*>(slot_ptr(right_cols, {}u));
  return left_key == right_keys[right_row_idx];
}}
)",
                                                         probe.columns[0].data,
                                                         build.columns[0].data),
                     "row_predicate.cu"};
}

// ---- Composite / expression key: left.a (col 0) + left.b (col 1) == right.c (col 0) ----
// Each side hashes a different column set/count, so this confirms no key-index/type mapping is
// needed -- the key is whatever the fragments compute.

inline NvrtcSource composite_left_hasher()
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols, void const* shared_base,
                                                 unsigned int local_idx, unsigned int global_idx) {{
  int const a = read_probe_row<int>(cols, shared_base, {}, local_idx, global_idx);
  int const b = read_probe_row<int>(cols, shared_base, {}, local_idx, global_idx);
  return xxhash32(static_cast<unsigned int>(a + b), 0u);
}}
)",
                                                 probe_row_slots(probe, 0),
                                                 probe_row_slots(probe, 1)),
                     "row_hash_left.cu"};
}

inline NvrtcSource composite_right_hasher()
{
  SlotMap const build = int32_table_slots(/*num_columns=*/1);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_right(ColumnLayout const* cols, void const* shared_base,
                                                  unsigned int local_idx,
                                                  unsigned int global_idx) {{
  auto const* c = static_cast<int const*>(slot_ptr(cols, {}u));
  return xxhash32(static_cast<unsigned int>(c[global_idx]), 0u);
}}
)",
                                                 build.columns[0].data),
                     "row_hash_right.cu"};
}

inline NvrtcSource composite_equality_predicate()
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2);
  SlotMap const build = int32_table_slots(/*num_columns=*/1);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_predicate(ColumnLayout const* left_cols,
                                         void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {{
  int const a = read_probe_row<int>(left_cols, left_shared, {}, left_local_idx, left_global_idx);
  int const b = read_probe_row<int>(left_cols, left_shared, {}, left_local_idx, left_global_idx);
  auto const* c = static_cast<int const*>(slot_ptr(right_cols, {}u));
  return (a + b) == c[right_row_idx];
}}
)",
                                                 probe_row_slots(probe, 0),
                                                 probe_row_slots(probe, 1),
                                                 build.columns[0].data),
                     "row_predicate.cu"};
}

// ---- Multi-column key: (col 0, col 1) compared element-wise on both sides ----

inline NvrtcSource multi_column_left_hasher()
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols, void const* shared_base,
                                                 unsigned int local_idx, unsigned int global_idx) {{
  int const key0 = read_probe_row<int>(cols, shared_base, {}, local_idx, global_idx);
  int const key1 = read_probe_row<int>(cols, shared_base, {}, local_idx, global_idx);
  unsigned int hash = xxhash32(static_cast<unsigned int>(key0), 0u);
  return xxhash32(static_cast<unsigned int>(key1), hash);
}}
)",
                                                 probe_row_slots(probe, 0),
                                                 probe_row_slots(probe, 1)),
                     "row_hash_left.cu"};
}

inline NvrtcSource multi_column_right_hasher()
{
  SlotMap const build = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_hash_right(ColumnLayout const* cols, void const* shared_base,
                                                  unsigned int local_idx,
                                                  unsigned int global_idx) {{
  auto const* key0 = static_cast<int const*>(slot_ptr(cols, {}u));
  auto const* key1 = static_cast<int const*>(slot_ptr(cols, {}u));
  unsigned int hash = xxhash32(static_cast<unsigned int>(key0[global_idx]), 0u);
  return xxhash32(static_cast<unsigned int>(key1[global_idx]), hash);
}}
)",
                                                 build.columns[0].data,
                                                 build.columns[1].data),
                     "row_hash_right.cu"};
}

inline NvrtcSource multi_column_equality_predicate()
{
  SlotMap const probe = int32_table_slots(/*num_columns=*/2);
  SlotMap const build = int32_table_slots(/*num_columns=*/2);
  return NvrtcSource{join_preamble + std::format(R"(
extern "C" __device__ unsigned int row_predicate(ColumnLayout const* left_cols,
                                         void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {{
  int const left_key0 =
    read_probe_row<int>(left_cols, left_shared, {}, left_local_idx, left_global_idx);
  int const left_key1 =
    read_probe_row<int>(left_cols, left_shared, {}, left_local_idx, left_global_idx);
  auto const* right_key0 = static_cast<int const*>(slot_ptr(right_cols, {}u));
  auto const* right_key1 = static_cast<int const*>(slot_ptr(right_cols, {}u));
  return left_key0 == right_key0[right_row_idx] && left_key1 == right_key1[right_row_idx];
}}
)",
                                                 probe_row_slots(probe, 0),
                                                 probe_row_slots(probe, 1),
                                                 build.columns[0].data,
                                                 build.columns[1].data),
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
