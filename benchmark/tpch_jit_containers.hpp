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

// Shared pieces for the multi-query JIT-compilation microbenchmark: timing-table printing helpers
// plus per-query code-container factories whose fragment sources are verbatim copies from the
// compressed query binaries (tpch_q1_compressed, tpch_q4_compressed, tpch_q6_for_bitpack,
// tpch_q21_rle). Container names are prefixed with their query (e.g. "q21rle/sort").

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/anti_join.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/operator/rle_anti_join.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>
#include <dbcompiler/operator/semi_join.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/types.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tpch_jit {

struct NamedContainer {
  std::string name;
  std::unique_ptr<dbcompiler::CodeContainer> container;
};

inline double to_ms(std::chrono::steady_clock::duration duration)
{ return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3; }

inline void print_header()
{
  std::cout << std::left << std::setw(32) << "container" << std::right << std::setw(12)
            << "compile_ms" << std::setw(12) << "fatbin_ms" << std::setw(12) << "jitlink_ms"
            << std::setw(12) << "modload_ms" << std::setw(12) << "wall_ms" << std::setw(12)
            << "ltoir_B" << std::setw(12) << "cubin_B" << "\n";
}

inline void print_row(std::string const& name,
                      dbcompiler::JitTimings const& timings,
                      double wall_ms)
{
  std::cout << std::fixed << std::setprecision(2) << std::left << std::setw(32) << name
            << std::right << std::setw(12) << timings.compile_ms << std::setw(12)
            << timings.fatbin_load_ms << std::setw(12) << timings.jitlink_ms << std::setw(12)
            << timings.module_load_ms;
  // Per-container wall time only exists in serial mode; parallel compiles overlap.
  if (wall_ms < 0) {
    std::cout << std::setw(12) << "-";
  } else {
    std::cout << std::setw(12) << wall_ms;
  }
  std::cout << std::setw(12) << timings.ltoir_size << std::setw(12) << timings.cubin_size << "\n";
}

inline dbcompiler::JitTimings accumulate_totals(std::vector<NamedContainer> const& containers)
{
  dbcompiler::JitTimings totals{};
  for (NamedContainer const& named : containers) {
    dbcompiler::JitTimings const& t = named.container->jit_timings();
    totals.compile_ms += t.compile_ms;
    totals.fatbin_load_ms += t.fatbin_load_ms;
    totals.jitlink_ms += t.jitlink_ms;
    totals.module_load_ms += t.module_load_ms;
    totals.ltoir_size += t.ltoir_size;
    totals.cubin_size += t.cubin_size;
  }
  return totals;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q1 compressed fragments (from queries/tpch_q1_compressed.cpp). The lineitem columns are
// DICT_FOR_BITPACK / FOR_BITPACK encoded, so the local-stage fragments decode staged packed data.
// ------------------------------------------------------------------------------------------

namespace q1_compressed {

inline std::string const filter_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

using namespace dbcompiler;

extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  int const shipdate = decode_for_bitpack_staged_data<int>(cols, shared_base, 6u, local_idx);
  return shipdate <= 10471;
}
)";

inline std::string const string_key_hasher_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  unsigned int const* returnflag_pos = column_pos_list(cols, 0);
  unsigned int const returnflag_row =
    returnflag_pos ? decode_for_bitpack_global_pos_list(cols, 0, global_idx) : global_idx;
  unsigned int const* linestatus_pos = column_pos_list(cols, 1);
  unsigned int const linestatus_row =
    linestatus_pos ? decode_for_bitpack_global_pos_list(cols, 1, global_idx) : global_idx;
  auto const* returnflag_views =
    static_cast<unsigned long long const*>(column_data(cols, 0));
  auto const* linestatus_views =
    static_cast<unsigned long long const*>(column_data(cols, 1));
  unsigned int hash =
    xxhash32_string(returnflag_views[returnflag_row], column_varlen(cols, 0), 0u);
  hash =
    xxhash32_string(linestatus_views[linestatus_row], column_varlen(cols, 1), hash);
  return hash;
}
)";

inline std::string const string_key_comparator_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/row_comparator.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  unsigned int const* lhs_pos0 = column_pos_list(lhs_cols, 0);
  unsigned int const lhs_row0 =
    lhs_pos0 ? decode_for_bitpack_global_pos_list(lhs_cols, 0, lhs_global_idx) : lhs_global_idx;
  unsigned int const* rhs_pos0 = column_pos_list(rhs_cols, 0);
  unsigned int const rhs_row0 =
    rhs_pos0 ? decode_for_bitpack_global_pos_list(rhs_cols, 0, rhs_global_idx) : rhs_global_idx;
  unsigned int const* lhs_pos1 = column_pos_list(lhs_cols, 1);
  unsigned int const lhs_row1 =
    lhs_pos1 ? decode_for_bitpack_global_pos_list(lhs_cols, 1, lhs_global_idx) : lhs_global_idx;
  unsigned int const* rhs_pos1 = column_pos_list(rhs_cols, 1);
  unsigned int const rhs_row1 =
    rhs_pos1 ? decode_for_bitpack_global_pos_list(rhs_cols, 1, rhs_global_idx) : rhs_global_idx;
  return string_column_equal(
           lhs_cols, 0, lhs_row0, rhs_cols, 0, rhs_row0) &&
         string_column_equal(
           lhs_cols, 1, lhs_row1, rhs_cols, 1, rhs_row1);
}
)";

// Common preamble prepended to every Q1 aggregate fragment: the table-access helpers plus the
// AggState layout shared by the local and global groupby stages.
inline std::string const agg_preamble_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

struct AggState {
  long long sum_qty;
  long long sum_base_price;
  long long sum_disc_price;
  long long sum_charge;
  long long sum_discount;
  long long count_order;
};
)";

inline std::string const init_src = agg_preamble_src + R"(
extern "C" __device__ void aggregate_init(void* state) {
  auto* aggregate = static_cast<AggState*>(state);
  aggregate->sum_qty = 0;
  aggregate->sum_base_price = 0;
  aggregate->sum_disc_price = 0;
  aggregate->sum_charge = 0;
  aggregate->sum_discount = 0;
  aggregate->count_order = 0;
}
)";

inline std::string const local_update_src = agg_preamble_src + R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto* aggregate = static_cast<AggState*>(state);
  // l_quantity (col 2) is dictionary-encoded. Its FOR-bitpacked dictionary indices are staged into
  // the aggregate tile.
  unsigned int const quantity_dictionary_idx =
    decode_for_bitpack_staged_pos_list(cols, shared_base, 2u, local_idx);
  long long const quantity =
    static_cast<long long const*>(column_data(cols, 2u))[quantity_dictionary_idx];
  // l_extendedprice/l_discount/l_tax (cols 3-5) are FOR-bitpacked and staged into the aggregate
  // tile, so they are decoded from the shared slice at local_idx.
  long long const extendedprice =
    decode_for_bitpack_staged_data<long long>(cols, shared_base, 3u, local_idx);
  long long const discount =
    decode_for_bitpack_staged_data<long long>(cols, shared_base, 4u, local_idx);
  long long const tax = decode_for_bitpack_staged_data<long long>(cols, shared_base, 5u, local_idx);
  long long const discount_multiplier = 100 - discount;
  long long const tax_multiplier = 100 + tax;
  long long const disc_price = extendedprice * discount_multiplier;
  long long const charge = (disc_price * tax_multiplier) / 100;

  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_qty),
            static_cast<unsigned long long>(quantity));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_base_price),
            static_cast<unsigned long long>(extendedprice));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_disc_price),
            static_cast<unsigned long long>(disc_price));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_charge),
            static_cast<unsigned long long>(charge));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_discount),
            static_cast<unsigned long long>(discount));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->count_order), 1ULL);
}
)";

inline std::string const global_update_src = agg_preamble_src + R"(
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto* aggregate = static_cast<AggState*>(state);
  long long const sum_qty =
    static_cast<long long const*>(column_data(cols, 2))[global_idx];
  long long const sum_base_price =
    static_cast<long long const*>(column_data(cols, 3))[global_idx];
  long long const sum_disc_price =
    static_cast<long long const*>(column_data(cols, 4))[global_idx];
  long long const sum_charge =
    static_cast<long long const*>(column_data(cols, 5))[global_idx];
  long long const sum_discount =
    static_cast<long long const*>(column_data(cols, 6))[global_idx];
  long long const count_order =
    static_cast<long long const*>(column_data(cols, 7))[global_idx];

  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_qty),
            static_cast<unsigned long long>(sum_qty));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_base_price),
            static_cast<unsigned long long>(sum_base_price));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_disc_price),
            static_cast<unsigned long long>(sum_disc_price));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_charge),
            static_cast<unsigned long long>(sum_charge));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->sum_discount),
            static_cast<unsigned long long>(sum_discount));
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->count_order),
            static_cast<unsigned long long>(count_order));
}
)";

inline std::string const local_extract_src = agg_preamble_src + R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  // The input keys are DICT_FOR_BITPACK, so decode each row's FOR-bitpacked dictionary code, then
  // copy the dictionary StringView it points at into the (materialized) local-stage output.
  unsigned int const* returnflag_pos = column_pos_list(input_cols, 0);
  unsigned int const returnflag_row =
    returnflag_pos ? decode_for_bitpack_global_pos_list(input_cols, 0, input_global_idx)
                   : input_global_idx;
  unsigned int const* linestatus_pos = column_pos_list(input_cols, 1);
  unsigned int const linestatus_row =
    linestatus_pos ? decode_for_bitpack_global_pos_list(input_cols, 1, input_global_idx)
                   : input_global_idx;
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long const*>(column_data(input_cols, 0))[returnflag_row];
  static_cast<unsigned long long*>(column_data(output_columns, 1))[output_row_idx] =
    static_cast<unsigned long long const*>(column_data(input_cols, 1))[linestatus_row];

  auto const* aggregate = static_cast<AggState const*>(state);
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] = aggregate->sum_qty;
  static_cast<long long*>(column_data(output_columns, 3))[output_row_idx] =
    aggregate->sum_base_price;
  static_cast<long long*>(column_data(output_columns, 4))[output_row_idx] =
    aggregate->sum_disc_price;
  static_cast<long long*>(column_data(output_columns, 5))[output_row_idx] = aggregate->sum_charge;
  static_cast<long long*>(column_data(output_columns, 6))[output_row_idx] = aggregate->sum_discount;
  static_cast<long long*>(column_data(output_columns, 7))[output_row_idx] = aggregate->count_order;
}
)";

inline std::string const global_extract_src = agg_preamble_src + R"(
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  static_cast<unsigned long long*>(column_data(output_columns, 1))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);

  auto const* aggregate = static_cast<AggState const*>(state);
  long long const count_order = aggregate->count_order;
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] = aggregate->sum_qty;
  static_cast<long long*>(column_data(output_columns, 3))[output_row_idx] =
    aggregate->sum_base_price;
  static_cast<long long*>(column_data(output_columns, 4))[output_row_idx] =
    aggregate->sum_disc_price;
  static_cast<long long*>(column_data(output_columns, 5))[output_row_idx] = aggregate->sum_charge;
  static_cast<long long*>(column_data(output_columns, 6))[output_row_idx] =
    aggregate->sum_qty / count_order;
  static_cast<long long*>(column_data(output_columns, 7))[output_row_idx] =
    aggregate->sum_base_price / count_order;
  static_cast<long long*>(column_data(output_columns, 8))[output_row_idx] =
    aggregate->sum_discount / count_order;
  static_cast<long long*>(column_data(output_columns, 9))[output_row_idx] = count_order;
}
)";

inline std::string const sort_less_src = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>

using namespace dbcompiler;

extern "C" __device__ bool sort_less(void const* const* columns,
                                     unsigned int lhs_row_idx,
                                     unsigned int rhs_row_idx) {
  int const cmp0 =
    string_column_compare(columns, 0, lhs_row_idx, columns, 0, rhs_row_idx);
  if (cmp0 != 0) { return cmp0 < 0; }
  return string_column_compare(columns, 1, lhs_row_idx, columns, 1, rhs_row_idx) < 0;
}
)";

}  // namespace q1_compressed

/// Constructs the Q1-compressed containers with the same sources as queries/tpch_q1_compressed.cpp.
inline std::vector<NamedContainer> make_q1_compressed_containers(bool include_sort)
{
  using dbcompiler::NvrtcSource;
  namespace q1c = q1_compressed;
  std::vector<NamedContainer> containers;
  containers.push_back({"q1c/local_groupby",
                        std::make_unique<dbcompiler::LocalGroupbyCodeContainer>(
                          NvrtcSource{q1c::string_key_hasher_src, "row_hash.cu"},
                          NvrtcSource{q1c::string_key_comparator_src, "row_equal.cu"},
                          NvrtcSource{q1c::init_src, "aggregate_init.cu"},
                          NvrtcSource{q1c::local_update_src, "aggregate_update.cu"},
                          NvrtcSource{q1c::local_extract_src, "aggregate_extract.cu"},
                          NvrtcSource{q1c::filter_src, "filter_predicate.cu"},
                          /*use_preagg=*/true)});
  containers.push_back({"q1c/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          NvrtcSource{q1c::string_key_hasher_src, "row_hash.cu"},
                          NvrtcSource{q1c::string_key_comparator_src, "row_equal.cu"},
                          NvrtcSource{q1c::init_src, "aggregate_init.cu"},
                          NvrtcSource{q1c::global_update_src, "aggregate_update.cu"},
                          NvrtcSource{q1c::global_extract_src, "aggregate_extract.cu"})});
  if (include_sort) {
    containers.push_back({"q1c/sort",
                          std::make_unique<dbcompiler::SortCodeContainer>(
                            NvrtcSource{q1c::sort_less_src, "sort_less.cu"})});
  }
  return containers;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q4 groupby and sort fragments (from queries/tpch_q4.cpp). Compression does not touch
// these fragments, so make_q4_compressed_containers reuses them, matching the query file.
// ------------------------------------------------------------------------------------------

namespace q4 {

inline std::string const local_groupby_hasher_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto const* views = static_cast<unsigned long long const*>(column_data(cols, 0));
  return xxhash32_string(views[global_idx], column_varlen(cols, 0), 0u);
}
)";

inline std::string const local_groupby_comparator_src = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  return string_column_equal(
           lhs_cols, 0, lhs_global_idx, rhs_cols, 0, rhs_global_idx);
}
)";

inline std::string const global_groupby_hasher_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto const* views = static_cast<unsigned long long const*>(column_data(cols, 0));
  return xxhash32_string(views[global_idx], column_varlen(cols, 0), 0u);
}
)";

inline std::string const global_groupby_comparator_src = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  return string_column_equal(
           lhs_cols, 0, lhs_global_idx, rhs_cols, 0, rhs_global_idx);
}
)";

inline std::string const count_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

inline std::string const count_local_update_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  atomicAdd(reinterpret_cast<unsigned long long*>(state), 1ULL);
}
)";

inline std::string const count_global_update_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  long long const partial =
    static_cast<long long const*>(column_data(cols, 1))[global_idx];
  atomicAdd(reinterpret_cast<unsigned long long*>(state), static_cast<unsigned long long>(partial));
}
)";

inline std::string const local_groupby_extract_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  auto const* orderpriority =
    static_cast<unsigned long long const*>(column_data(input_cols, 0));
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    orderpriority[input_global_idx];
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    *static_cast<long long const*>(state);
}
)";

inline std::string const global_groupby_extract_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    *static_cast<long long const*>(state);
}
)";

inline std::string const sort_less_src = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>

using namespace dbcompiler;

extern "C" __device__ bool sort_less(void const* const* columns,
                                     unsigned int lhs_row_idx,
                                     unsigned int rhs_row_idx) {
  return string_column_compare(columns, 0, lhs_row_idx, columns, 0, rhs_row_idx) < 0;
}
)";

}  // namespace q4

// ------------------------------------------------------------------------------------------
// TPC-H Q4 compressed fragments (from queries/tpch_q4_compressed.cpp). Orders columns are
// FOR-bitpacked and lineitem's l_orderkey is RLE encoded, so the filter decodes staged packed
// dates and the semi join probes the key run by run.
// ------------------------------------------------------------------------------------------

namespace q4_compressed {

inline std::string const orders_filter_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

using namespace dbcompiler;

extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  int const orderdate = decode_for_bitpack_staged_data<int>(cols, shared_base, 1u, local_idx);
  return orderdate >= 8582 && orderdate < 8674;
}
)";

inline std::string const orderkey_build_hasher_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash_left(void const* const* columns, unsigned int row_idx) {
  auto const* keys = static_cast<unsigned long long const*>(column_data(columns, 0));
  return xxhash32(keys[row_idx], 0u);
}
)";

inline std::string const rle_probe_hash_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_hash(long long run_value) {
  return xxhash32(static_cast<unsigned long long>(run_value), 0u);
}
)";

inline std::string const rle_probe_residual_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool rle_probe_residual(void const* const* build_columns,
                                              unsigned int build_row,
                                              void const* const* probe_columns,
                                              unsigned int probe_row) {
  auto const* commitdates  = static_cast<int const*>(column_data(probe_columns, 1));
  auto const* receiptdates = static_cast<int const*>(column_data(probe_columns, 2));
  return commitdates[probe_row] < receiptdates[probe_row];
}
)";

}  // namespace q4_compressed

/// Constructs the Q4-compressed containers with the same sources as
/// queries/tpch_q4_compressed.cpp. The groupby and sort fragments are identical to the ones in
/// queries/tpch_q4.cpp, so they are reused from the q4 namespace, matching the query file.
inline std::vector<NamedContainer> make_q4_compressed_containers(bool include_sort)
{
  using dbcompiler::NvrtcSource;
  namespace q4c = q4_compressed;
  std::vector<NamedContainer> containers;
  containers.push_back({"q4c/orders_filter",
                        std::make_unique<dbcompiler::FilterCodeContainer>(
                          NvrtcSource{q4c::orders_filter_src, "orders_filter.cu"})});
  containers.push_back({"q4c/join_build",
                        std::make_unique<dbcompiler::JoinBuildCodeContainer>(
                          NvrtcSource{q4c::orderkey_build_hasher_src, "row_hash_left.cu"},
                          dbcompiler::JoinBuildSide::left)});
  containers.push_back({"q4c/rle_semi_join_probe",
                        std::make_unique<dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer>(
                          NvrtcSource{q4c::rle_probe_hash_src, "rle_probe_hash.cu"},
                          NvrtcSource{q4c::rle_probe_residual_src, "rle_probe_residual.cu"})});
  containers.push_back({"q4c/local_groupby",
                        std::make_unique<dbcompiler::LocalGroupbyCodeContainer>(
                          NvrtcSource{q4::local_groupby_hasher_src, "row_hash.cu"},
                          NvrtcSource{q4::local_groupby_comparator_src, "row_equal.cu"},
                          NvrtcSource{q4::count_init_src, "aggregate_init.cu"},
                          NvrtcSource{q4::count_local_update_src, "aggregate_update.cu"},
                          NvrtcSource{q4::local_groupby_extract_src, "aggregate_extract.cu"})});
  containers.push_back({"q4c/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          NvrtcSource{q4::global_groupby_hasher_src, "row_hash.cu"},
                          NvrtcSource{q4::global_groupby_comparator_src, "row_equal.cu"},
                          NvrtcSource{q4::count_init_src, "aggregate_init.cu"},
                          NvrtcSource{q4::count_global_update_src, "aggregate_update.cu"},
                          NvrtcSource{q4::global_groupby_extract_src, "aggregate_extract.cu"})});
  if (include_sort) {
    containers.push_back({"q4c/sort",
                          std::make_unique<dbcompiler::SortCodeContainer>(
                            NvrtcSource{q4::sort_less_src, "sort_less.cu"})});
  }
  return containers;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q6 FOR-bitpack fragments (from queries/tpch_q6_for_bitpack.cpp). All four lineitem
// columns are FOR-bitpacked; the filter and update decode staged or global packed data.
// ------------------------------------------------------------------------------------------

namespace q6_for_bitpack {

inline std::string const filter_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

using namespace dbcompiler;

extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  int const ship_date = decode_for_bitpack_staged_data<int>(cols, shared_base, 3u, local_idx);
  if (ship_date < 8766 || ship_date > 9130) { return false; }

  long long const discount =
      decode_for_bitpack_staged_data<long long>(cols, shared_base, 2u, local_idx);
  if (discount < 5 || discount > 7) { return false; }

  long long const quantity =
      decode_for_bitpack_staged_data<long long>(cols, shared_base, 0u, local_idx);
  return quantity < 2400;
}
)";

inline std::string const init_src = R"(
extern "C" __device__ void aggregate_init(void* aggregate) {
  *static_cast<long long*>(aggregate) = 0;
}
)";

inline std::string const update_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx,
                                            void* aggregate) {
  long long const discount =
      decode_for_bitpack_staged_data<long long>(cols, shared_base, 2u, local_idx);
  long long const extendedprice = decode_for_bitpack_global_data<long long>(cols, 1u, global_idx);

  // The preload kernel hands each thread its own (uncontended) accumulator slot, so the per-row
  // update is a plain add; cross-thread/-block combination happens in aggregate_merge.
  *static_cast<long long*>(aggregate) += extendedprice * discount;
}
)";

inline std::string const merge_src = R"(
extern "C" __device__ void aggregate_merge(void* dst, void const* src) {
  atomicAdd(static_cast<unsigned long long*>(dst),
            *static_cast<unsigned long long const*>(src));
}
)";

inline std::string const extract_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(void const* state, void** output_columns) {
  static_cast<long long*>(column_data(output_columns, 0))[0] =
      *static_cast<long long const*>(state);
}
)";

}  // namespace q6_for_bitpack

/// Constructs the Q6 FOR-bitpack container with the same sources as
/// queries/tpch_q6_for_bitpack.cpp.
inline std::vector<NamedContainer> make_q6_for_bitpack_containers()
{
  using dbcompiler::NvrtcSource;
  namespace q6c = q6_for_bitpack;
  std::vector<NamedContainer> containers;
  containers.push_back({"q6c/reduce",
                        std::make_unique<dbcompiler::ReduceCodeContainer>(
                          NvrtcSource{q6c::init_src, "aggregate_init.cu"},
                          NvrtcSource{q6c::update_src, "aggregate_update.cu"},
                          NvrtcSource{q6c::merge_src, "aggregate_merge.cu"},
                          NvrtcSource{q6c::extract_src, "aggregate_extract.cu"},
                          NvrtcSource{q6c::filter_src, "filter_predicate.cu"})});
  return containers;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q21 RLE fragments (from queries/tpch_q21_rle.cpp; the hasher builder from
// queries/helper.cpp). lineitem's l_orderkey is RLE encoded, so the EXISTS and NOT EXISTS
// self-join probes consume it run by run.
// ------------------------------------------------------------------------------------------

namespace q21_rle {

/// Single-column INT64 hasher source builder, copied from queries/helper.cpp so the benchmark
/// does not link the query_common library.
inline std::string make_int64_join_hasher_src(std::string const& function_name,
                                              unsigned int column_idx,
                                              bool resolve_pos_list)
{
  std::string const column = std::to_string(column_idx);
  std::string src          = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int )" +
                             function_name + R"((void const* const* columns,
                                                 unsigned int row_idx) {
)";
  if (resolve_pos_list) {
    src += "  unsigned int const* pos    = column_pos_list(columns, " + column + ");\n";
    src += "  unsigned int const key_row = pos ? pos[row_idx] : row_idx;\n";
  }
  src += "  auto const* keys = static_cast<unsigned long long const*>(column_data(columns, " +
         column + "));\n";
  src += "  return xxhash32(keys[";
  src += resolve_pos_list ? "key_row" : "row_idx";
  src += "], 0u);\n}\n";
  return src;
}

inline std::string const hash_right_col0_src =
  make_int64_join_hasher_src("row_hash_right", 0u, /*resolve_pos_list=*/false);
inline std::string const hash_left_col0_src =
  make_int64_join_hasher_src("row_hash_left", 0u, /*resolve_pos_list=*/true);
inline std::string const hash_left_col1_src =
  make_int64_join_hasher_src("row_hash_left", 1u, /*resolve_pos_list=*/false);
inline std::string const hash_left_col2_src =
  make_int64_join_hasher_src("row_hash_left", 2u, /*resolve_pos_list=*/false);

inline std::string const nation_filter_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  unsigned long long const word =
    static_cast<unsigned long long const*>(column_data(cols, 1))[global_idx];
  char const target[] = {'S', 'A', 'U', 'D', 'I', ' ', 'A', 'R', 'A', 'B', 'I', 'A'};
  if (string_length(word) != sizeof(target)) { return false; }
  char const* chars = string_chars(word, column_varlen(cols, 1));
  for (unsigned int i = 0; i < sizeof(target); ++i) {
    if (chars[i] != target[i]) { return false; }
  }
  return true;
}
)";

inline std::string const supplier_nation_predicate_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
  auto const* s_nationkey = static_cast<long long const*>(column_data(left_columns, 2));
  auto const* n_nationkey = static_cast<long long const*>(column_data(right_columns, 0));
  return s_nationkey[left_row_idx] == n_nationkey[right_row_idx];
}
)";

inline std::string const lineitem_supplier_predicate_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
  auto const* l_suppkey = static_cast<long long const*>(column_data(left_columns, 1));
  auto const* s_suppkey = static_cast<long long const*>(column_data(right_columns, 0));
  if (l_suppkey[left_row_idx] != s_suppkey[right_row_idx]) { return false; }
  auto const* l_commitdate  = static_cast<int const*>(column_data(left_columns, 2));
  auto const* l_receiptdate = static_cast<int const*>(column_data(left_columns, 3));
  return l_receiptdate[left_row_idx] > l_commitdate[left_row_idx];
}
)";

inline std::string const orders_f_equal_predicate_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
  auto const* l_orderkey = static_cast<long long const*>(column_data(left_columns, 0));
  auto const* o_orderkey = static_cast<long long const*>(column_data(right_columns, 0));
  if (l_orderkey[left_row_idx] != o_orderkey[right_row_idx]) { return false; }
  unsigned long long const status =
    static_cast<unsigned long long const*>(column_data(right_columns, 1))[right_row_idx];
  if (string_length(status) != 1) { return false; }
  return string_chars(status, column_varlen(right_columns, 1))[0] == 'F';
}
)";

// Hashes one int64 l_orderkey run value; must match the build-side hasher (xxhash32, seed 0).
// Shared by the EXISTS and NOT EXISTS run-oriented probes.
inline std::string const orderkey_rle_hash_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_hash(long long run_value) {
  return xxhash32(static_cast<unsigned long long>(run_value), 0u);
}
)";

inline std::string const exists_rle_residual_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool rle_probe_residual(void const* const* build_columns,
                                              unsigned int build_row,
                                              void const* const* probe_columns,
                                              unsigned int probe_row) {
  auto const* l1_suppkey = static_cast<long long const*>(column_data(build_columns, 1));
  auto const* l2_suppkey = static_cast<long long const*>(column_data(probe_columns, 1));
  return l1_suppkey[build_row] != l2_suppkey[probe_row];
}
)";

inline std::string const not_exists_rle_residual_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool rle_probe_residual(void const* const* build_columns,
                                              unsigned int build_row,
                                              void const* const* probe_columns,
                                              unsigned int probe_row) {
  auto const* l1_suppkey = static_cast<long long const*>(column_data(build_columns, 1));
  auto const* l3_suppkey = static_cast<long long const*>(column_data(probe_columns, 1));
  if (l1_suppkey[build_row] == l3_suppkey[probe_row]) { return false; }
  auto const* l3_commitdate  = static_cast<int const*>(column_data(probe_columns, 2));
  auto const* l3_receiptdate = static_cast<int const*>(column_data(probe_columns, 3));
  return l3_receiptdate[probe_row] > l3_commitdate[probe_row];
}
)";

inline std::string const groupby_hasher_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  auto const* views = static_cast<unsigned long long const*>(column_data(cols, 0));
  return xxhash32_string(views[global_idx], column_varlen(cols, 0), 0u);
}
)";

inline std::string const groupby_comparator_src = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  return string_column_equal(
           lhs_cols, 0, lhs_global_idx, rhs_cols, 0, rhs_global_idx);
}
)";

inline std::string const count_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

inline std::string const count_local_update_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  atomicAdd(reinterpret_cast<unsigned long long*>(state), 1ULL);
}
)";

inline std::string const count_global_update_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  long long const partial =
    static_cast<long long const*>(column_data(cols, 1))[global_idx];
  atomicAdd(reinterpret_cast<unsigned long long*>(state), static_cast<unsigned long long>(partial));
}
)";

inline std::string const local_groupby_extract_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  auto const* s_name_in =
    static_cast<unsigned long long const*>(column_data(input_cols, 0));
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    s_name_in[input_global_idx];
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    *static_cast<long long const*>(state);
}
)";

inline std::string const global_groupby_extract_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    *static_cast<long long const*>(state);
}
)";

inline std::string const sort_less_src = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>

using namespace dbcompiler;

extern "C" __device__ bool sort_less(void const* const* columns,
                                     unsigned int lhs_row_idx,
                                     unsigned int rhs_row_idx) {
  auto const* numwait         = static_cast<long long const*>(column_data(columns, 1));
  long long const lhs_numwait = numwait[lhs_row_idx];
  long long const rhs_numwait = numwait[rhs_row_idx];
  if (lhs_numwait != rhs_numwait) { return lhs_numwait > rhs_numwait; }
  return string_column_compare(columns, 0, lhs_row_idx, columns, 0, rhs_row_idx) < 0;
}
)";

}  // namespace q21_rle

/// Constructs the Q21-RLE containers with the same sources as queries/tpch_q21_rle.cpp.
inline std::vector<NamedContainer> make_q21_rle_containers(bool include_sort)
{
  using dbcompiler::NvrtcSource;
  namespace q21r = q21_rle;
  std::vector<NamedContainer> containers;
  containers.push_back({"q21rle/right_build",
                        std::make_unique<dbcompiler::JoinBuildCodeContainer>(
                          NvrtcSource{q21r::hash_right_col0_src, "row_hash_right.cu"},
                          dbcompiler::JoinBuildSide::right)});
  containers.push_back({"q21rle/l1_build",
                        std::make_unique<dbcompiler::JoinBuildCodeContainer>(
                          NvrtcSource{q21r::hash_left_col0_src, "row_hash_left.cu"},
                          dbcompiler::JoinBuildSide::left)});
  containers.push_back({"q21rle/nation_filter",
                        std::make_unique<dbcompiler::FilterCodeContainer>(
                          NvrtcSource{q21r::nation_filter_src, "nation_filter.cu"})});
  containers.push_back({"q21rle/supplier_nation_probe",
                        std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
                          NvrtcSource{q21r::hash_left_col2_src, "row_hash_left.cu"},
                          NvrtcSource{q21r::supplier_nation_predicate_src, "row_predicate.cu"})});
  containers.push_back({"q21rle/lineitem_supplier_probe",
                        std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
                          NvrtcSource{q21r::hash_left_col1_src, "row_hash_left.cu"},
                          NvrtcSource{q21r::lineitem_supplier_predicate_src, "row_predicate.cu"})});
  containers.push_back({"q21rle/exists_probe",
                        std::make_unique<dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer>(
                          NvrtcSource{q21r::orderkey_rle_hash_src, "rle_probe_hash.cu"},
                          NvrtcSource{q21r::exists_rle_residual_src, "rle_probe_residual.cu"})});
  containers.push_back({"q21rle/orders_semi_probe",
                        std::make_unique<dbcompiler::SemiJoinBuildLeftProbeCodeContainer>(
                          NvrtcSource{q21r::hash_right_col0_src, "row_hash_right.cu"},
                          NvrtcSource{q21r::orders_f_equal_predicate_src, "row_predicate.cu"})});
  containers.push_back(
    {"q21rle/not_exists_probe",
     std::make_unique<dbcompiler::RleAntiJoinBuildLeftProbeCodeContainer>(
       NvrtcSource{q21r::orderkey_rle_hash_src, "rle_probe_hash.cu"},
       NvrtcSource{q21r::not_exists_rle_residual_src, "rle_probe_residual.cu"})});
  containers.push_back({"q21rle/local_groupby",
                        std::make_unique<dbcompiler::LocalGroupbyCodeContainer>(
                          NvrtcSource{q21r::groupby_hasher_src, "row_hash.cu"},
                          NvrtcSource{q21r::groupby_comparator_src, "row_equal.cu"},
                          NvrtcSource{q21r::count_init_src, "aggregate_init.cu"},
                          NvrtcSource{q21r::count_local_update_src, "aggregate_update.cu"},
                          NvrtcSource{q21r::local_groupby_extract_src, "aggregate_extract.cu"})});
  containers.push_back({"q21rle/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          NvrtcSource{q21r::groupby_hasher_src, "row_hash.cu"},
                          NvrtcSource{q21r::groupby_comparator_src, "row_equal.cu"},
                          NvrtcSource{q21r::count_init_src, "aggregate_init.cu"},
                          NvrtcSource{q21r::count_global_update_src, "aggregate_update.cu"},
                          NvrtcSource{q21r::global_groupby_extract_src, "aggregate_extract.cu"})});
  if (include_sort) {
    containers.push_back({"q21rle/sort",
                          std::make_unique<dbcompiler::SortCodeContainer>(
                            NvrtcSource{q21r::sort_less_src, "sort_less.cu"})});
  }
  return containers;
}

}  // namespace tpch_jit
