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

// Shared pieces for the multi-query JIT-compilation microbenchmark: timing-table printing helpers,
// the INT64 join-key hasher source builders copied from queries/helper.cpp, and per-query
// code-container factories whose fragment sources are verbatim copies from the compressed query
// binaries (tpch_q1_compressed, tpch_q4_compressed, tpch_q6_for_bitpack, tpch_q9_compressed,
// tpch_q21_rle). Container names are prefixed with their query (e.g. "q21rle/global_groupby").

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
            << "ltoir_B" << std::setw(12) << "cubin_B" << std::setw(12) << "deduped" << "\n";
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
  std::cout << std::setw(12) << timings.ltoir_size << std::setw(12) << timings.cubin_size
            << std::setw(12) << timings.deduped_fragments << "\n";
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
    totals.deduped_fragments += t.deduped_fragments;
  }
  return totals;
}

// ------------------------------------------------------------------------------------------
// Single-column INT64 join-key hasher source builders, copied from queries/helper.cpp so the
// benchmark does not link the query_common library. The legacy builder emits the
// `(void const* const* columns, unsigned int row_idx)` ABI; the other emits the distinct-key
// probe kernel's dual-index ABI and reads the key from global memory at the absolute row, so the
// operator must not TMA-preload the column.
// ------------------------------------------------------------------------------------------

inline std::string make_int64_join_hasher_src_legacy(std::string const& function_name,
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
                             function_name + R"((ColumnLayout const* cols,
                                                 void const* shared_base,
                                                 unsigned int local_idx,
                                                 unsigned int global_idx) {
)";
  src += "  auto const* keys = static_cast<unsigned long long const*>(column_data(cols, " + column +
         "));\n";
  src += "  return xxhash32(keys[";
  src += resolve_pos_list ? "column_pos_list(cols, " + column + ")[global_idx]" : "global_idx";
  src += "], 0u);\n}\n";
  return src;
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

}  // namespace q1_compressed

/// Constructs the Q1-compressed containers with the same sources as queries/tpch_q1_compressed.cpp.
inline std::vector<NamedContainer> make_q1_compressed_containers()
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
                          /*use_preagg=*/true,
                          /*use_dict_preagg=*/true)});
  containers.push_back({"q1c/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          NvrtcSource{q1c::string_key_hasher_src, "row_hash.cu"},
                          NvrtcSource{q1c::string_key_comparator_src, "row_equal.cu"},
                          NvrtcSource{q1c::init_src, "aggregate_init.cu"},
                          NvrtcSource{q1c::global_update_src, "aggregate_update.cu"},
                          NvrtcSource{q1c::global_extract_src, "aggregate_extract.cu"})});
  return containers;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q4 groupby fragments (from queries/tpch_q4.cpp). Compression does not touch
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

extern "C" __device__ bool rle_probe_residual(ColumnLayout const* build_cols,
                                              unsigned int build_row,
                                              ColumnLayout const* probe_cols,
                                              unsigned int probe_row) {
  auto const* commitdates  = static_cast<int const*>(column_data(probe_cols, 1));
  auto const* receiptdates = static_cast<int const*>(column_data(probe_cols, 2));
  return commitdates[probe_row] < receiptdates[probe_row];
}
)";

}  // namespace q4_compressed

/// Constructs the Q4-compressed containers with the same sources as
/// queries/tpch_q4_compressed.cpp. The groupby fragments are identical to the ones in
/// queries/tpch_q4.cpp, so they are reused from the q4 namespace, matching the query file.
inline std::vector<NamedContainer> make_q4_compressed_containers()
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
// TPC-H Q9 compressed fragments (from queries/tpch_q9_compressed.cpp). lineitem's
// l_suppkey/l_partkey -- the join3 compound probe key -- are FOR-bitpacked and TMA-preloaded, so
// join3's hasher and predicate decode the staged shared tile; all other fragments read
// uncompressed data.
// ------------------------------------------------------------------------------------------

namespace q9_compressed {

// All join keys are INT64. Build-side keys are materialized before every build, so build fragments
// read dense data; each probe fragment states whether its input is dense (a fresh scan) or
// late-materialized (a join output carrying a position list).

// Compound (two-column) INT64 hasher: hash column_a with seed 0, then chain column_b.
inline std::string make_int64_compound_hasher_src_legacy(std::string const& function_name,
                                                         unsigned int column_a,
                                                         unsigned int column_b)
{
  std::string const a = std::to_string(column_a);
  std::string const b = std::to_string(column_b);
  std::string src     = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int )" +
                        function_name + R"((void const* const* columns,
                                                 unsigned int row_idx) {
)";
  src += "  unsigned int const* pos_a = column_pos_list(columns, " + a + ");\n";
  src += "  unsigned int const row_a  = pos_a ? pos_a[row_idx] : row_idx;\n";
  src += "  unsigned int const* pos_b = column_pos_list(columns, " + b + ");\n";
  src += "  unsigned int const row_b  = pos_b ? pos_b[row_idx] : row_idx;\n";
  src += "  auto const* keys_a = static_cast<unsigned long long const*>(column_data(columns, " + a +
         "));\n";
  src += "  auto const* keys_b = static_cast<unsigned long long const*>(column_data(columns, " + b +
         "));\n";
  src += "  unsigned int hash = xxhash32(keys_a[row_a], 0u);\n";
  src += "  hash = xxhash32(keys_b[row_b], hash);\n";
  src += "  return hash;\n}\n";
  return src;
}

// Compound (two-column) INT64 probe hasher on the distinct-key probe kernel's dual-index ABI, for
// FOR-bitpacked probe key columns. join3 always TMA-preloads both key columns, so each key is
// decoded from the staged shared tile via `decode_for_bitpack_staged_data`. Hashes the same value
// as `make_int64_compound_hasher_src_legacy` (over the uncompressed build keys) so probe and build
// keys hash equally.
inline std::string make_int64_compound_hasher_src(std::string const& function_name,
                                                  unsigned int column_a,
                                                  unsigned int column_b)
{
  std::string const a = std::to_string(column_a);
  std::string const b = std::to_string(column_b);
  std::string src     = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int )" +
                        function_name + R"((ColumnLayout const* cols,
                                                 void const* shared_base,
                                                 unsigned int local_idx,
                                                 unsigned int global_idx) {
)";
  src +=
    "  unsigned int hash = xxhash32(static_cast<unsigned long long>("
    "decode_for_bitpack_staged_data<long long>(cols, shared_base, " +
    a + ", local_idx)), 0u);\n";
  src +=
    "  hash = xxhash32(static_cast<unsigned long long>("
    "decode_for_bitpack_staged_data<long long>(cols, shared_base, " +
    b + ", local_idx)), hash);\n";
  src += "  return hash;\n}\n";
  return src;
}

// Single-column INT64 equality predicate in logical (left, right) order, resolving each side's
// position list when present.
inline std::string make_eq_predicate_src_legacy(unsigned int left_col, unsigned int right_col)
{
  std::string const lc = std::to_string(left_col);
  std::string const rc = std::to_string(right_col);
  std::string src      = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
)";
  src += "  unsigned int const* left_pos  = column_pos_list(left_columns, " + lc + ");\n";
  src += "  unsigned int const left_row   = left_pos ? left_pos[left_row_idx] : left_row_idx;\n";
  src += "  unsigned int const* right_pos = column_pos_list(right_columns, " + rc + ");\n";
  src +=
    "  unsigned int const right_row  = right_pos ? right_pos[right_row_idx] : right_row_idx;\n";
  src += "  auto const* left_keys  = static_cast<long long const*>(column_data(left_columns, " +
         lc + "));\n";
  src += "  auto const* right_keys = static_cast<long long const*>(column_data(right_columns, " +
         rc + "));\n";
  src += "  return left_keys[left_row] == right_keys[right_row];\n}\n";
  return src;
}

// Single-column INT64 equality predicate on the distinct-key probe kernel's dual-index ABI. The
// left (probe) key is read from global at the absolute row -- through the column's position list
// when `left_resolve_pos_list` is set; the right (build) key comes from the materialized (dense)
// concatenated build at the absolute build row.
inline std::string make_eq_predicate_src(unsigned int left_col,
                                         unsigned int right_col,
                                         bool left_resolve_pos_list)
{
  std::string const lc = std::to_string(left_col);
  std::string const rc = std::to_string(right_col);
  std::string src      = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
)";
  src += "  auto const* left_keys = static_cast<long long const*>(column_data(left_cols, " + lc +
         "));\n";
  src += "  long long const left_key = left_keys[";
  src += left_resolve_pos_list ? "column_pos_list(left_cols, " + lc + ")[left_global_idx]"
                               : "left_global_idx";
  src += "];\n";
  src += "  auto const* right_keys = static_cast<long long const*>(column_data(right_cols, " + rc +
         "));\n";
  src += "  return left_key == right_keys[right_row_idx];\n}\n";
  return src;
}

// Compound equality predicate (left.a == right.a AND left.b == right.b, all INT64) on the
// distinct-key probe kernel's dual-index ABI, for FOR-bitpacked left key columns. join3 always
// TMA-preloads both key columns, so the left keys are decoded from the staged shared tile via
// `decode_for_bitpack_staged_data`; the right keys come from the uncompressed, materialized
// (dense) concatenated build.
inline std::string make_compound_eq_predicate_src(unsigned int left_a,
                                                  unsigned int right_a,
                                                  unsigned int left_b,
                                                  unsigned int right_b)
{
  std::string const la = std::to_string(left_a);
  std::string const ra = std::to_string(right_a);
  std::string const lb = std::to_string(left_b);
  std::string const rb = std::to_string(right_b);
  std::string src      = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
)";
  src +=
    "  long long const la_key = decode_for_bitpack_staged_data<long long>(left_cols, "
    "left_shared, " +
    la + ", left_local_idx);\n";
  src +=
    "  auto const* ra_keys = static_cast<long long const*>(column_data(right_cols, " + ra + "));\n";
  src += "  if (la_key != ra_keys[right_row_idx]) { return false; }\n";
  src +=
    "  long long const lb_key = decode_for_bitpack_staged_data<long long>(left_cols, "
    "left_shared, " +
    lb + ", left_local_idx);\n";
  src +=
    "  auto const* rb_keys = static_cast<long long const*>(column_data(right_cols, " + rb + "));\n";
  src += "  return lb_key == rb_keys[right_row_idx];\n}\n";
  return src;
}

// p_name like '%green%': true when "green" occurs as a substring. The part scan feeds the filter
// dense rows, so no position-list resolution is needed here.
inline std::string const part_filter_src = R"q9(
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
  unsigned short const length = string_length(word);
  char const target[] = {'g', 'r', 'e', 'e', 'n'};
  if (length < sizeof(target)) { return false; }
  char const* chars = string_chars(word, column_varlen(cols, 1));
  for (unsigned short start = 0; start + sizeof(target) <= length; ++start) {
    bool matched = true;
    for (unsigned short offset = 0; offset < sizeof(target); ++offset) {
      if (chars[start + offset] != target[offset]) {
        matched = false;
        break;
      }
    }
    if (matched) { return true; }
  }
  return false;
}
)q9";

// Group by (n_name, year(o_orderdate)), aggregate sum(amount).
inline std::string const local_groupby_hasher_src = R"q9(
#include <dbcompiler/nvrtc/datetime.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  unsigned long long const name_word =
    static_cast<unsigned long long const*>(column_data(cols, 6))[global_idx];
  unsigned int hash = xxhash32_string(name_word, column_varlen(cols, 6), 0u);
  int const order_year =
    year_from_epoch_days(static_cast<int const*>(column_data(cols, 1))[global_idx]);
  return xxhash32(static_cast<unsigned int>(order_year), hash);
}
)q9";

inline std::string const local_groupby_comparator_src = R"q9(
#include <dbcompiler/nvrtc/datetime.cuh>
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  if (!string_column_equal(
        lhs_cols, 6, lhs_global_idx, rhs_cols, 6, rhs_global_idx)) {
    return false;
  }
  auto const* lhs_dates = static_cast<int const*>(column_data(lhs_cols, 1));
  auto const* rhs_dates = static_cast<int const*>(column_data(rhs_cols, 1));
  int const lhs_year = year_from_epoch_days(lhs_dates[lhs_global_idx]);
  int const rhs_year = year_from_epoch_days(rhs_dates[rhs_global_idx]);
  return lhs_year == rhs_year;
}
)q9";

// sum(amount): the state is a single int64 accumulator (scale-4 fixed point).
inline std::string const sum_init_src = R"q9(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)q9";

inline std::string const local_update_src = R"q9(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  // Amount inputs (cols 2-5) are left late-materialized -- only the groupby key columns are
  // materialized -- so resolve each column's position list before indexing. They can carry
  // independent lists; column_pos_list returns nullptr for an already-dense column.
  unsigned int const* pos2 = column_pos_list(cols, 2);
  unsigned int const* pos3 = column_pos_list(cols, 3);
  unsigned int const* pos4 = column_pos_list(cols, 4);
  unsigned int const* pos5 = column_pos_list(cols, 5);
  unsigned int const row2 = pos2 ? pos2[global_idx] : global_idx;
  unsigned int const row3 = pos3 ? pos3[global_idx] : global_idx;
  unsigned int const row4 = pos4 ? pos4[global_idx] : global_idx;
  unsigned int const row5 = pos5 ? pos5[global_idx] : global_idx;
  long long const extendedprice =
    static_cast<long long const*>(column_data(cols, 2))[row2];
  long long const discount =
    static_cast<long long const*>(column_data(cols, 3))[row3];
  long long const quantity =
    static_cast<long long const*>(column_data(cols, 4))[row4];
  long long const supplycost =
    static_cast<long long const*>(column_data(cols, 5))[row5];
  // extendedprice * (1 - discount) - supplycost * quantity, in scale-4 fixed point: each operand is
  // a scale-2 raw integer, (100 - discount) represents (1 - discount) at scale 2, so both products
  // are scale 4.
  long long const amount = extendedprice * (100 - discount) - supplycost * quantity;
  atomicAdd(reinterpret_cast<unsigned long long*>(state), static_cast<unsigned long long>(amount));
}
)q9";

// Local extract: copy the materialized n_name StringView word into output key column 0, the
// extracted year into output key column 1, and the partial sum into output column 2. The operator's
// varlen fixup compacts the long-string bytes the copied word still references.
inline std::string const local_extract_src = R"q9(
#include <dbcompiler/nvrtc/datetime.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  auto const* name_in =
    static_cast<unsigned long long const*>(column_data(input_cols, 6));
  auto const* dates_in = static_cast<int const*>(column_data(input_cols, 1));
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    name_in[input_global_idx];
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    static_cast<long long>(year_from_epoch_days(dates_in[input_global_idx]));
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] =
    *static_cast<long long const*>(state);
}
)q9";

// Global stage: the input is the local partial output [n_name(0), o_year(1), partial_sum(2)]. The
// year is already extracted, so the global fragments read it directly.
inline std::string const global_groupby_hasher_src = R"q9(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  unsigned long long const name_word =
    static_cast<unsigned long long const*>(column_data(cols, 0))[global_idx];
  unsigned int hash = xxhash32_string(name_word, column_varlen(cols, 0), 0u);
  long long const order_year =
    static_cast<long long const*>(column_data(cols, 1))[global_idx];
  return xxhash32(static_cast<unsigned int>(order_year), hash);
}
)q9";

inline std::string const global_groupby_comparator_src = R"q9(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  if (!string_column_equal(
        lhs_cols, 0, lhs_global_idx, rhs_cols, 0, rhs_global_idx)) {
    return false;
  }
  auto const* lhs_years = static_cast<long long const*>(column_data(lhs_cols, 1));
  auto const* rhs_years = static_cast<long long const*>(column_data(rhs_cols, 1));
  return lhs_years[lhs_global_idx] == rhs_years[rhs_global_idx];
}
)q9";

inline std::string const global_update_src = R"q9(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  long long const partial =
    static_cast<long long const*>(column_data(cols, 2))[global_idx];
  atomicAdd(reinterpret_cast<unsigned long long*>(state), static_cast<unsigned long long>(partial));
}
)q9";

// Global extract: write a packed (chunk_idx, row_idx) reference for the string key (resolved
// against the stored partial chunks by the operator's varlen gather), copy the year, and write the
// sum.
inline std::string const global_extract_src = R"q9(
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
    static_cast<long long const*>(column_data(input_cols, 1))[input_global_idx];
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] =
    *static_cast<long long const*>(state);
}
)q9";

}  // namespace q9_compressed

/// Constructs the Q9-compressed containers with the same sources as
/// queries/tpch_q9_compressed.cpp.
inline std::vector<NamedContainer> make_q9_compressed_containers()
{
  using dbcompiler::NvrtcSource;
  namespace q9c = q9_compressed;
  std::vector<NamedContainer> containers;
  // One build-right hasher on column 0, shared in the query by the three dimension builds (part,
  // supplier, nation) and the fan-out build_join3, so it is compiled once here as well.
  containers.push_back({"q9c/right_build",
                        std::make_unique<dbcompiler::JoinBuildCodeContainer>(
                          NvrtcSource{make_int64_join_hasher_src_legacy("row_hash_right", 0u, true),
                                      "row_hash_right.cu"},
                          dbcompiler::JoinBuildSide::right)});
  // Compound build-right hasher on (ps_suppkey, ps_partkey) for build_join2.
  containers.push_back(
    {"q9c/join2_build",
     std::make_unique<dbcompiler::JoinBuildCodeContainer>(
       NvrtcSource{q9c::make_int64_compound_hasher_src_legacy("row_hash_right", 0u, 1u),
                   "row_hash_right.cu"},
       dbcompiler::JoinBuildSide::right)});
  containers.push_back({"q9c/part_filter",
                        std::make_unique<dbcompiler::FilterCodeContainer>(
                          NvrtcSource{q9c::part_filter_src, "part_filter.cu"})});
  // join1 probes the partsupp scan (dense); join2 probes join1's late-materialized output; join5
  // probes join4's late-materialized output. join3's fragments decode the always-preloaded
  // FOR-bitpacked keys from the staged shared tile. The fragments bake in those layouts.
  containers.push_back(
    {"q9c/join1_probe",
     std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
       NvrtcSource{make_int64_join_hasher_src("row_hash_left", 1u, /*resolve_pos_list=*/false),
                   "row_hash_left.cu"},
       NvrtcSource{q9c::make_eq_predicate_src(
                     /*ps_partkey=*/1u, /*p_partkey=*/0u, /*left_resolve_pos_list=*/false),
                   "row_predicate.cu"})});
  containers.push_back(
    {"q9c/join2_probe",
     std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
       NvrtcSource{make_int64_join_hasher_src("row_hash_left", 0u, /*resolve_pos_list=*/true),
                   "row_hash_left.cu"},
       NvrtcSource{q9c::make_eq_predicate_src(
                     /*ps_suppkey=*/0u, /*s_suppkey=*/0u, /*left_resolve_pos_list=*/true),
                   "row_predicate.cu"})});
  containers.push_back(
    {"q9c/join3_probe",
     std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
       NvrtcSource{q9c::make_int64_compound_hasher_src("row_hash_left", 0u, 1u),
                   "row_hash_left.cu"},
       NvrtcSource{q9c::make_compound_eq_predicate_src(
                     /*l_suppkey=*/0u, /*ps_suppkey=*/0u, /*l_partkey=*/1u, /*ps_partkey=*/1u),
                   "row_predicate.cu"})});
  containers.push_back(
    {"q9c/join4_probe",
     std::make_unique<dbcompiler::GenericInnerJoinProbeCodeContainer>(
       NvrtcSource{make_int64_join_hasher_src_legacy("row_hash_left", 0u, true),
                   "row_hash_left.cu"},
       NvrtcSource{q9c::make_eq_predicate_src_legacy(/*o_orderkey=*/0u, /*l_orderkey=*/0u),
                   "row_predicate.cu"})});
  containers.push_back(
    {"q9c/join5_probe",
     std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
       NvrtcSource{make_int64_join_hasher_src("row_hash_left", 6u, /*resolve_pos_list=*/true),
                   "row_hash_left.cu"},
       NvrtcSource{q9c::make_eq_predicate_src(
                     /*s_nationkey=*/6u, /*n_nationkey=*/0u, /*left_resolve_pos_list=*/true),
                   "row_predicate.cu"})});
  containers.push_back({"q9c/local_groupby",
                        std::make_unique<dbcompiler::LocalGroupbyCodeContainer>(
                          NvrtcSource{q9c::local_groupby_hasher_src, "row_hash.cu"},
                          NvrtcSource{q9c::local_groupby_comparator_src, "row_equal.cu"},
                          NvrtcSource{q9c::sum_init_src, "aggregate_init.cu"},
                          NvrtcSource{q9c::local_update_src, "aggregate_update.cu"},
                          NvrtcSource{q9c::local_extract_src, "aggregate_extract.cu"})});
  containers.push_back({"q9c/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          NvrtcSource{q9c::global_groupby_hasher_src, "row_hash.cu"},
                          NvrtcSource{q9c::global_groupby_comparator_src, "row_equal.cu"},
                          NvrtcSource{q9c::sum_init_src, "aggregate_init.cu"},
                          NvrtcSource{q9c::global_update_src, "aggregate_update.cu"},
                          NvrtcSource{q9c::global_extract_src, "aggregate_extract.cu"})});
  return containers;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q21 RLE fragments (from queries/tpch_q21_rle.cpp). lineitem's l_orderkey is RLE encoded,
// so the EXISTS and NOT EXISTS self-join probes consume it run by run.
// ------------------------------------------------------------------------------------------

namespace q21_rle {

inline std::string const hash_right_col0_src =
  make_int64_join_hasher_src_legacy("row_hash_right", 0u, /*resolve_pos_list=*/false);
inline std::string const hash_left_col0_src =
  make_int64_join_hasher_src_legacy("row_hash_left", 0u, /*resolve_pos_list=*/true);
inline std::string const hash_left_col1_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash_left(ColumnLayout const* cols,
                                                  void const* shared_base,
                                                  unsigned int local_idx,
                                                  unsigned int global_idx) {
  long long const key =
    decode_for_bitpack_staged_data<long long>(cols, shared_base, 1u, local_idx);
  return xxhash32(static_cast<unsigned long long>(key), 0u);
}
)";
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

// supplier (left) inner join nation (right): s_nationkey (left col 2) == n_nationkey (right col 0).
inline std::string const supplier_nation_predicate_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
  long long const s_nationkey =
    static_cast<long long const*>(column_data(left_cols, 2))[left_global_idx];
  auto const* n_nationkey = static_cast<long long const*>(column_data(right_cols, 0));
  return s_nationkey == n_nationkey[right_row_idx];
}
)";

// lineitem (left) inner join supplier (right): l_suppkey (left col 1) == s_suppkey (right col 0),
// with the l1 predicate l_receiptdate (left col 3) > l_commitdate (left col 2) fused in. l_orderkey
// (col 0) stays RLE encoded through this join (decoded later by the materialize step); this
// predicate does not read col 0.
inline std::string const lineitem_supplier_predicate_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
  long long const l_suppkey =
    decode_for_bitpack_staged_data<long long>(left_cols, left_shared, 1u, left_local_idx);
  auto const* s_suppkey = static_cast<long long const*>(column_data(right_cols, 0));
  if (l_suppkey != s_suppkey[right_row_idx]) { return false; }
  int const l_commitdate =
    decode_for_bitpack_staged_data<int>(left_cols, left_shared, 2u, left_local_idx);
  int const l_receiptdate =
    decode_for_bitpack_staged_data<int>(left_cols, left_shared, 3u, left_local_idx);
  return l_receiptdate > l_commitdate;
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
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool rle_probe_residual(ColumnLayout const* build_cols,
                                              unsigned int build_row,
                                              ColumnLayout const* probe_cols,
                                              unsigned int probe_row) {
  auto const* l1_suppkey = static_cast<long long const*>(column_data(build_cols, 1));
  long long const l2_suppkey =
    decode_for_bitpack_global_data<long long>(probe_cols, 1u, probe_row);
  return l1_suppkey[build_row] != l2_suppkey;
}
)";

inline std::string const not_exists_rle_residual_src = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool rle_probe_residual(ColumnLayout const* build_cols,
                                              unsigned int build_row,
                                              ColumnLayout const* probe_cols,
                                              unsigned int probe_row) {
  auto const* l1_suppkey = static_cast<long long const*>(column_data(build_cols, 1));
  long long const l3_suppkey =
    decode_for_bitpack_global_data<long long>(probe_cols, 1u, probe_row);
  if (l1_suppkey[build_row] == l3_suppkey) { return false; }
  int const l3_commitdate = decode_for_bitpack_global_data<int>(probe_cols, 2u, probe_row);
  int const l3_receiptdate = decode_for_bitpack_global_data<int>(probe_cols, 3u, probe_row);
  return l3_receiptdate > l3_commitdate;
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

}  // namespace q21_rle

/// Constructs the Q21-RLE containers with the same sources as queries/tpch_q21_rle.cpp.
inline std::vector<NamedContainer> make_q21_rle_containers()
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
  return containers;
}

}  // namespace tpch_jit
