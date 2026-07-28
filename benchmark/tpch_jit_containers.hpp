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
// code-container factories mirroring the compressed query binaries (tpch_q1_compressed,
// tpch_q4_compressed, tpch_q6_for_bitpack, tpch_q9_compressed, tpch_q21_rle). Container names are
// prefixed with their query (e.g. "q21rle/global_groupby"). Descriptor-based fragments are built
// through `FragmentBuilder` from the same descriptors the query files declare.

#include <dbcompiler/codegen/fragment_builder.hpp>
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
#include <format>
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
                                              std::vector<dbcompiler::ColumnDescriptor> descriptors,
                                              dbcompiler::SizeType column_idx)
{
  return dbcompiler::FragmentBuilder{dbcompiler::FragmentKind::row_hash}
    .set_entry_name(function_name)
    .set_columns(dbcompiler::FragmentSide::primary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("key", column_idx)
    .set_body("  return xxhash32(static_cast<unsigned long long>(key), 0u);")
    .render_source();
}

// ------------------------------------------------------------------------------------------
// TPC-H Q1 compressed fragments (from queries/tpch_q1_compressed.cpp). The lineitem columns are
// DICT_FOR_BITPACK / FOR_BITPACK encoded, so the local-stage fragments decode staged packed data.
// ------------------------------------------------------------------------------------------

namespace q1_compressed {

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;
using dbcompiler::NvrtcSource;

/// The projected lineitem columns the local groupby stage reads. `DICT_FOR_BITPACK` leaves the
/// dictionary values uncompressed in the data buffer and FOR-bitpacks the codes into a position
/// list, so cols 0-2 gather through a FOR-bitpacked position list; cols 3-6 are whole-column
/// FOR-bitpacked in place.
inline std::vector<ColumnDescriptor> lineitem_descriptors()
{
  return {ColumnDescriptor{.type          = DataType{DataType::STRING},
                           .has_pos_list  = true,
                           .pos_list_spec = for_bitpack_spec()},
          ColumnDescriptor{.type          = DataType{DataType::STRING},
                           .has_pos_list  = true,
                           .pos_list_spec = for_bitpack_spec()},
          ColumnDescriptor{.type          = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .has_pos_list  = true,
                           .pos_list_spec = for_bitpack_spec()},
          ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()}};
}

/// The local groupby's output, which the global groupby stage reads.
inline std::vector<ColumnDescriptor> partial_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/4}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/4}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

inline std::vector<dbcompiler::SizeType> const mapping_preload_columns   = {0u, 1u, 6u};
inline std::vector<dbcompiler::SizeType> const aggregate_preload_columns = {2u, 3u, 4u, 5u};

inline std::string const agg_state_decl = R"(struct AggState {
  long long sum_qty;
  long long sum_base_price;
  long long sum_disc_price;
  long long sum_charge;
  long long sum_discount;
  long long count_order;
};)";

// The init fragment touches no input columns, so it is plain source rather than a built fragment.
inline std::string const init_src = R"(
struct AggState {
  long long sum_qty;
  long long sum_base_price;
  long long sum_disc_price;
  long long sum_charge;
  long long sum_discount;
  long long count_order;
};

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

inline NvrtcSource make_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, lineitem_descriptors(), mapping_preload_columns)
    .bind("shipdate", 6)
    .set_body("  return shipdate <= 10471;")
    .render("filter_predicate.cu");
}

inline NvrtcSource make_hasher_source(std::vector<ColumnDescriptor> descriptors,
                                      std::vector<dbcompiler::SizeType> preload_columns)
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_columns(FragmentSide::primary, std::move(descriptors), std::move(preload_columns))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("returnflag", 0)
    .bind("linestatus", 1)
    .set_body(R"(  unsigned int const hash = xxhash32_string(returnflag, returnflag_chars, 0u);
  return xxhash32_string(linestatus, linestatus_chars, hash);)")
    .render("row_hash.cu");
}

inline NvrtcSource make_comparator_source(std::vector<ColumnDescriptor> descriptors,
                                          std::vector<dbcompiler::SizeType> preload_columns)
{
  return FragmentBuilder{FragmentKind::row_equal}
    .set_columns(FragmentSide::primary, descriptors, std::move(preload_columns))
    .set_columns(FragmentSide::secondary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_comparator.cuh>")
    .bind("lhs_returnflag", 0, FragmentSide::primary)
    .bind("lhs_linestatus", 1, FragmentSide::primary)
    .bind("rhs_returnflag", 0, FragmentSide::secondary)
    .bind("rhs_linestatus", 1, FragmentSide::secondary)
    .set_body(
      R"(  return string_view_equal(lhs_returnflag, lhs_returnflag_chars,
                           rhs_returnflag, rhs_returnflag_chars) &&
         string_view_equal(lhs_linestatus, lhs_linestatus_chars,
                           rhs_linestatus, rhs_linestatus_chars);)")
    .render("row_equal.cu");
}

inline NvrtcSource make_local_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, lineitem_descriptors(), aggregate_preload_columns)
    .add_preamble(agg_state_decl)
    .bind("quantity", 2)
    .bind("extendedprice", 3)
    .bind("discount", 4)
    .bind("tax", 5)
    .set_body(R"(  auto* aggregate = static_cast<AggState*>(state);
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
  atomicAdd(reinterpret_cast<unsigned long long*>(&aggregate->count_order), 1ULL);)")
    .render("aggregate_update.cu");
}

inline NvrtcSource make_global_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .add_preamble(agg_state_decl)
    .bind("sum_qty", 2)
    .bind("sum_base_price", 3)
    .bind("sum_disc_price", 4)
    .bind("sum_charge", 5)
    .bind("sum_discount", 6)
    .bind("count_order", 7)
    .set_body(R"(  auto* aggregate = static_cast<AggState*>(state);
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
            static_cast<unsigned long long>(count_order));)")
    .render("aggregate_update.cu");
}

inline NvrtcSource make_local_extract_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_extract}
    .set_columns(FragmentSide::primary, lineitem_descriptors())
    .add_preamble(agg_state_decl)
    .bind("returnflag", 0)
    .bind("linestatus", 1)
    .set_body(
      R"(  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    returnflag;
  static_cast<unsigned long long*>(column_data(output_columns, 1))[output_row_idx] =
    linestatus;

  auto const* aggregate = static_cast<AggState const*>(state);
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] = aggregate->sum_qty;
  static_cast<long long*>(column_data(output_columns, 3))[output_row_idx] =
    aggregate->sum_base_price;
  static_cast<long long*>(column_data(output_columns, 4))[output_row_idx] =
    aggregate->sum_disc_price;
  static_cast<long long*>(column_data(output_columns, 5))[output_row_idx] = aggregate->sum_charge;
  static_cast<long long*>(column_data(output_columns, 6))[output_row_idx] = aggregate->sum_discount;
  static_cast<long long*>(column_data(output_columns, 7))[output_row_idx] =
    aggregate->count_order;)")
    .render("aggregate_extract.cu");
}

inline NvrtcSource make_global_extract_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_extract}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .add_preamble(agg_state_decl)
    .set_body(
      R"(  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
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
  static_cast<long long*>(column_data(output_columns, 9))[output_row_idx] = count_order;)")
    .render("aggregate_extract.cu");
}

}  // namespace q1_compressed

/// Constructs the Q1-compressed containers with the same sources as queries/tpch_q1_compressed.cpp.
inline std::vector<NamedContainer> make_q1_compressed_containers()
{
  using dbcompiler::NvrtcSource;
  namespace q1c = q1_compressed;
  std::vector<NamedContainer> containers;
  containers.push_back(
    {"q1c/local_groupby",
     std::make_unique<dbcompiler::LocalGroupbyCodeContainer>(
       q1c::make_hasher_source(q1c::lineitem_descriptors(), q1c::mapping_preload_columns),
       q1c::make_comparator_source(q1c::lineitem_descriptors(), q1c::mapping_preload_columns),
       NvrtcSource{q1c::init_src, "aggregate_init.cu"},
       q1c::make_local_update_source(),
       q1c::make_local_extract_source(),
       q1c::make_filter_source(),
       /*use_preagg=*/true,
       /*use_dict_preagg=*/true)});
  containers.push_back({"q1c/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          q1c::make_hasher_source(q1c::partial_descriptors(), {}),
                          q1c::make_comparator_source(q1c::partial_descriptors(), {}),
                          NvrtcSource{q1c::init_src, "aggregate_init.cu"},
                          q1c::make_global_update_source(),
                          q1c::make_global_extract_source())});
  return containers;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q4-compressed fragments (from queries/tpch_q4_compressed.cpp). o_orderkey and o_orderdate
// are FOR-bitpacked; lineitem's l_orderkey is RLE and consumed run by run by the probe kernel.
// ------------------------------------------------------------------------------------------

namespace q4_compressed {

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;
using dbcompiler::NvrtcSource;
using dbcompiler::plain_spec;
using dbcompiler::rle_spec;

/// The projected orders columns as the loader ingested them: o_orderkey and o_orderdate are
/// whole-column FOR-bitpacked, o_orderpriority is plain.
inline std::vector<ColumnDescriptor> orders_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

inline std::vector<dbcompiler::SizeType> const filter_preload_columns = {1u};

/// The single o_orderpriority column the local groupby stage reads, dense after the materialize.
inline std::vector<ColumnDescriptor> groupby_key_descriptors()
{ return {ColumnDescriptor{.type = DataType{DataType::STRING}}}; }

/// The local groupby's output: the string group key followed by the partial count.
inline std::vector<ColumnDescriptor> partial_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

/// The probed lineitem scan. `l_orderkey` (col 0) is whole-column RLE and is consumed run by run by
/// the probe kernel itself, never by this fragment.
inline std::vector<ColumnDescriptor> lineitem_probe_descriptors()
{
  return {ColumnDescriptor{.type       = DataType{DataType::INT64},
                           .value_spec = rle_spec(plain_spec(), plain_spec())},
          ColumnDescriptor{.type = DataType{DataType::DATE}},
          ColumnDescriptor{.type = DataType{DataType::DATE}}};
}

inline NvrtcSource make_orders_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, orders_descriptors(), filter_preload_columns)
    .bind("orderdate", 1)
    .set_body("  return orderdate >= 8582 && orderdate < 8674;")
    .render("orders_filter.cu");
}

// Build-side hasher on o_orderkey: the legacy interleaved `void**` ABI, which is not the builder's.
inline std::string const orderkey_build_hasher_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash_left(void const* const* columns, unsigned int row_idx) {
  auto const* keys = static_cast<unsigned long long const*>(column_data(columns, 0));
  return xxhash32(keys[row_idx], 0u);
}
)";

// Probe-side run hasher: reads no column, so it stays plain source.
inline std::string const rle_probe_hash_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_hash(long long run_value) {
  return xxhash32(static_cast<unsigned long long>(run_value), 0u);
}
)";

inline NvrtcSource make_rle_probe_residual_source()
{
  return FragmentBuilder{FragmentKind::rle_probe_residual}
    .set_columns(FragmentSide::secondary, lineitem_probe_descriptors())
    .bind("commitdate", 1, FragmentSide::secondary)
    .bind("receiptdate", 2, FragmentSide::secondary)
    .set_body("  return commitdate < receiptdate;")
    .render("rle_probe_residual.cu");
}

inline NvrtcSource make_hasher_source(std::vector<ColumnDescriptor> descriptors)
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_columns(FragmentSide::primary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("orderpriority", 0)
    .set_body("  return xxhash32_string(orderpriority, orderpriority_chars, 0u);")
    .render("row_hash.cu");
}

inline NvrtcSource make_comparator_source(std::vector<ColumnDescriptor> descriptors)
{
  return FragmentBuilder{FragmentKind::row_equal}
    .set_columns(FragmentSide::primary, descriptors)
    .set_columns(FragmentSide::secondary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_comparator.cuh>")
    .bind("lhs_orderpriority", 0, FragmentSide::primary)
    .bind("rhs_orderpriority", 0, FragmentSide::secondary)
    .set_body(
      R"(  return string_view_equal(lhs_orderpriority, lhs_orderpriority_chars,
                           rhs_orderpriority, rhs_orderpriority_chars);)")
    .render("row_equal.cu");
}

inline std::string const count_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

inline NvrtcSource make_local_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, groupby_key_descriptors())
    .set_body("  atomicAdd(reinterpret_cast<unsigned long long*>(state), 1ULL);")
    .render("aggregate_update.cu");
}

inline NvrtcSource make_global_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .bind("partial", 1)
    .set_body(R"(  atomicAdd(reinterpret_cast<unsigned long long*>(state),
            static_cast<unsigned long long>(partial));)")
    .render("aggregate_update.cu");
}

inline NvrtcSource make_local_extract_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_extract}
    .set_columns(FragmentSide::primary, groupby_key_descriptors())
    .bind("orderpriority", 0)
    .set_body(
      R"(  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    orderpriority;
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    *static_cast<long long const*>(state);)")
    .render("aggregate_extract.cu");
}

inline NvrtcSource make_global_extract_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_extract}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .set_body(
      R"(  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    *static_cast<long long const*>(state);)")
    .render("aggregate_extract.cu");
}

}  // namespace q4_compressed

/// Constructs the Q4-compressed containers with the same sources as
/// queries/tpch_q4_compressed.cpp.
inline std::vector<NamedContainer> make_q4_compressed_containers()
{
  using dbcompiler::NvrtcSource;
  namespace q4c = q4_compressed;
  std::vector<NamedContainer> containers;
  containers.push_back(
    {"q4c/orders_filter",
     std::make_unique<dbcompiler::FilterCodeContainer>(q4c::make_orders_filter_source())});
  containers.push_back({"q4c/join_build",
                        std::make_unique<dbcompiler::JoinBuildCodeContainer>(
                          NvrtcSource{q4c::orderkey_build_hasher_src, "row_hash_left.cu"},
                          dbcompiler::JoinBuildSide::left)});
  containers.push_back({"q4c/rle_semi_join_probe",
                        std::make_unique<dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer>(
                          NvrtcSource{q4c::rle_probe_hash_src, "rle_probe_hash.cu"},
                          q4c::make_rle_probe_residual_source())});
  containers.push_back({"q4c/local_groupby",
                        std::make_unique<dbcompiler::LocalGroupbyCodeContainer>(
                          q4c::make_hasher_source(q4c::groupby_key_descriptors()),
                          q4c::make_comparator_source(q4c::groupby_key_descriptors()),
                          NvrtcSource{q4c::count_init_src, "aggregate_init.cu"},
                          q4c::make_local_update_source(),
                          q4c::make_local_extract_source())});
  containers.push_back({"q4c/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          q4c::make_hasher_source(q4c::partial_descriptors()),
                          q4c::make_comparator_source(q4c::partial_descriptors()),
                          NvrtcSource{q4c::count_init_src, "aggregate_init.cu"},
                          q4c::make_global_update_source(),
                          q4c::make_global_extract_source())});
  return containers;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q6 FOR-bitpack fragments (from queries/tpch_q6_for_bitpack.cpp). All four lineitem
// columns are FOR-bitpacked; the filter and update decode staged or global packed data.
// ------------------------------------------------------------------------------------------

namespace q6_for_bitpack {

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;
using dbcompiler::NvrtcSource;

/// The projected lineitem columns, every one whole-column FOR-bitpacked.
inline std::vector<ColumnDescriptor> lineitem_descriptors()
{
  return {ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()}};
}

/// The filter columns are staged; l_extendedprice (col 1) stays in global memory.
inline std::vector<dbcompiler::SizeType> const preload_columns = {0u, 2u, 3u};

inline NvrtcSource make_filter_source()
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, lineitem_descriptors(), preload_columns)
    .bind("ship_date", 3);
  // Conjuncts run most-selective first, so discount and quantity are declared inside the predicate
  // rather than bound: they decode only for the rows shipdate kept.
  return builder
    .set_body(std::format("  if (ship_date < 8766 || ship_date > 9130) {{ return false; }}\n"
                          "\n"
                          "{}"
                          "  if (discount < 5 || discount > 7) {{ return false; }}\n"
                          "\n"
                          "{}"
                          "  return quantity < 2400;",
                          builder.declare("discount", 2),
                          builder.declare("quantity", 0)))
    .render("filter_predicate.cu");
}

inline std::string const init_src = R"(
extern "C" __device__ void aggregate_init(void* aggregate) {
  *static_cast<long long*>(aggregate) = 0;
}
)";

inline NvrtcSource make_update_source()
{
  return FragmentBuilder{FragmentKind::reduce_aggregate_update}
    .set_columns(FragmentSide::primary, lineitem_descriptors(), preload_columns)
    .bind("discount", 2)
    .bind("extendedprice", 1)
    .set_body("  *static_cast<long long*>(aggregate) += extendedprice * discount;")
    .render("aggregate_update.cu");
}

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
                          q6c::make_update_source(),
                          NvrtcSource{q6c::merge_src, "aggregate_merge.cu"},
                          NvrtcSource{q6c::extract_src, "aggregate_extract.cu"},
                          q6c::make_filter_source())});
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
using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;
using dbcompiler::NvrtcSource;
using dbcompiler::SizeType;

inline std::vector<ColumnDescriptor> part_scan_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

inline std::vector<ColumnDescriptor> partsupp_scan_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}}};
}

inline std::vector<ColumnDescriptor> join1_output_descriptors()
{
  return {
    ColumnDescriptor{.type = DataType{DataType::INT64}, .has_pos_list = true},
    ColumnDescriptor{.type = DataType{DataType::INT64}, .has_pos_list = true},
    ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}, .has_pos_list = true}};
}

inline std::vector<ColumnDescriptor> lineitem_scan_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}}};
}

inline std::vector<SizeType> const join3_preload_columns = {0u, 1u};

inline std::vector<ColumnDescriptor> join4_output_descriptors()
{
  ColumnDescriptor const amount_column{.type         = DataType{DataType::DECIMAL64, /*scale=*/2},
                                       .has_pos_list = true};
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .has_pos_list = true},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .has_pos_list = true},
          amount_column,
          amount_column,
          amount_column,
          amount_column,
          ColumnDescriptor{.type = DataType{DataType::INT64}, .has_pos_list = true}};
}

inline std::vector<ColumnDescriptor> build_part_descriptors()
{ return {ColumnDescriptor{.type = DataType{DataType::INT64}}}; }

inline std::vector<ColumnDescriptor> build_supplier_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

inline std::vector<ColumnDescriptor> build_join2_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

inline std::vector<ColumnDescriptor> build_nation_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

inline std::vector<ColumnDescriptor> local_groupby_descriptors()
{
  ColumnDescriptor const amount_column{.type         = DataType{DataType::DECIMAL64, /*scale=*/2},
                                       .has_pos_list = true};
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .has_pos_list = true},
          ColumnDescriptor{.type = DataType{DataType::DATE}},
          amount_column,
          amount_column,
          amount_column,
          amount_column,
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

inline std::vector<ColumnDescriptor> partial_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/4}}};
}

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

inline NvrtcSource make_int64_compound_hasher_source(std::string const& function_name,
                                                     std::vector<ColumnDescriptor> descriptors,
                                                     std::vector<SizeType> preload_columns,
                                                     SizeType column_a,
                                                     SizeType column_b)
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_entry_name(function_name)
    .set_columns(FragmentSide::primary, std::move(descriptors), std::move(preload_columns))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("key_a", column_a)
    .bind("key_b", column_b)
    .set_body(
      "  unsigned int const hash = xxhash32(static_cast<unsigned long long>(key_a), 0u);\n"
      "  return xxhash32(static_cast<unsigned long long>(key_b), hash);")
    .render("row_hash_left.cu");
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
inline NvrtcSource make_eq_predicate_source(std::vector<ColumnDescriptor> left_descriptors,
                                            std::vector<ColumnDescriptor> right_descriptors,
                                            SizeType left_col,
                                            SizeType right_col)
{
  return FragmentBuilder{FragmentKind::join_row_predicate}
    .set_columns(FragmentSide::primary, std::move(left_descriptors))
    .set_columns(FragmentSide::secondary, std::move(right_descriptors))
    .bind("left_key", left_col, FragmentSide::primary)
    .bind("right_key", right_col, FragmentSide::secondary)
    .set_body("  return left_key == right_key;")
    .render("row_predicate.cu");
}

// Compound equality predicate (left.a == right.a AND left.b == right.b, all INT64) on the
// distinct-key probe kernel's dual-index ABI, for FOR-bitpacked left key columns. join3 always
// TMA-preloads both key columns, so the left keys are decoded from the staged shared tile via
// `decode_for_bitpack_staged_data`; the right keys come from the uncompressed, materialized
// (dense) concatenated build.
inline NvrtcSource make_compound_eq_predicate_source(
  std::vector<ColumnDescriptor> left_descriptors,
  std::vector<SizeType> left_preload_columns,
  std::vector<ColumnDescriptor> right_descriptors,
  SizeType left_a,
  SizeType right_a,
  SizeType left_b,
  SizeType right_b)
{
  FragmentBuilder builder{FragmentKind::join_row_predicate};
  builder
    .set_columns(
      FragmentSide::primary, std::move(left_descriptors), std::move(left_preload_columns))
    .set_columns(FragmentSide::secondary, std::move(right_descriptors));
  builder.bind("la_key", left_a, FragmentSide::primary)
    .bind("ra_key", right_a, FragmentSide::secondary);
  return builder
    .set_body(std::format("  if (la_key != ra_key) {{ return false; }}\n"
                          "{}"
                          "{}"
                          "  return lb_key == rb_key;",
                          builder.declare("lb_key", left_b, FragmentSide::primary),
                          builder.declare("rb_key", right_b, FragmentSide::secondary)))
    .render("row_predicate.cu");
}

// p_name like '%green%': true when "green" occurs as a substring. The part scan feeds the filter
// dense rows, so the bound word is read straight from the data buffer.
inline NvrtcSource make_part_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, part_scan_descriptors())
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("name", 1)
    .set_body(R"(  unsigned short const length = string_length(name);
  char const target[] = {'g', 'r', 'e', 'e', 'n'};
  if (length < sizeof(target)) { return false; }
  char const* chars = string_chars(name, name_chars);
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
  return false;)")
    .render("part_filter.cu");
}

// Group by (n_name, year(o_orderdate)), aggregate sum(amount).
inline NvrtcSource make_local_groupby_hasher_source()
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_columns(FragmentSide::primary, local_groupby_descriptors())
    .add_include("<dbcompiler/nvrtc/datetime.cuh>")
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("name", 6)
    .bind("order_date", 1)
    .set_body(R"(  unsigned int const hash = xxhash32_string(name, name_chars, 0u);
  int const order_year = year_from_epoch_days(order_date);
  return xxhash32(static_cast<unsigned int>(order_year), hash);)")
    .render("row_hash.cu");
}

inline NvrtcSource make_local_groupby_comparator_source()
{
  FragmentBuilder builder{FragmentKind::row_equal};
  builder.set_columns(FragmentSide::primary, local_groupby_descriptors())
    .set_columns(FragmentSide::secondary, local_groupby_descriptors())
    .add_include("<dbcompiler/nvrtc/datetime.cuh>")
    .add_include("<dbcompiler/nvrtc/row_comparator.cuh>");
  return builder.bind("lhs_name", 6, FragmentSide::primary)
    .bind("rhs_name", 6, FragmentSide::secondary)
    .set_body(
      "  if (!string_view_equal(lhs_name, lhs_name_chars, rhs_name, rhs_name_chars)) {\n"
      "    return false;\n"
      "  }\n"
      "  int const lhs_year = year_from_epoch_days(" +
      builder.value_expression(1, FragmentSide::primary) +
      ");\n"
      "  int const rhs_year = year_from_epoch_days(" +
      builder.value_expression(1, FragmentSide::secondary) +
      ");\n"
      "  return lhs_year == rhs_year;")
    .render("row_equal.cu");
}

// sum(amount): the state is a single int64 accumulator (scale-4 fixed point).
inline std::string const sum_init_src = R"q9(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)q9";

inline NvrtcSource make_local_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, local_groupby_descriptors())
    .bind("extendedprice", 2)
    .bind("discount", 3)
    .bind("quantity", 4)
    .bind("supplycost", 5)
    // extendedprice * (1 - discount) - supplycost * quantity, in scale-4 fixed point: each operand
    // is a scale-2 raw integer, (100 - discount) represents (1 - discount) at scale 2, so both
    // products are scale 4.
    .set_body(
      R"(  long long const amount = extendedprice * (100 - discount) - supplycost * quantity;
  atomicAdd(reinterpret_cast<unsigned long long*>(state),
            static_cast<unsigned long long>(amount));)")
    .render("aggregate_update.cu");
}

// Local extract: copy the materialized n_name StringView word into output key column 0, the
// extracted year into output key column 1, and the partial sum into output column 2. The operator's
// varlen fixup compacts the long-string bytes the copied word still references.
inline NvrtcSource make_local_extract_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_extract}
    .set_columns(FragmentSide::primary, local_groupby_descriptors())
    .add_include("<dbcompiler/nvrtc/datetime.cuh>")
    .bind("name", 6)
    .bind("order_date", 1)
    .set_body(
      R"(  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] = name;
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    static_cast<long long>(year_from_epoch_days(order_date));
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] =
    *static_cast<long long const*>(state);)")
    .render("aggregate_extract.cu");
}

// Global stage: the input is the local partial output [n_name(0), o_year(1), partial_sum(2)]. The
// year is already extracted, so the global fragments read it directly.
inline NvrtcSource make_global_groupby_hasher_source()
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("name", 0)
    .bind("order_year", 1)
    .set_body(R"(  unsigned int const hash = xxhash32_string(name, name_chars, 0u);
  return xxhash32(static_cast<unsigned int>(order_year), hash);)")
    .render("row_hash.cu");
}

inline NvrtcSource make_global_groupby_comparator_source()
{
  FragmentBuilder builder{FragmentKind::row_equal};
  builder.set_columns(FragmentSide::primary, partial_descriptors())
    .set_columns(FragmentSide::secondary, partial_descriptors())
    .add_include("<dbcompiler/nvrtc/row_comparator.cuh>");
  builder.bind("lhs_name", 0, FragmentSide::primary).bind("rhs_name", 0, FragmentSide::secondary);
  return builder
    .set_body(std::format(
      "  if (!string_view_equal(lhs_name, lhs_name_chars, rhs_name, rhs_name_chars)) {{\n"
      "    return false;\n"
      "  }}\n"
      "{}"
      "{}"
      "  return lhs_year == rhs_year;",
      builder.declare("lhs_year", 1, FragmentSide::primary),
      builder.declare("rhs_year", 1, FragmentSide::secondary)))
    .render("row_equal.cu");
}

inline NvrtcSource make_global_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .bind("partial", 2)
    .set_body(R"(  atomicAdd(reinterpret_cast<unsigned long long*>(state),
            static_cast<unsigned long long>(partial));)")
    .render("aggregate_update.cu");
}

// Global extract: write a packed (chunk_idx, row_idx) reference for the string key (resolved
// against the stored partial chunks by the operator's varlen gather), copy the year, and write the
// sum.
inline NvrtcSource make_global_extract_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_extract}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .bind("order_year", 1)
    .set_body(
      R"(  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] = order_year;
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] =
    *static_cast<long long const*>(state);)")
    .render("aggregate_extract.cu");
}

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
  containers.push_back(
    {"q9c/part_filter",
     std::make_unique<dbcompiler::FilterCodeContainer>(q9c::make_part_filter_source())});
  // join1 probes the partsupp scan (dense); join2 probes join1's late-materialized output; join5
  // probes join4's late-materialized output. join3's fragments decode the always-preloaded
  // FOR-bitpacked keys from the staged shared tile. The fragments bake in those layouts.
  containers.push_back({"q9c/join1_probe",
                        std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
                          NvrtcSource{make_int64_join_hasher_src(
                                        "row_hash_left", q9c::partsupp_scan_descriptors(), 1u),
                                      "row_hash_left.cu"},
                          q9c::make_eq_predicate_source(q9c::partsupp_scan_descriptors(),
                                                        q9c::build_part_descriptors(),
                                                        /*ps_partkey=*/1u,
                                                        /*p_partkey=*/0u))});
  containers.push_back(
    {"q9c/join2_probe",
     std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
       NvrtcSource{make_int64_join_hasher_src("row_hash_left", q9c::join1_output_descriptors(), 0u),
                   "row_hash_left.cu"},
       q9c::make_eq_predicate_source(q9c::join1_output_descriptors(),
                                     q9c::build_supplier_descriptors(),
                                     /*ps_suppkey=*/0u,
                                     /*s_suppkey=*/0u))});
  containers.push_back({"q9c/join3_probe",
                        std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
                          q9c::make_int64_compound_hasher_source("row_hash_left",
                                                                 q9c::lineitem_scan_descriptors(),
                                                                 q9c::join3_preload_columns,
                                                                 /*l_suppkey=*/0u,
                                                                 /*l_partkey=*/1u),
                          q9c::make_compound_eq_predicate_source(q9c::lineitem_scan_descriptors(),
                                                                 q9c::join3_preload_columns,
                                                                 q9c::build_join2_descriptors(),
                                                                 /*l_suppkey=*/0u,
                                                                 /*ps_suppkey=*/0u,
                                                                 /*l_partkey=*/1u,
                                                                 /*ps_partkey=*/1u))});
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
       NvrtcSource{make_int64_join_hasher_src("row_hash_left", q9c::join4_output_descriptors(), 6u),
                   "row_hash_left.cu"},
       q9c::make_eq_predicate_source(q9c::join4_output_descriptors(),
                                     q9c::build_nation_descriptors(),
                                     /*s_nationkey=*/6u,
                                     /*n_nationkey=*/0u))});
  containers.push_back({"q9c/local_groupby",
                        std::make_unique<dbcompiler::LocalGroupbyCodeContainer>(
                          q9c::make_local_groupby_hasher_source(),
                          q9c::make_local_groupby_comparator_source(),
                          NvrtcSource{q9c::sum_init_src, "aggregate_init.cu"},
                          q9c::make_local_update_source(),
                          q9c::make_local_extract_source())});
  containers.push_back({"q9c/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          q9c::make_global_groupby_hasher_source(),
                          q9c::make_global_groupby_comparator_source(),
                          NvrtcSource{q9c::sum_init_src, "aggregate_init.cu"},
                          q9c::make_global_update_source(),
                          q9c::make_global_extract_source())});
  return containers;
}

// ------------------------------------------------------------------------------------------
// TPC-H Q21 RLE fragments (from queries/tpch_q21_rle.cpp). lineitem's l_orderkey is RLE encoded,
// so the EXISTS and NOT EXISTS self-join probes consume it run by run.
// ------------------------------------------------------------------------------------------

namespace q21_rle {

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;
using dbcompiler::NvrtcSource;
using dbcompiler::plain_spec;
using dbcompiler::rle_spec;

/// nation as the scan projects it: (n_nationkey, n_name).
inline std::vector<ColumnDescriptor> nation_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// supplier as the scan projects it: (s_suppkey, s_name, s_nationkey).
inline std::vector<ColumnDescriptor> supplier_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

/// The lineitem scan. `l_orderkey` (col 0) stays whole-column RLE all the way through the
/// run-oriented probes, which consume it run by run in the kernel rather than through a fragment.
inline std::vector<ColumnDescriptor> lineitem_descriptors()
{
  return {ColumnDescriptor{.type       = DataType{DataType::INT64},
                           .value_spec = rle_spec(plain_spec(), plain_spec())},
          ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()}};
}

/// The l1 candidate table the run-oriented probes are built over, dense by the time they run.
inline std::vector<ColumnDescriptor> l1_candidate_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// The local groupby's input: the single materialized s_name column.
inline std::vector<ColumnDescriptor> s_name_descriptors()
{ return {ColumnDescriptor{.type = DataType{DataType::STRING}}}; }

/// The local groupby's output: the s_name group key followed by the partial count.
inline std::vector<ColumnDescriptor> partial_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

inline std::vector<dbcompiler::SizeType> const lineitem_supplier_preload_columns = {1u, 2u, 3u};

inline std::string const hash_right_col0_src =
  make_int64_join_hasher_src_legacy("row_hash_right", 0u, /*resolve_pos_list=*/false);
inline std::string const hash_left_col0_src =
  make_int64_join_hasher_src_legacy("row_hash_left", 0u, /*resolve_pos_list=*/true);

inline NvrtcSource make_lineitem_suppkey_hasher_source()
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_entry_name("row_hash_left")
    .set_columns(FragmentSide::primary, lineitem_descriptors(), lineitem_supplier_preload_columns)
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("key", 1)
    .set_body("  return xxhash32(static_cast<unsigned long long>(key), 0u);")
    .render("row_hash_left.cu");
}

inline std::string const hash_left_col2_src =
  make_int64_join_hasher_src("row_hash_left", supplier_descriptors(), 2u);

inline NvrtcSource make_nation_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, nation_descriptors())
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("n_name", 1)
    .set_body(
      R"(  char const target[] = {'S', 'A', 'U', 'D', 'I', ' ', 'A', 'R', 'A', 'B', 'I', 'A'};
  if (string_length(n_name) != sizeof(target)) { return false; }
  char const* chars = string_chars(n_name, n_name_chars);
  for (unsigned int i = 0; i < sizeof(target); ++i) {
    if (chars[i] != target[i]) { return false; }
  }
  return true;)")
    .render("nation_filter.cu");
}

inline NvrtcSource make_supplier_nation_predicate_source()
{
  return FragmentBuilder{FragmentKind::join_row_predicate}
    .set_columns(FragmentSide::primary, supplier_descriptors())
    .set_columns(FragmentSide::secondary, nation_descriptors())
    .bind("s_nationkey", 2, FragmentSide::primary)
    .bind("n_nationkey", 0, FragmentSide::secondary)
    .set_body("  return s_nationkey == n_nationkey;")
    .render("row_predicate.cu");
}

inline NvrtcSource make_lineitem_supplier_predicate_source()
{
  FragmentBuilder builder{FragmentKind::join_row_predicate};
  builder
    .set_columns(FragmentSide::primary, lineitem_descriptors(), lineitem_supplier_preload_columns)
    .set_columns(FragmentSide::secondary, supplier_descriptors())
    .bind("l_suppkey", 1, FragmentSide::primary)
    .bind("s_suppkey", 0, FragmentSide::secondary);
  return builder
    .set_body(std::format("  if (l_suppkey != s_suppkey) {{ return false; }}\n"
                          "{}"
                          "{}"
                          "  return l_receiptdate > l_commitdate;",
                          builder.declare("l_commitdate", 2),
                          builder.declare("l_receiptdate", 3)))
    .render("row_predicate.cu");
}

// The lineitem-orders semi-join predicate is on the legacy interleaved ABI.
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

// Hashes one int64 l_orderkey run value; reads no column, so it stays plain source.
inline std::string const orderkey_rle_hash_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_hash(long long run_value) {
  return xxhash32(static_cast<unsigned long long>(run_value), 0u);
}
)";

inline NvrtcSource make_exists_rle_residual_source()
{
  return FragmentBuilder{FragmentKind::rle_probe_residual}
    .set_columns(FragmentSide::primary, l1_candidate_descriptors())
    .set_columns(FragmentSide::secondary, lineitem_descriptors())
    .bind("l1_suppkey", 1, FragmentSide::primary)
    .bind("l2_suppkey", 1, FragmentSide::secondary)
    .set_body("  return l1_suppkey != l2_suppkey;")
    .render("rle_probe_residual.cu");
}

inline NvrtcSource make_not_exists_rle_residual_source()
{
  FragmentBuilder builder{FragmentKind::rle_probe_residual};
  builder.set_columns(FragmentSide::primary, l1_candidate_descriptors())
    .set_columns(FragmentSide::secondary, lineitem_descriptors())
    .bind("l1_suppkey", 1, FragmentSide::primary)
    .bind("l3_suppkey", 1, FragmentSide::secondary);
  return builder
    .set_body(std::format("  if (l1_suppkey == l3_suppkey) {{ return false; }}\n"
                          "{}"
                          "{}"
                          "  return l3_receiptdate > l3_commitdate;",
                          builder.declare("l3_commitdate", 2, FragmentSide::secondary),
                          builder.declare("l3_receiptdate", 3, FragmentSide::secondary)))
    .render("rle_probe_residual.cu");
}

inline NvrtcSource make_groupby_hasher_source(std::vector<ColumnDescriptor> descriptors)
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_columns(FragmentSide::primary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("s_name", 0)
    .set_body("  return xxhash32_string(s_name, s_name_chars, 0u);")
    .render("row_hash.cu");
}

inline NvrtcSource make_groupby_comparator_source(std::vector<ColumnDescriptor> descriptors)
{
  return FragmentBuilder{FragmentKind::row_equal}
    .set_columns(FragmentSide::primary, descriptors)
    .set_columns(FragmentSide::secondary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_comparator.cuh>")
    .bind("lhs_s_name", 0, FragmentSide::primary)
    .bind("rhs_s_name", 0, FragmentSide::secondary)
    .set_body(R"(  return string_view_equal(lhs_s_name, lhs_s_name_chars,
                          rhs_s_name, rhs_s_name_chars);)")
    .render("row_equal.cu");
}

inline std::string const count_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

inline NvrtcSource make_count_local_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, s_name_descriptors())
    .set_body("  atomicAdd(reinterpret_cast<unsigned long long*>(state), 1ULL);")
    .render("aggregate_update.cu");
}

inline NvrtcSource make_count_global_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .bind("partial", 1)
    .set_body(
      "  atomicAdd(reinterpret_cast<unsigned long long*>(state),\n"
      "            static_cast<unsigned long long>(partial));")
    .render("aggregate_update.cu");
}

inline NvrtcSource make_local_groupby_extract_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_extract}
    .set_columns(FragmentSide::primary, s_name_descriptors())
    .bind("s_name", 0)
    .set_body(
      R"(  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    s_name;
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    *static_cast<long long const*>(state);)")
    .render("aggregate_extract.cu");
}

inline NvrtcSource make_global_groupby_extract_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_extract}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .set_body(
      R"(  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    *static_cast<long long const*>(state);)")
    .render("aggregate_extract.cu");
}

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
  containers.push_back(
    {"q21rle/nation_filter",
     std::make_unique<dbcompiler::FilterCodeContainer>(q21r::make_nation_filter_source())});
  containers.push_back({"q21rle/supplier_nation_probe",
                        std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
                          NvrtcSource{q21r::hash_left_col2_src, "row_hash_left.cu"},
                          q21r::make_supplier_nation_predicate_source())});
  containers.push_back({"q21rle/lineitem_supplier_probe",
                        std::make_unique<dbcompiler::DistinctKeyInnerJoinProbeCodeContainer>(
                          q21r::make_lineitem_suppkey_hasher_source(),
                          q21r::make_lineitem_supplier_predicate_source())});
  containers.push_back({"q21rle/exists_probe",
                        std::make_unique<dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer>(
                          NvrtcSource{q21r::orderkey_rle_hash_src, "rle_probe_hash.cu"},
                          q21r::make_exists_rle_residual_source())});
  containers.push_back({"q21rle/orders_semi_probe",
                        std::make_unique<dbcompiler::SemiJoinBuildLeftProbeCodeContainer>(
                          NvrtcSource{q21r::hash_right_col0_src, "row_hash_right.cu"},
                          NvrtcSource{q21r::orders_f_equal_predicate_src, "row_predicate.cu"})});
  containers.push_back({"q21rle/not_exists_probe",
                        std::make_unique<dbcompiler::RleAntiJoinBuildLeftProbeCodeContainer>(
                          NvrtcSource{q21r::orderkey_rle_hash_src, "rle_probe_hash.cu"},
                          q21r::make_not_exists_rle_residual_source())});
  containers.push_back({"q21rle/local_groupby",
                        std::make_unique<dbcompiler::LocalGroupbyCodeContainer>(
                          q21r::make_groupby_hasher_source(q21r::s_name_descriptors()),
                          q21r::make_groupby_comparator_source(q21r::s_name_descriptors()),
                          NvrtcSource{q21r::count_init_src, "aggregate_init.cu"},
                          q21r::make_count_local_update_source(),
                          q21r::make_local_groupby_extract_source())});
  containers.push_back({"q21rle/global_groupby",
                        std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
                          q21r::make_groupby_hasher_source(q21r::partial_descriptors()),
                          q21r::make_groupby_comparator_source(q21r::partial_descriptors()),
                          NvrtcSource{q21r::count_init_src, "aggregate_init.cu"},
                          q21r::make_count_global_update_source(),
                          q21r::make_global_groupby_extract_source())});
  return containers;
}

}  // namespace tpch_jit
