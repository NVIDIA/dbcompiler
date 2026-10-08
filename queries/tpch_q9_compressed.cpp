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

/*
-- TPC-H Query 9
select
        nation,
        o_year,
        sum(amount) as sum_profit
from
        (
                select
                        n_name as nation,
                        extract(year from o_orderdate) as o_year,
                        l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity as amount
                from
                        part, supplier, lineitem, partsupp, orders, nation
                where
                        s_suppkey = l_suppkey
                        and ps_suppkey = l_suppkey
                        and ps_partkey = l_partkey
                        and p_partkey = l_partkey
                        and o_orderkey = l_orderkey
                        and s_nationkey = n_nationkey
                        and p_name like '%green%'
        ) as profit
group by
        nation, o_year
order by
        nation, o_year desc

This implementation compresses each lineitem join key according to how the pipeline consumes it.
l_suppkey and l_partkey use whole-column FOR bit packing; join3 stages their packed payloads and
decodes them from shared memory. l_orderkey uses RLE with LINEAR-encoded run values. After join3
selects matching rows, the pipeline gather-decodes only those l_orderkey values before building the
next hash table.

orders.o_orderkey also uses LINEAR. The orders scan is dense, so join4 reads the encoded column
directly from its generated hasher and equality predicate instead of materializing it first. The
generic join has separate counting and emitting passes, and each pass decodes the probe key.

part.p_partkey also uses LINEAR and is gather-decoded after the p_name filter. supplier.s_suppkey
uses LINEAR too, and nothing narrows that scan, so the materialize ahead of the build decodes the
column whole.
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/project.hpp>
#include <dbcompiler/operator/result_emitter.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// Rows per loaded catalog partition; the in-memory scan emits one partition per chunk.
constexpr dbcompiler::SizeType load_chunk_rows = 200'000'000;

// All join keys are INT64. The single-column hasher source builder is shared via helper.hpp.
// Build-side keys are materialized before every build, so build fragments read dense data; each
// probe fragment states whether its input is dense (a fresh scan) or late-materialized (a join
// output carrying a position list): the raw-string hashers through a flag, the built fragments
// through their column descriptors.
using dbcompiler::CodecSpec;
using dbcompiler::ColumnDescriptor;
using dbcompiler::ColumnEncoding;
using dbcompiler::DataType;
using dbcompiler::delta_bitpack_spec;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;
using dbcompiler::linear_spec;
using dbcompiler::plain_spec;
using dbcompiler::rle_spec;
using dbcompiler::SizeType;
using dbcompiler::queries::ColumnEncodingPolicy;
using dbcompiler::queries::make_int64_join_hasher_src;

// -----------------------------------------------------------------------------------------------
// Per-stage column descriptors.
//
// Each set names the columns one stage's fragments see, in column order. A join probe emits every
// output column late-materialized, composing the matched rows into each column's position list
// (`compose_table_pos_list`), so a probe's output stays position-list-backed until a
// MaterializeOperator resolves it. Those lists are plain uint32 index buffers, so
// `pos_list_compression` is `NONE` throughout. A fresh table scan and a resolved (materialized)
// column are dense, and its data buffer carries whatever codec `register_and_load_tpch` was given
// for that column in main -- l_suppkey and l_partkey are FOR-bitpacked, l_orderkey is RLE, and
// p_partkey, s_suppkey, and o_orderkey are LINEAR.
// -----------------------------------------------------------------------------------------------

/// The part scan feeding the p_name filter: LINEAR p_partkey(0), p_name(1).
std::vector<ColumnDescriptor> part_scan_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = linear_spec()},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// join1's probe input: the partsupp scan, ps_suppkey(0), ps_partkey(1), ps_supplycost(2), dense
/// and uncompressed.
std::vector<ColumnDescriptor> partsupp_scan_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}}};
}

/// join2's probe input: join1's output, the same three partsupp columns, each now carrying join1's
/// matched-row position list.
std::vector<ColumnDescriptor> join1_output_descriptors()
{
  return {
    ColumnDescriptor{.type = DataType{DataType::INT64}, .has_pos_list = true},
    ColumnDescriptor{.type = DataType{DataType::INT64}, .has_pos_list = true},
    ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}, .has_pos_list = true}};
}

/// join3's dense lineitem input. Its descriptors use the same RLE spec selected for ingestion.
std::vector<ColumnDescriptor> lineitem_scan_descriptors(
  std::shared_ptr<CodecSpec const> const& orderkey_spec)
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = orderkey_spec},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}}};
}

/// join3 TMA-preloads the FOR-bitpacked compound probe key, so its fragments decode those two
/// columns from the staged shared tile instead of reading global memory.
std::vector<SizeType> const join3_preload_columns = {0u, 1u};

/// Describes join4's output as consumed by join5: o_orderkey(0), o_orderdate(1), and build_join3's
/// payload columns l_extendedprice(2), l_discount(3), l_quantity(4), ps_supplycost(5), and
/// s_nationkey(6). The generic join preserves the source buffers and attaches matched-row position
/// lists instead of copying values, so every column has a position list.
///
/// join5 reads only s_nationkey. Although o_orderkey remains backed by a LINEAR buffer, describing
/// that unused column as plain is safe: plain and LINEAR are both single-node codecs, so they
/// assign the same slots to o_orderkey and every column that follows it.
std::vector<ColumnDescriptor> join4_output_descriptors()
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

/// build_part's concatenated build table: materialized p_partkey(0).
std::vector<ColumnDescriptor> build_part_descriptors()
{ return {ColumnDescriptor{.type = DataType{DataType::INT64}}}; }

/// build_supplier's concatenated build table: s_suppkey(0), s_nationkey(1), both resolved dense by
/// the materialize ahead of the build.
std::vector<ColumnDescriptor> build_supplier_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

/// build_join2's concatenated build table: ps_suppkey(0), ps_partkey(1), ps_supplycost(2),
/// s_nationkey(3), all resolved dense by the materialize ahead of the build and all uncompressed.
std::vector<ColumnDescriptor> build_join2_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

/// build_nation's concatenated build table: n_nationkey(0), n_name(1), straight from the nation
/// scan and therefore dense.
std::vector<ColumnDescriptor> build_nation_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// The local groupby's input: join5's output projected to o_orderkey(0), o_orderdate(1),
/// l_extendedprice(2), l_discount(3), l_quantity(4), ps_supplycost(5), n_name(6). The materialize
/// ahead of the groupby resolves the two group-key columns (o_orderdate and n_name) to dense; the
/// amount inputs and the dead o_orderkey keep the join position lists.
std::vector<ColumnDescriptor> local_groupby_descriptors()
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

/// The local groupby's output, which the global stage reads: nation(0), o_year(1),
/// partial_sum_profit(2). A groupby writes a freshly built dense table.
std::vector<ColumnDescriptor> partial_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/4}}};
}

// Compound (two-column) INT64 probe hasher on the distinct-key probe kernel's dual-index ABI, for
// FOR-bitpacked probe key columns. join3 always TMA-preloads both key columns, so each key is
// decoded from the staged shared tile via `decode_for_bitpack_staged_data`. Hashes the same value
// as `make_int64_compound_hasher_src` (over the uncompressed build keys) so probe and build
// keys hash equally.
dbcompiler::NvrtcSource make_int64_compound_hasher_src(std::string const& function_name,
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

// Single-column INT64 equality predicate on the distinct-key probe kernel's dual-index ABI. The
// left (probe) key is read at the absolute row, through the column's position list when its
// descriptor declares one; the right (build) key comes from the materialized (dense) concatenated
// build at the absolute build row.
dbcompiler::NvrtcSource make_eq_predicate_src(std::vector<ColumnDescriptor> left_descriptors,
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
// distinct-key probe kernel's dual-index ABI. The left descriptors and preload set route the probe
// keys -- for join3 that is a FOR-bitpack decode out of the staged shared tile -- while the right
// keys come from the uncompressed, materialized (dense) concatenated build. The conjuncts
// short-circuit, so the second key pair is read inline rather than bound: it decodes only for the
// rows the first pair kept.
dbcompiler::NvrtcSource make_compound_eq_predicate_src(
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
  // The second key pair is declared inside the predicate rather than bound, so it loads only for
  // the rows the first pair matched.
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
dbcompiler::NvrtcSource make_part_filter_source()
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

// ---------------------------------------------------------------------------------------------
// Group by (n_name, year(o_orderdate)), aggregate sum(amount).
// ---------------------------------------------------------------------------------------------

dbcompiler::NvrtcSource make_local_groupby_hasher_source()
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

dbcompiler::NvrtcSource make_local_groupby_comparator_source()
{
  FragmentBuilder builder{FragmentKind::row_equal};
  builder.set_columns(FragmentSide::primary, local_groupby_descriptors())
    .set_columns(FragmentSide::secondary, local_groupby_descriptors())
    .add_include("<dbcompiler/nvrtc/datetime.cuh>")
    .add_include("<dbcompiler/nvrtc/row_comparator.cuh>");
  // The n_name comparison rejects most candidate pairs, so the two dates are read inline rather
  // than bound: they load only for the pairs whose nation matched.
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

// sum(amount): the state is a single int64 accumulator (scale-4 fixed point). The init fragment
// touches no input column, so it stays plain source.
std::string const sum_init_src = R"q9(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)q9";

// The amount inputs (cols 2-5) are left late-materialized -- only the groupby key columns are
// materialized -- so each binding gathers through its own position list, resolved at compile time
// from the descriptors.
dbcompiler::NvrtcSource make_local_update_source()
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
dbcompiler::NvrtcSource make_local_extract_source()
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, local_groupby_descriptors())
    .set_output_columns(partial_descriptors())
    .add_include("<dbcompiler/nvrtc/datetime.cuh>")
    .bind("name", 6)
    .bind("order_date", 1);
  return builder
    .set_body(std::format(
      R"(  {0} = name;
  {1} = static_cast<long long>(year_from_epoch_days(order_date));
  {2} = *static_cast<long long const*>(state);)",
      builder.output_expression(0),
      builder.output_expression(1),
      builder.output_expression(2)))
    .render("aggregate_extract.cu");
}

// Global stage: the input is the local partial output [n_name(0), o_year(1), partial_sum(2)]. The
// year is already extracted, so the global fragments read it directly.
dbcompiler::NvrtcSource make_global_groupby_hasher_source()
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

dbcompiler::NvrtcSource make_global_groupby_comparator_source()
{
  FragmentBuilder builder{FragmentKind::row_equal};
  builder.set_columns(FragmentSide::primary, partial_descriptors())
    .set_columns(FragmentSide::secondary, partial_descriptors())
    .add_include("<dbcompiler/nvrtc/row_comparator.cuh>");
  builder.bind("lhs_name", 0, FragmentSide::primary).bind("rhs_name", 0, FragmentSide::secondary);
  // The nation comparison rejects most candidate pairs, so the two years are declared inside the
  // comparator rather than bound: they load only for the pairs whose nation matched.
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

dbcompiler::NvrtcSource make_global_update_source()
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
dbcompiler::NvrtcSource make_global_extract_source()
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, partial_descriptors())
    .set_output_columns(partial_descriptors())
    .bind("order_year", 1);
  return builder
    .set_body(std::format(
      R"(  {0} =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  {1} = order_year;
  {2} = *static_cast<long long const*>(state);)",
      builder.output_expression(0),
      builder.output_expression(1),
      builder.output_expression(2)))
    .render("aggregate_extract.cu");
}

double to_ms(std::chrono::steady_clock::duration duration)
{ return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3; }

}  // namespace

int main(int argc, char** argv)
{
  auto const cmd_arguments = dbcompiler::queries::parse_cmd_arguments(argc, argv);
  if (!cmd_arguments) { return 1; }

  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  dbcompiler::queries::MemoryResources memory_resources =
    dbcompiler::queries::make_query_mr(cmd_arguments->input_location);
  rmm::device_async_resource_ref mr         = memory_resources.scratch;
  rmm::device_async_resource_ref storage_mr = memory_resources.storage;

  using dbcompiler::DataType;
  using dbcompiler::NvrtcSource;

  // All identifier columns use INT64 so every join key hashes as one width.
  auto const& dataset = cmd_arguments->dataset_path;

  // Keep the loader and generated descriptors on the same resolved encoding.
  ColumnEncoding const orderkey_encoding = dbcompiler::queries::resolve_column_encoding(
    ColumnEncodingPolicy{
      .device = ColumnEncoding{.value_spec = rle_spec(linear_spec(), plain_spec())},
      .host   = ColumnEncoding{.value_spec = rle_spec(linear_spec(), delta_bitpack_spec())}},
    cmd_arguments->input_location);

  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "part",
    {"p_partkey", "p_name"},
    {dbcompiler::queries::tpch_table_path(dataset, "part.parquet")},
    {ColumnEncoding{.value_spec = linear_spec()}, ColumnEncoding{}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "supplier",
    {"s_suppkey", "s_nationkey"},
    {dbcompiler::queries::tpch_table_path(dataset, "supplier.parquet")},
    {ColumnEncoding{.value_spec = linear_spec()}, ColumnEncoding{}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "partsupp",
    {"ps_suppkey", "ps_partkey", "ps_supplycost"},
    {dbcompiler::queries::tpch_table_path(dataset, "partsupp.parquet")},
    {ColumnEncoding{}, ColumnEncoding{}, ColumnEncoding{}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_suppkey", "l_partkey", "l_orderkey", "l_extendedprice", "l_discount", "l_quantity"},
    {dbcompiler::queries::tpch_table_path(dataset, "lineitem.parquet")},
    // FOR-bitpack the join3 key and use RLE with LINEAR run values for l_orderkey. Payload columns
    // remain plain.
    {ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     orderkey_encoding,
     ColumnEncoding{},
     ColumnEncoding{},
     ColumnEncoding{}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "orders",
    {"o_orderkey", "o_orderdate"},
    {dbcompiler::queries::tpch_table_path(dataset, "orders.parquet")},
    {ColumnEncoding{.value_spec = linear_spec()}, ColumnEncoding{}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "nation",
    {"n_nationkey", "n_name"},
    {dbcompiler::queries::tpch_table_path(dataset, "nation.parquet")},
    {ColumnEncoding{}, ColumnEncoding{}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  // Output schema: nation (STRING), o_year (INT64), sum_profit (DECIMAL64 scale 4).
  std::vector<DataType> const key_column_types  = {DataType{DataType::STRING},
                                                   DataType{DataType::INT64}};
  std::vector<DataType> const agg_column_types  = {DataType{DataType::DECIMAL64, /*scale=*/4}};
  constexpr dbcompiler::SizeType sum_state_size = sizeof(int64_t);

  dbcompiler::initialize_nvrtc_compiler();
  auto const jit_start = std::chrono::steady_clock::now();

  // One build-right hasher on column 0, shared by the three dimension builds (part, supplier,
  // nation) and the fan-out build_join3 (whose l_orderkey key sits at column 0 after the projection
  // in its pipeline below).
  // Every fragment below reads only a table's leading INT64 join key (and,
  // for the compound build hasher, the second one). A leading dense column always lands in slot 0
  // and the next in slot 1, so the minimal descriptor list here resolves the same slots the full
  // table shape would -- which is why these do not need each build's complete schema.
  dbcompiler::JoinBuildCodeContainer right_build_col0_code(
    NvrtcSource{make_int64_join_hasher_src(
                  "row_hash_right", {ColumnDescriptor{.type = DataType{DataType::INT64}}}, 0u),
                "row_hash_right.cu"},
    dbcompiler::JoinBuildSide::right);
  // Compound build-right hasher on (ps_suppkey, ps_partkey) for build_join2.
  dbcompiler::JoinBuildCodeContainer build_join2_code(
    make_int64_compound_hasher_src("row_hash_right",
                                   {ColumnDescriptor{.type = DataType{DataType::INT64}},
                                    ColumnDescriptor{.type = DataType{DataType::INT64}}},
                                   {},
                                   0u,
                                   1u),
    dbcompiler::JoinBuildSide::right);
  dbcompiler::FilterCodeContainer part_filter_code(make_part_filter_source());

  // join1 probes the partsupp scan (dense); join2 probes join1's late-materialized output; join5
  // probes join4's late-materialized output. join3's fragments decode the always-preloaded
  // FOR-bitpacked keys from the staged shared tile. The fragments bake in those layouts.
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer join1_code(
    NvrtcSource{make_int64_join_hasher_src("row_hash_left", partsupp_scan_descriptors(), 1u),
                "row_hash_left.cu"},
    make_eq_predicate_src(partsupp_scan_descriptors(),
                          build_part_descriptors(),
                          /*ps_partkey=*/1u,
                          /*p_partkey=*/0u));
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer join2_code(
    NvrtcSource{make_int64_join_hasher_src("row_hash_left", join1_output_descriptors(), 0u),
                "row_hash_left.cu"},
    make_eq_predicate_src(join1_output_descriptors(),
                          build_supplier_descriptors(),
                          /*ps_suppkey=*/0u,
                          /*s_suppkey=*/0u));
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer join3_code(
    make_int64_compound_hasher_src("row_hash_left",
                                   lineitem_scan_descriptors(orderkey_encoding.value_spec),
                                   join3_preload_columns,
                                   /*l_suppkey=*/0u,
                                   /*l_partkey=*/1u),
    make_compound_eq_predicate_src(lineitem_scan_descriptors(orderkey_encoding.value_spec),
                                   join3_preload_columns,
                                   build_join2_descriptors(),
                                   /*l_suppkey=*/0u,
                                   /*ps_suppkey=*/0u,
                                   /*l_partkey=*/1u,
                                   /*ps_partkey=*/1u));
  ColumnDescriptor const orders_key_descriptor{.type       = DataType{DataType::INT64},
                                               .value_spec = linear_spec()};
  dbcompiler::GenericInnerJoinProbeCodeContainer join4_code(
    NvrtcSource{make_int64_join_hasher_src("row_hash_left", {orders_key_descriptor}, 0u),
                "row_hash_left.cu"},
    make_eq_predicate_src({orders_key_descriptor},
                          {ColumnDescriptor{.type = DataType{DataType::INT64}}},
                          /*o_orderkey=*/0u,
                          /*l_orderkey=*/0u));
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer join5_code(
    NvrtcSource{make_int64_join_hasher_src("row_hash_left", join4_output_descriptors(), 6u),
                "row_hash_left.cu"},
    make_eq_predicate_src(join4_output_descriptors(),
                          build_nation_descriptors(),
                          /*s_nationkey=*/6u,
                          /*n_nationkey=*/0u));

  dbcompiler::LocalGroupbyCodeContainer local_code(make_local_groupby_hasher_source(),
                                                   make_local_groupby_comparator_source(),
                                                   NvrtcSource{sum_init_src, "aggregate_init.cu"},
                                                   make_local_update_source(),
                                                   make_local_extract_source());
  dbcompiler::GlobalGroupbyCodeContainer global_code(make_global_groupby_hasher_source(),
                                                     make_global_groupby_comparator_source(),
                                                     NvrtcSource{sum_init_src, "aggregate_init.cu"},
                                                     make_global_update_source(),
                                                     make_global_extract_source());

  dbcompiler::queries::compile_in_parallel({&right_build_col0_code,
                                            &build_join2_code,
                                            &part_filter_code,
                                            &join1_code,
                                            &join2_code,
                                            &join3_code,
                                            &join4_code,
                                            &join5_code,
                                            &local_code,
                                            &global_code});

  auto const jit_end = std::chrono::steady_clock::now();

  // build_nation owns the n_name bytes the result references, so it outlives the loop for the
  // untimed parquet conversion below.
  std::unique_ptr<dbcompiler::JoinBuildConcatenateOperator> build_nation_holder;
  std::unique_ptr<dbcompiler::Table> result;
  // join3's TMA tile depth (rows/tile); override with Q9_TILE_ROWS for sweeps. Default 1024: at the
  // default 128 the per-tile barrier/staging overhead makes the compressed+preload path ~10% slower
  // than uncompressed, but at 512-1024 it amortizes and the bit-packing bandwidth win takes over
  // (fastest at 1024 on SF100, ~4% faster than uncompressed; it regresses again by 2048 as the
  // larger shared tile lowers occupancy).
  static constexpr dbcompiler::SizeType default_join3_tile_rows = 1024;
  char const* const tile_rows_env                               = std::getenv("Q9_TILE_ROWS");
  dbcompiler::SizeType const join3_tile_rows =
    tile_rows_env != nullptr ? static_cast<dbcompiler::SizeType>(std::atoi(tile_rows_env))
                             : default_join3_tile_rows;
  auto const exec_ms = dbcompiler::queries::time_runs(
    /*num_runs=*/5, /*query_id=*/"TPC-H Q9 compressed", [&] {
      using dbcompiler::DistinctKeyInnerJoinProbeOperator;
      using dbcompiler::FilterOperator;
      using dbcompiler::GenericInnerJoinProbeOperator;
      using dbcompiler::GlobalGroupbyResultOperator;
      using dbcompiler::JoinBuildConcatenateOperator;
      using dbcompiler::LocalGroupbyOperator;
      using dbcompiler::MaterializeOperator;
      using dbcompiler::Operator;
      using dbcompiler::ProjectOperator;
      using dbcompiler::ResultEmission;
      using dbcompiler::ResultEmitter;
      using dbcompiler::TableScanOperator;

      std::unique_ptr<JoinBuildConcatenateOperator> build_nation(new JoinBuildConcatenateOperator(
        &right_build_col0_code, {1u}, {DataType{DataType::STRING}}, /*bloom=*/true));
      {
        // After scan: n_nationkey(0), n_name(1).
        TableScanOperator scan(&catalog, "nation", {0u, 1u});
        Operator* pipeline[] = {&scan, build_nation.get()};
        // Build a hash map keyed by n_nationkey.
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      JoinBuildConcatenateOperator build_part(&right_build_col0_code, {}, {}, /*bloom=*/true);
      {
        // After scan: p_partkey(0), p_name(1).
        TableScanOperator scan(&catalog, "part", {0u, 1u});
        MaterializeOperator relocate_part_name(
          /*relocation_requests=*/
          {{.column_idx = 1u, .buffers = dbcompiler::data_buffer | dbcompiler::varlen_buffer}},
          /*materialize_requests=*/{});
        // After filter p_name like '%green%': p_partkey(0), p_name(1).
        FilterOperator filter(&part_filter_code);
        // After project: p_partkey(0).
        ProjectOperator project({0u});
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {
          &scan, &relocate_part_name, &filter, &project, &materialize, &build_part};
        // Build a hash map keyed by p_partkey.
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      JoinBuildConcatenateOperator build_supplier(
        &right_build_col0_code, {1u}, {DataType{DataType::INT64}}, /*bloom=*/true);
      {
        // After scan: s_suppkey(0), s_nationkey(1).
        TableScanOperator scan(&catalog, "supplier", {0u, 1u});
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u, 1u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&scan, &materialize, &build_supplier};
        // Build a hash map keyed by s_suppkey.
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      JoinBuildConcatenateOperator build_join2(
        &build_join2_code,
        {2u, 3u},  // ps_supplycost(2), s_nationkey(3)
        {DataType{DataType::DECIMAL64, /*scale=*/2}, DataType{DataType::INT64}},
        /*bloom=*/true);
      {
        // After scan: ps_suppkey(0), ps_partkey(1), ps_supplycost(2).
        TableScanOperator scan(&catalog, "partsupp", {0u, 1u, 2u});
        // After join1: ps_suppkey(0), ps_partkey(1), ps_supplycost(2).
        DistinctKeyInnerJoinProbeOperator join1(&join1_code, &build_part);
        // After join2: ps_suppkey(0), ps_partkey(1), ps_supplycost(2), s_nationkey(3).
        DistinctKeyInnerJoinProbeOperator join2(&join2_code, &build_supplier);
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/dbcompiler::build_materialize_requests(
            {0u, 1u, 2u, 3u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&scan, &join1, &join2, &materialize, &build_join2};
        // Build a hash map keyed by (ps_suppkey, ps_partkey).
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      JoinBuildConcatenateOperator build_join3(
        &right_build_col0_code,
        // l_extendedprice(1), l_discount(2), l_quantity(3), ps_supplycost(4), s_nationkey(5)
        {1u, 2u, 3u, 4u, 5u},
        {DataType{DataType::DECIMAL64, /*scale=*/2},
         DataType{DataType::DECIMAL64, /*scale=*/2},
         DataType{DataType::DECIMAL64, /*scale=*/2},
         DataType{DataType::DECIMAL64, /*scale=*/2},
         DataType{DataType::INT64}},
        /*bloom=*/true);
      {
        // After scan: l_suppkey(0), l_partkey(1), l_orderkey(2), l_extendedprice(3),
        // l_discount(4), l_quantity(5).
        TableScanOperator scan(&catalog, "lineitem", {0u, 1u, 2u, 3u, 4u, 5u});
        // After join3: l_suppkey(0), l_partkey(1), l_orderkey(2), l_extendedprice(3),
        // l_discount(4), l_quantity(5), ps_supplycost(6), s_nationkey(7).
        DistinctKeyInnerJoinProbeOperator join3(&join3_code, &build_join2, join3_tile_rows);
        // After project: l_orderkey(0), l_extendedprice(1), l_discount(2), l_quantity(3),
        // ps_supplycost(4), s_nationkey(5). The dead compound key l_suppkey/l_partkey is dropped.
        ProjectOperator project({2u, 3u, 4u, 5u, 6u, 7u});
        // Gather-decode l_orderkey before build_join3 hashes it.
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&scan, &join3, &project, &materialize, &build_join3};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      GlobalGroupbyResultOperator global_groupby(
        &global_code, sum_state_size, {0u, 1u}, key_column_types, agg_column_types, false);
      {
        // After scan: o_orderkey(0), o_orderdate(1).
        TableScanOperator scan(&catalog, "orders", {0u, 1u});
        // After join4: o_orderkey(0), o_orderdate(1), l_extendedprice(2), l_discount(3),
        // l_quantity(4), ps_supplycost(5), s_nationkey(6).
        GenericInnerJoinProbeOperator join4(&join4_code, &build_join3);
        // After join5: o_orderkey(0), o_orderdate(1), l_extendedprice(2), l_discount(3),
        // l_quantity(4), ps_supplycost(5), s_nationkey(6), n_name(7).
        DistinctKeyInnerJoinProbeOperator join5(&join5_code, build_nation.get());
        // After project: o_orderkey(0), o_orderdate(1), l_extendedprice(2), l_discount(3),
        // l_quantity(4), ps_supplycost(5), n_name(6). The dead s_nationkey (col 6) is dropped.
        ProjectOperator project({0u, 1u, 2u, 3u, 4u, 5u, 7u});
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {1u, 6u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        // After local_groupby: nation(0), o_year(1), partial_sum_profit(2).
        LocalGroupbyOperator local_groupby(
          &local_code, sum_state_size, {6u, 0u}, key_column_types, agg_column_types);
        Operator* pipeline[] = {
          &scan, &join4, &join5, &project, &materialize, &local_groupby, &global_groupby};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      // ORDER BY nation ASC, o_year DESC.
      // After emit_groupby: nation(0), o_year(1), sum_profit(2).
      ResultEmitter emit_groupby(&global_groupby, ResultEmission::transfer);
      // After global_sort: nation(0), o_year(1), sum_profit(2).
      dbcompiler::PrecompiledGlobalSortOperator global_sort(
        {{.column_idx = 0}, {.column_idx = 1, .ascending = false}});
      Operator* sort_pipeline[] = {&emit_groupby, &global_sort};
      dbcompiler::execute_single_thread(sort_pipeline, stream, mr);

      result              = global_sort.release_result();
      build_nation_holder = std::move(build_nation);
      stream.synchronize();
    });

  dbcompiler::queries::write_table_to_parquet(std::move(result),
                                              "tpch_q9_compressed.parquet",
                                              {"nation", "o_year", "sum_profit"},
                                              stream,
                                              mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
