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
-- TPC-H Query 21, run with lineitem's l_orderkey run-length encoded over LINEAR run values.
select
        s_name,
        count(*) as numwait
from
        supplier, lineitem l1, orders, nation
where
        s_suppkey = l1.l_suppkey
        and o_orderkey = l1.l_orderkey
        and o_orderstatus = 'F'
        and l1.l_receiptdate > l1.l_commitdate
        and exists (
                select * from lineitem l2
                where l2.l_orderkey = l1.l_orderkey and l2.l_suppkey <> l1.l_suppkey
        )
        and not exists (
                select * from lineitem l3
                where l3.l_orderkey = l1.l_orderkey and l3.l_suppkey <> l1.l_suppkey
                  and l3.l_receiptdate > l3.l_commitdate
        )
        and s_nationkey = n_nationkey
        and n_name = 'SAUDI ARABIA'
group by s_name
order by numwait desc, s_name
limit 100;

This variant is identical to tpch_q21 except that lineitem's join key (l_orderkey) is stored RLE
encoded and l_suppkey, l_commitdate, and l_receiptdate are FOR-bitpacked. Every lineitem scan keeps
l_orderkey as an RLE blob -- no scan-side whole-column decode. The EXISTS and NOT EXISTS self-join
probes consume the key as runs via run-oriented `RleSemiJoinBuildLeftProbeOperator` /
`RleAntiJoinBuildLeftProbeOperator` probes. The lineitem-supplier inner join TMA-stages and decodes
the three FOR-bitpacked columns, and carries l_orderkey as an RLE payload column with a matched-row
position list. The following `MaterializeOperator` decodes just the matched l_orderkey and
l_suppkey rows (via `Column::materialize`), so no whole-column decode or separate decode operator is
needed. The build, orders semi-join, groupby, and sort stages are unchanged.

Both order keys are referenced against a whole-column line. l_orderkey's RLE run values use LINEAR
because it was the fastest and achieved the highest compression ratio in our comparison, and
orders.o_orderkey uses it too: the orders semi-join scans that key densely and decodes it in its
probe hasher and equality predicate.

supplier.s_suppkey also uses LINEAR and is gather-decoded through the nation join's position list.
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/anti_join.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/result_emitter.hpp>
#include <dbcompiler/operator/rle_anti_join.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>
#include <dbcompiler/operator/semi_join.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// Rows per loaded catalog partition; the in-memory scan emits one partition per chunk.
constexpr dbcompiler::SizeType load_chunk_rows = 200'000'000;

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
using dbcompiler::queries::ColumnEncodingPolicy;

// ---------------------------------------------------------------------------------------------
// Column descriptors, one set per table shape a built fragment reads.
// ---------------------------------------------------------------------------------------------

/// The nation scan: (LINEAR n_nationkey, n_name).
std::vector<ColumnDescriptor> nation_scan_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = linear_spec()},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// The nation build after n_nationkey is materialized.
std::vector<ColumnDescriptor> build_nation_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// The supplier scan: (LINEAR s_suppkey, s_name, FOR-bitpacked s_nationkey).
std::vector<ColumnDescriptor> supplier_scan_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = linear_spec()},
          ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = for_bitpack_spec()}};
}

/// build_supplier input after s_suppkey is materialized: (s_suppkey, s_name, s_nationkey).
std::vector<ColumnDescriptor> build_supplier_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

/// The orders semi-join probe input: LINEAR o_orderkey followed by plain o_orderstatus.
std::vector<ColumnDescriptor> orders_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = linear_spec()},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// The local groupby's input: the single materialized s_name column build_l1_semi emits.
std::vector<ColumnDescriptor> s_name_descriptors()
{ return {ColumnDescriptor{.type = DataType{DataType::STRING}}}; }

/// The local groupby's output, which the global groupby stage reads: the s_name group key followed
/// by the partial count.
std::vector<ColumnDescriptor> partial_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

// ---------------------------------------------------------------------------------------------
// Key hashers. All join keys are INT64. The source builder is shared via helper.hpp.
// ---------------------------------------------------------------------------------------------

using dbcompiler::queries::make_int64_join_hasher_src;

std::string const hash_right_col0_src = make_int64_join_hasher_src(
  "row_hash_right", {ColumnDescriptor{.type = DataType{DataType::INT64}}}, 0u);
std::string const hash_left_col0_src = make_int64_join_hasher_src(
  "row_hash_left", {ColumnDescriptor{.type = DataType{DataType::INT64}}}, 0u);
// orders.o_orderkey is LINEAR, so its semi-join probe needs a dedicated descriptor-driven hasher.
std::string const orders_hash_right_col0_src =
  make_int64_join_hasher_src("row_hash_right", orders_descriptors(), 0u);
/// The run-oriented probes consume RLE `l_orderkey`; fragments read the remaining columns.
std::vector<ColumnDescriptor> lineitem_descriptors(
  std::shared_ptr<CodecSpec const> const& orderkey_spec)
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = orderkey_spec},
          ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()}};
}

/// The l1 candidate table the run-oriented probes are built over: (l_orderkey, l_suppkey, s_name),
/// dense by the time the build runs.
std::vector<ColumnDescriptor> l1_candidate_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

dbcompiler::NvrtcSource make_lineitem_suppkey_hasher_source(
  std::shared_ptr<CodecSpec const> const& orderkey_spec)
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_entry_name("row_hash_left")
    .set_columns(FragmentSide::primary, lineitem_descriptors(orderkey_spec))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("key", 1)
    .set_body("  return xxhash32(static_cast<unsigned long long>(key), 0u);")
    .render("row_hash_left.cu");
}
// The supplier-nation probe reads a fresh dense supplier scan.
std::string const hash_left_col2_src =
  make_int64_join_hasher_src("row_hash_left", supplier_scan_descriptors(), 2u);

// ---------------------------------------------------------------------------------------------
// Dimension filter.
// ---------------------------------------------------------------------------------------------

// n_name == 'SAUDI ARABIA' (col 1). The filter stages nothing, so n_name is read from global
// memory. `string_chars` comes from row_hasher.cuh; string_view.cuh follows from the STRING column.
dbcompiler::NvrtcSource make_nation_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, nation_scan_descriptors())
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

// ---------------------------------------------------------------------------------------------
// Join predicates use physical (probe, build) order.
// ---------------------------------------------------------------------------------------------

// supplier (left) inner join nation (right): s_nationkey (left col 2) == n_nationkey (right col 0).
// Both keys are read unconditionally, so both are bound. The probe stages nothing.
dbcompiler::NvrtcSource make_supplier_nation_predicate_source()
{
  return FragmentBuilder{FragmentKind::join_row_predicate}
    .set_columns(FragmentSide::primary, supplier_scan_descriptors())
    .set_columns(FragmentSide::secondary, build_nation_descriptors())
    .bind("s_nationkey", 2, FragmentSide::primary)
    .bind("n_nationkey", 0, FragmentSide::secondary)
    .set_body("  return s_nationkey == n_nationkey;")
    .render("row_predicate.cu");
}

// lineitem (left) inner join supplier (right): l_suppkey (left col 1) == s_suppkey (right col 0),
// with the l1 predicate l_receiptdate (left col 3) > l_commitdate (left col 2) fused in. The three
// referenced lineitem columns are FOR-bitpacked; l_orderkey (col 0) stays RLE encoded through this
// join and is decoded later by the materialize step.
dbcompiler::NvrtcSource make_lineitem_supplier_predicate_source(
  std::shared_ptr<CodecSpec const> const& orderkey_spec)
{
  FragmentBuilder builder{FragmentKind::join_row_predicate};
  builder.set_columns(FragmentSide::primary, lineitem_descriptors(orderkey_spec))
    .set_columns(FragmentSide::secondary, build_supplier_descriptors())
    .bind("l_suppkey", 1, FragmentSide::primary)
    .bind("s_suppkey", 0, FragmentSide::secondary);
  // The fused date predicate runs only after the key matched, so the two dates are declared inside
  // the predicate rather than bound: they decode only for the rows the key equality kept.
  return builder
    .set_body(std::format("  if (l_suppkey != s_suppkey) {{ return false; }}\n"
                          "{}"
                          "{}"
                          "  return l_receiptdate > l_commitdate;",
                          builder.declare("l_commitdate", 2),
                          builder.declare("l_receiptdate", 3)))
    .render("row_predicate.cu");
}

// Build-left lineitem-orders predicate with the o_orderstatus = 'F' filter fused in.
dbcompiler::NvrtcSource make_orders_f_equal_predicate_source()
{
  return FragmentBuilder{FragmentKind::join_row_predicate}
    .set_columns(FragmentSide::primary, orders_descriptors())
    .set_columns(FragmentSide::secondary, l1_candidate_descriptors())
    .bind("l_orderkey", 0, FragmentSide::secondary)
    .bind("o_orderkey", 0, FragmentSide::primary)
    .bind("o_orderstatus", 1, FragmentSide::primary)
    .set_body(
      R"(  if (l_orderkey != o_orderkey) { return false; }
  if (string_length(o_orderstatus) != 1) { return false; }
  return string_chars(o_orderstatus, o_orderstatus_chars)[0] == 'F';)")
    .render("row_predicate.cu");
}

// Run-oriented self-join probes (EXISTS and NOT EXISTS), both keyed on the RLE-encoded l_orderkey.
// The key equality candidate.l_orderkey == probe.l_orderkey is checked by the run-oriented probe
// kernel, so each probe supplies only a key hash and a non-key residual. The key hash is identical
// for both (same int64 l_orderkey, same build-side hasher), so it is defined once here and shared.

// Hashes one int64 l_orderkey run value; must match the build-side hasher (xxhash32, seed 0).
std::string const orderkey_rle_hash_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_hash(long long run_value) {
  return xxhash32(static_cast<unsigned long long>(run_value), 0u);
}
)";

// EXISTS residual: candidate.l_suppkey (build col 1) != l2.l_suppkey (probe col 1).
dbcompiler::NvrtcSource make_exists_rle_residual_source(
  std::shared_ptr<CodecSpec const> const& orderkey_spec)
{
  return FragmentBuilder{FragmentKind::rle_probe_residual}
    .set_columns(FragmentSide::primary, lineitem_descriptors(orderkey_spec))
    .set_columns(FragmentSide::secondary, l1_candidate_descriptors())
    .bind("l1_suppkey", 1, FragmentSide::secondary)
    .bind("l2_suppkey", 1, FragmentSide::primary)
    .set_body("  return l1_suppkey != l2_suppkey;")
    .render("rle_probe_residual.cu");
}

// NOT EXISTS residual: candidate.l_suppkey (build col 1) != l3.l_suppkey (probe col 1)
// and l3.l_receiptdate (probe col 3) > l3.l_commitdate (probe col 2). The key hash is the shared
// orderkey_rle_hash_src above.
dbcompiler::NvrtcSource make_not_exists_rle_residual_source(
  std::shared_ptr<CodecSpec const> const& orderkey_spec)
{
  FragmentBuilder builder{FragmentKind::rle_probe_residual};
  builder.set_columns(FragmentSide::primary, lineitem_descriptors(orderkey_spec))
    .set_columns(FragmentSide::secondary, l1_candidate_descriptors())
    .bind("l1_suppkey", 1, FragmentSide::secondary)
    .bind("l3_suppkey", 1, FragmentSide::primary);
  // The date comparison runs only for run members that survived the supplier inequality.
  return builder
    .set_body(std::format("  if (l1_suppkey == l3_suppkey) {{ return false; }}\n"
                          "{}"
                          "{}"
                          "  return l3_receiptdate > l3_commitdate;",
                          builder.declare("l3_commitdate", 2, FragmentSide::primary),
                          builder.declare("l3_receiptdate", 3, FragmentSide::primary)))
    .render("rle_probe_residual.cu");
}

// ---------------------------------------------------------------------------------------------
// Group by s_name (STRING), aggregate count(*).
// ---------------------------------------------------------------------------------------------

// Both groupby stages key on the s_name StringView word in column 0, so the hasher and the
// comparator differ only in the descriptors that resolve that column.
dbcompiler::NvrtcSource make_groupby_hasher_source(std::vector<ColumnDescriptor> descriptors)
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_columns(FragmentSide::primary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("s_name", 0)
    .set_body("  return xxhash32_string(s_name, s_name_chars, 0u);")
    .render("row_hash.cu");
}

dbcompiler::NvrtcSource make_groupby_comparator_source(std::vector<ColumnDescriptor> descriptors)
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

// count(*): the state is a single int64 counter.
std::string const count_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

// Local update folds one qualifying l1 row into the count; it reads no input column.
dbcompiler::NvrtcSource make_count_local_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, s_name_descriptors())
    .set_body("  atomicAdd(reinterpret_cast<unsigned long long*>(state), 1ULL);")
    .render("aggregate_update.cu");
}

// Global update merges a local partial count (column 1) into the count.
dbcompiler::NvrtcSource make_count_global_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .bind("partial", 1)
    .set_body(
      "  atomicAdd(reinterpret_cast<unsigned long long*>(state),\n"
      "            static_cast<unsigned long long>(partial));")
    .render("aggregate_update.cu");
}

// Local extract: copy the materialized s_name StringView word into output key column 0 and the
// count into column 1. The operator's varlen fixup compacts the bytes the word references.
dbcompiler::NvrtcSource make_local_groupby_extract_source()
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, s_name_descriptors())
    .set_output_columns(partial_descriptors())
    .bind("s_name", 0);
  return builder
    .set_body(std::format(
      R"(  {0} = s_name;
  {1} = *static_cast<long long const*>(state);)",
      builder.output_expression(0),
      builder.output_expression(1)))
    .render("aggregate_extract.cu");
}

// Global extract: write a packed (chunk_idx, row_idx) reference for the string key (resolved
// against the stored partial chunks by the operator's varlen gather), and copy the merged count.
// It reads no input column.
dbcompiler::NvrtcSource make_global_groupby_extract_source()
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, partial_descriptors())
    .set_output_columns(partial_descriptors());
  return builder
    .set_body(std::format(
      R"(  {0} =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  {1} = *static_cast<long long const*>(state);)",
      builder.output_expression(0),
      builder.output_expression(1)))
    .render("aggregate_extract.cu");
}

double to_ms(std::chrono::steady_clock::duration duration)
{ return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3; }

}  // namespace

int main(int argc, char** argv)
{
  auto const cmd_arguments = dbcompiler::queries::parse_cmd_arguments(argc, argv);
  if (!cmd_arguments) { return 1; }

  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));

  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  dbcompiler::queries::MemoryResources memory_resources =
    dbcompiler::queries::make_query_mr(cmd_arguments->input_location);
  rmm::device_async_resource_ref mr         = memory_resources.scratch;
  rmm::device_async_resource_ref storage_mr = memory_resources.storage;

  using dbcompiler::DataType;
  using dbcompiler::for_bitpack_spec;
  using dbcompiler::NvrtcSource;

  // Keep the loader and generated descriptors on the same resolved encoding.
  ColumnEncoding const orderkey_encoding = dbcompiler::queries::resolve_column_encoding(
    ColumnEncodingPolicy{
      .device = ColumnEncoding{.value_spec = rle_spec(linear_spec(), plain_spec())},
      .host   = ColumnEncoding{.value_spec = rle_spec(linear_spec(), delta_bitpack_spec())}},
    cmd_arguments->input_location);

  // All identifier columns use INT64.
  auto const& dataset = cmd_arguments->dataset_path;
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "nation",
    {"n_nationkey", "n_name"},
    {dbcompiler::queries::tpch_table_path(dataset, "nation.parquet")},
    {ColumnEncoding{.value_spec = linear_spec()}, ColumnEncoding{}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "supplier",
    {"s_suppkey", "s_name", "s_nationkey"},
    {dbcompiler::queries::tpch_table_path(dataset, "supplier.parquet")},
    {ColumnEncoding{.value_spec = linear_spec()},
     ColumnEncoding{},
     ColumnEncoding{.value_spec = for_bitpack_spec()}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "orders",
    {"o_orderkey", "o_orderstatus"},
    {dbcompiler::queries::tpch_table_path(dataset, "orders.parquet")},
    {ColumnEncoding{.value_spec = linear_spec()}, ColumnEncoding{}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_orderkey", "l_suppkey", "l_commitdate", "l_receiptdate"},
    {dbcompiler::queries::tpch_table_path(dataset, "lineitem.parquet")},
    {orderkey_encoding,
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()}},
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  dbcompiler::initialize_nvrtc_compiler();
  auto const jit_start = std::chrono::steady_clock::now();

  // One build-right hasher (hash col 0) shared by two builds (nation, supplier).
  dbcompiler::JoinBuildCodeContainer right_build_code(
    NvrtcSource{hash_right_col0_src, "row_hash_right.cu"}, dbcompiler::JoinBuildSide::right);
  // Build-left hash on l1.l_orderkey, shared by the three l1-keyed candidate builds: NOT EXISTS,
  // the orders semi-join, and EXISTS.
  dbcompiler::JoinBuildCodeContainer l1_build_code(
    NvrtcSource{hash_left_col0_src, "row_hash_left.cu"}, dbcompiler::JoinBuildSide::left);

  dbcompiler::FilterCodeContainer nation_filter_code(make_nation_filter_source());

  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer supplier_nation_probe_code(
    NvrtcSource{hash_left_col2_src, "row_hash_left.cu"}, make_supplier_nation_predicate_source());
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer lineitem_supplier_probe_code(
    make_lineitem_suppkey_hasher_source(orderkey_encoding.value_spec),
    make_lineitem_supplier_predicate_source(orderkey_encoding.value_spec));
  // EXISTS now probes the RLE-encoded l_orderkey run by run.
  dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer exists_probe_code(
    NvrtcSource{orderkey_rle_hash_src, "rle_probe_hash.cu"},
    make_exists_rle_residual_source(orderkey_encoding.value_spec),
    dbcompiler::CodecKind::linear);
  dbcompiler::SemiJoinBuildLeftProbeCodeContainer orders_semi_probe_code(
    NvrtcSource{orders_hash_right_col0_src, "row_hash_right.cu"},
    make_orders_f_equal_predicate_source());
  // NOT EXISTS also probes the RLE-encoded l_orderkey run by run, sharing the self-join run hash.
  dbcompiler::RleAntiJoinBuildLeftProbeCodeContainer not_exists_probe_code(
    NvrtcSource{orderkey_rle_hash_src, "rle_probe_hash.cu"},
    make_not_exists_rle_residual_source(orderkey_encoding.value_spec),
    dbcompiler::CodecKind::linear);

  dbcompiler::LocalGroupbyCodeContainer local_code(
    make_groupby_hasher_source(s_name_descriptors()),
    make_groupby_comparator_source(s_name_descriptors()),
    NvrtcSource{count_init_src, "aggregate_init.cu"},
    make_count_local_update_source(),
    make_local_groupby_extract_source());
  dbcompiler::GlobalGroupbyCodeContainer global_code(
    make_groupby_hasher_source(partial_descriptors()),
    make_groupby_comparator_source(partial_descriptors()),
    NvrtcSource{count_init_src, "aggregate_init.cu"},
    make_count_global_update_source(),
    make_global_groupby_extract_source());

  dbcompiler::queries::compile_in_parallel({&right_build_code,
                                            &l1_build_code,
                                            &nation_filter_code,
                                            &supplier_nation_probe_code,
                                            &lineitem_supplier_probe_code,
                                            &exists_probe_code,
                                            &orders_semi_probe_code,
                                            &not_exists_probe_code,
                                            &local_code,
                                            &global_code});

  auto const jit_end = std::chrono::steady_clock::now();

  // build_supplier owns the s_name bytes the result references. It is built inside the timed loop
  // like every other build, but the last run's instance is moved into this holder so it outlives
  // the loop so that the untimed cuDF conversion below can read its s_name.
  std::unique_ptr<dbcompiler::JoinBuildConcatenateOperator> build_supplier_holder;
  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms = dbcompiler::queries::time_runs(
    /*num_runs=*/5, /*query_id=*/"TPC-H Q21 compressed", [&] {
      using dbcompiler::DistinctKeyInnerJoinProbeOperator;
      using dbcompiler::FilterOperator;
      using dbcompiler::GlobalGroupbyResultOperator;
      using dbcompiler::JoinBuildConcatenateOperator;
      using dbcompiler::JoinBuildMultiChunkOperator;
      using dbcompiler::LocalGroupbyOperator;
      using dbcompiler::MaterializeOperator;
      using dbcompiler::Operator;
      using dbcompiler::RleAntiJoinBuildLeftEmitOperator;
      using dbcompiler::RleAntiJoinBuildLeftProbeOperator;
      using dbcompiler::RleSemiJoinBuildLeftEmitOperator;
      using dbcompiler::RleSemiJoinBuildLeftProbeOperator;
      using dbcompiler::SemiJoinBuildLeftEmitOperator;
      using dbcompiler::SemiJoinBuildLeftProbeOperator;
      using dbcompiler::ResultEmission;
      using dbcompiler::ResultEmitter;
      using dbcompiler::TableScanOperator;

      JoinBuildConcatenateOperator build_nation(
        &right_build_code, /*build_output=*/{}, {}, /*bloom=*/true);
      std::unique_ptr<JoinBuildConcatenateOperator> build_supplier(new JoinBuildConcatenateOperator(
        &right_build_code, /*build_output=*/{1u}, {DataType{DataType::STRING}}, /*bloom=*/true));

      // l1 carries (l_orderkey, l_suppkey, s_name).
      std::vector<DataType> const l1_build_types = {
        DataType{DataType::INT64}, DataType{DataType::INT64}, DataType{DataType::STRING}};
      JoinBuildMultiChunkOperator build_l1_anti(
        &l1_build_code, /*build_output=*/{0u, 1u, 4u}, l1_build_types, /*bloom=*/true);
      RleAntiJoinBuildLeftProbeOperator not_exists_probe(&not_exists_probe_code,
                                                         &build_l1_anti,
                                                         /*build_key_column_idx=*/0,
                                                         /*probe_key_column_idx=*/0);

      // The NOT EXISTS survivors, keyed on l_orderkey, carrying (l_orderkey, l_suppkey, s_name).
      // This is what the orders semi-join probes.
      JoinBuildMultiChunkOperator build_orders_semi(
        &l1_build_code, /*build_output=*/{0u, 1u, 2u}, l1_build_types, /*bloom=*/true);
      SemiJoinBuildLeftProbeOperator orders_semi_probe(&orders_semi_probe_code, &build_orders_semi);

      JoinBuildMultiChunkOperator build_l1_semi(
        &l1_build_code, /*build_output=*/{2u}, {DataType{DataType::STRING}}, /*bloom=*/true);
      RleSemiJoinBuildLeftProbeOperator exists_probe(&exists_probe_code,
                                                     &build_l1_semi,
                                                     /*build_key_column_idx=*/0,
                                                     /*probe_key_column_idx=*/0);

      // 1. build_nation: scan nation, filter n_name = 'SAUDI ARABIA', and hash
      //    n_nationkey. Materialize n_nationkey before the build.
      {
        TableScanOperator scan(&catalog, "nation", {0u, 1u});
        FilterOperator filter(&nation_filter_code);
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&scan, &filter, &materialize, &build_nation};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 2. build_supplier: scan supplier, inner join nation (s_nationkey == n_nationkey).
      {
        TableScanOperator scan(&catalog, "supplier", {0u, 1u, 2u});
        DistinctKeyInnerJoinProbeOperator join(&supplier_nation_probe_code, &build_nation);
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u, 1u, 2u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&scan, &join, &materialize, build_supplier.get()};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 3. build_l1_anti: scan lineitem keeping l_orderkey RLE encoded, inner join supplier on
      //    l_suppkey == s_suppkey with the (l_receiptdate > l_commitdate) predicate fused in, and
      //    hash l_orderkey. The inner join carries l_orderkey (col 0) as an RLE payload with a
      //    matched-row position list; the following l1_materialize gather-decodes its matched rows
      //    (and resolves l_suppkey) into dense columns before the build.
      {
        TableScanOperator scan(&catalog, "lineitem", {0u, 1u, 2u, 3u});
        DistinctKeyInnerJoinProbeOperator supplier_join(&lineitem_supplier_probe_code,
                                                        build_supplier.get());
        MaterializeOperator l1_materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/dbcompiler::build_materialize_requests(
            {0u, 1u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&scan, &supplier_join, &l1_materialize, &build_l1_anti};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 4. NOT EXISTS: scan lineitem keeping l_orderkey RLE encoded, then
      // run-oriented anti-probe candidate l1 with all lineitem on
      // (l3.l_orderkey = l1.l_orderkey, l3.l_suppkey != l1.l_suppkey,
      // l3.l_receiptdate > l3.l_commitdate). l_orderkey (col 0) is consumed run by run by the
      // probe.
      {
        TableScanOperator scan(&catalog, "lineitem", {0u, 1u, 2u, 3u});
        MaterializeOperator prepare_probe_key(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::searchable,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&scan, &prepare_probe_key, &not_exists_probe};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 5a. Build the NOT EXISTS survivors into a semi join keyed on l_orderkey, carrying l_suppkey
      //     and s_name. Materialize l_orderkey.
      {
        RleAntiJoinBuildLeftEmitOperator emit(&build_l1_anti, &not_exists_probe);
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&emit, &materialize, &build_orders_semi};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 5b. Semi-join with the orders table: scan orders and probe the candidate on
      //     (l1.l_orderkey == o_orderkey and o_orderstatus = 'F').
      {
        TableScanOperator scan(&catalog, "orders", {0u, 1u});
        Operator* pipeline[] = {&scan, &orders_semi_probe};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 5c. Emit the orders semi join results and rebuild on l_orderkey for the EXISTS probe.
      {
        SemiJoinBuildLeftEmitOperator emit(&build_orders_semi, &orders_semi_probe);
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u, 1u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&emit, &materialize, &build_l1_semi};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 6. EXISTS: semi-probe l1_semi with all lineitem on (l_orderkey ==, l_suppkey !=). The
      //    l_orderkey column stays RLE encoded and is consumed run by run by the probe.
      {
        TableScanOperator scan(&catalog, "lineitem", {0u, 1u});
        MaterializeOperator prepare_probe_key(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::searchable,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {&scan, &prepare_probe_key, &exists_probe};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 7. Emit the surviving EXISTS rows and group by s_name, count(*).
      constexpr dbcompiler::SizeType count_state_size = sizeof(int64_t);
      GlobalGroupbyResultOperator global_groupby(&global_code,
                                                 count_state_size,
                                                 {0u},
                                                 {DataType{DataType::STRING}},
                                                 {DataType{DataType::INT64}},
                                                 false);
      {
        RleSemiJoinBuildLeftEmitOperator emit(&build_l1_semi, &exists_probe);
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        LocalGroupbyOperator local_groupby(&local_code,
                                           count_state_size,
                                           {0u},
                                           {DataType{DataType::STRING}},
                                           {DataType{DataType::INT64}});
        Operator* pipeline[] = {&emit, &materialize, &local_groupby, &global_groupby};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      // ORDER BY numwait DESC, s_name ASC.
      ResultEmitter emit_groupby(&global_groupby, ResultEmission::transfer);
      dbcompiler::PrecompiledGlobalSortOperator global_sort(
        {{.column_idx = 1, .ascending = false}, {.column_idx = 0}});
      Operator* sort_pipeline[] = {&emit_groupby, &global_sort};
      dbcompiler::execute_single_thread(sort_pipeline, stream, mr);

      result = global_sort.release_result();
      // build_supplier owns the bytes s_name's words reference, so move it into the holder to keep
      // them alive for the write below.
      build_supplier_holder = std::move(build_supplier);
      stream.synchronize();
    });

  dbcompiler::queries::write_table_to_parquet(std::move(result),
                                              "tpch_q21_compressed.parquet",
                                              {"s_name", "numwait"},
                                              stream,
                                              mr,
                                              /*limit=*/100);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
