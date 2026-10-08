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
-- TPC-H Query 21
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
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/codegen/fragment_builder.hpp>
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

// Default rows per loaded catalog partition; the in-memory scan emits one partition per chunk.
constexpr dbcompiler::SizeType default_load_chunk_rows = 200'000'000;

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;

// ---------------------------------------------------------------------------------------------
// Column descriptors, one set per table shape a built fragment reads. Every table is registered
// without a compression intent, so no buffer is encoded. Each set describes its columns as dense:
// the columns the fragments read are either fresh scan output or were resolved by the
// MaterializeOperator that precedes the stage, and the remaining entries only keep the column
// indices aligned.
// ---------------------------------------------------------------------------------------------

/// nation as the scan projects it: (n_nationkey, n_name). Also the shape of build_nation's
/// buffered build table, whose n_nationkey the pipeline materializes before the build.
std::vector<ColumnDescriptor> nation_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// supplier as the scan projects it: (s_suppkey, s_name, s_nationkey). Also the shape of
/// build_supplier's buffered build table, whose s_suppkey and s_name the pipeline materializes.
std::vector<ColumnDescriptor> supplier_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

/// lineitem as the scan projects it: (l_orderkey, l_suppkey, l_commitdate, l_receiptdate).
std::vector<ColumnDescriptor> lineitem_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DATE}},
          ColumnDescriptor{.type = DataType{DataType::DATE}}};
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

// Column 0 is the INT64 join key of every table these two hash, and it is dense in each: the probe
// sides are fresh scans, and each candidate build is preceded by a materialize that resolves column
// 0. A leading dense column always lands in slot 0, so one source serves them all.
std::string const hash_right_col0_src = make_int64_join_hasher_src(
  "row_hash_right", {ColumnDescriptor{.type = DataType{DataType::INT64}}}, 0u);
std::string const hash_left_col0_src = make_int64_join_hasher_src(
  "row_hash_left", {ColumnDescriptor{.type = DataType{DataType::INT64}}}, 0u);
// Dual-index probe hashers for the two distinct-key inner joins (supplier_nation,
// lineitem_supplier). Both probe fresh scan output, so the key columns are dense.
std::string const hash_left_col1_src =
  make_int64_join_hasher_src("row_hash_left", lineitem_descriptors(), 1u);
std::string const hash_left_col2_src =
  make_int64_join_hasher_src("row_hash_left", supplier_descriptors(), 2u);

// ---------------------------------------------------------------------------------------------
// Dimension filter.
// ---------------------------------------------------------------------------------------------

// n_name == 'SAUDI ARABIA' (col 1). The filter stages nothing, so n_name is read from global
// memory. `string_chars` comes from row_hasher.cuh; string_view.cuh follows from the STRING column.
dbcompiler::NvrtcSource make_nation_filter_source()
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

// ---------------------------------------------------------------------------------------------
// Join predicates use physical (probe, build) order.
// ---------------------------------------------------------------------------------------------

// supplier (left) inner join nation (right): s_nationkey (left col 2) == n_nationkey (right col 0).
// Both keys are read unconditionally, so both are bound. The probe stages nothing.
dbcompiler::NvrtcSource make_supplier_nation_predicate_source()
{
  return FragmentBuilder{FragmentKind::join_row_predicate}
    .set_columns(FragmentSide::primary, supplier_descriptors())
    .set_columns(FragmentSide::secondary, nation_descriptors())
    .bind("s_nationkey", 2, FragmentSide::primary)
    .bind("n_nationkey", 0, FragmentSide::secondary)
    .set_body("  return s_nationkey == n_nationkey;")
    .render("row_predicate.cu");
}

// lineitem (left) inner join supplier (right): l_suppkey (left col 1) == s_suppkey (right col 0),
// with the l1 predicate l_receiptdate (left col 3) > l_commitdate (left col 2) fused in.
dbcompiler::NvrtcSource make_lineitem_supplier_predicate_source()
{
  FragmentBuilder builder{FragmentKind::join_row_predicate};
  builder.set_columns(FragmentSide::primary, lineitem_descriptors())
    .set_columns(FragmentSide::secondary, supplier_descriptors());
  builder.bind("l_suppkey", 1, FragmentSide::primary).bind("s_suppkey", 0, FragmentSide::secondary);
  // The fused date predicate runs only after the key matched, so the two dates are declared inside
  // the predicate rather than bound: they load only for the rows the key equality kept.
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
std::string const orders_f_equal_predicate_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_predicate(ColumnLayout const* probe_cols,
                                         void const* probe_shared,
                                         unsigned int probe_local_idx,
                                         unsigned int probe_global_idx,
                                         ColumnLayout const* build_cols,
                                         unsigned int build_row_idx) {
  auto const* l_orderkey = static_cast<long long const*>(slot_ptr(build_cols, 0u));
  auto const* o_orderkey = static_cast<long long const*>(slot_ptr(probe_cols, 0u));
  if (l_orderkey[build_row_idx] != o_orderkey[probe_global_idx]) { return false; }
  unsigned long long const status =
    static_cast<unsigned long long const*>(slot_ptr(probe_cols, 1u))[probe_global_idx];
  if (string_length(status) != 1) { return false; }
  return string_chars(status, static_cast<char const*>(slot_ptr(probe_cols, 2u)))[0] == 'F';
}
)";

// Build-left EXISTS self-join; l2 is the probe.
std::string const exists_predicate_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_predicate(ColumnLayout const* probe_cols,
                                         void const* probe_shared,
                                         unsigned int probe_local_idx,
                                         unsigned int probe_global_idx,
                                         ColumnLayout const* build_cols,
                                         unsigned int build_row_idx) {
  auto const* l1_orderkey = static_cast<long long const*>(slot_ptr(build_cols, 0u));
  auto const* l2_orderkey = static_cast<long long const*>(slot_ptr(probe_cols, 0u));
  if (l1_orderkey[build_row_idx] != l2_orderkey[probe_global_idx]) { return false; }
  auto const* l1_suppkey = static_cast<long long const*>(slot_ptr(build_cols, 1u));
  auto const* l2_suppkey = static_cast<long long const*>(slot_ptr(probe_cols, 1u));
  return l1_suppkey[build_row_idx] != l2_suppkey[probe_global_idx];
}
)";

// Build-left NOT EXISTS self-join; l3 is the probe.
std::string const not_exists_predicate_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_predicate(ColumnLayout const* probe_cols,
                                         void const* probe_shared,
                                         unsigned int probe_local_idx,
                                         unsigned int probe_global_idx,
                                         ColumnLayout const* build_cols,
                                         unsigned int build_row_idx) {
  auto const* l1_orderkey = static_cast<long long const*>(slot_ptr(build_cols, 0u));
  auto const* l3_orderkey = static_cast<long long const*>(slot_ptr(probe_cols, 0u));
  if (l1_orderkey[build_row_idx] != l3_orderkey[probe_global_idx]) { return false; }
  auto const* l1_suppkey = static_cast<long long const*>(slot_ptr(build_cols, 1u));
  auto const* l3_suppkey = static_cast<long long const*>(slot_ptr(probe_cols, 1u));
  if (l1_suppkey[build_row_idx] == l3_suppkey[probe_global_idx]) { return false; }
  auto const* l3_commitdate  = static_cast<int const*>(slot_ptr(probe_cols, 2u));
  auto const* l3_receiptdate = static_cast<int const*>(slot_ptr(probe_cols, 3u));
  return l3_receiptdate[probe_global_idx] > l3_commitdate[probe_global_idx];
}
)";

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

  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  dbcompiler::queries::MemoryResources memory_resources =
    dbcompiler::queries::make_query_mr(cmd_arguments->input_location);
  rmm::device_async_resource_ref mr         = memory_resources.scratch;
  rmm::device_async_resource_ref storage_mr = memory_resources.storage;

  using dbcompiler::DataType;
  using dbcompiler::NvrtcSource;

  dbcompiler::SizeType const load_chunk_rows =
    cmd_arguments->scan_chunk_rows > 0 ? cmd_arguments->scan_chunk_rows : default_load_chunk_rows;

  // All identifier columns use INT64.
  auto const& dataset = cmd_arguments->dataset_path;
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_tpch_table(
    &catalog,
    "nation",
    {"n_nationkey", "n_name"},
    {dbcompiler::queries::tpch_table_path(dataset, "nation.parquet")},
    cmd_arguments->input_location,
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_tpch_table(
    &catalog,
    "supplier",
    {"s_suppkey", "s_name", "s_nationkey"},
    {dbcompiler::queries::tpch_table_path(dataset, "supplier.parquet")},
    cmd_arguments->input_location,
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_tpch_table(
    &catalog,
    "orders",
    {"o_orderkey", "o_orderstatus"},
    {dbcompiler::queries::tpch_table_path(dataset, "orders.parquet")},
    cmd_arguments->input_location,
    load_chunk_rows,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_tpch_table(
    &catalog,
    "lineitem",
    {"l_orderkey", "l_suppkey", "l_commitdate", "l_receiptdate"},
    {dbcompiler::queries::tpch_table_path(dataset, "lineitem.parquet")},
    cmd_arguments->input_location,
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
    NvrtcSource{hash_left_col1_src, "row_hash_left.cu"}, make_lineitem_supplier_predicate_source());
  dbcompiler::SemiJoinBuildLeftProbeCodeContainer exists_probe_code(
    NvrtcSource{hash_right_col0_src, "row_hash_right.cu"},
    NvrtcSource{exists_predicate_src, "row_predicate.cu"});
  dbcompiler::SemiJoinBuildLeftProbeCodeContainer orders_semi_probe_code(
    NvrtcSource{hash_right_col0_src, "row_hash_right.cu"},
    NvrtcSource{orders_f_equal_predicate_src, "row_predicate.cu"});
  dbcompiler::AntiJoinBuildLeftProbeCodeContainer not_exists_probe_code(
    NvrtcSource{hash_right_col0_src, "row_hash_right.cu"},
    NvrtcSource{not_exists_predicate_src, "row_predicate.cu"});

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
  auto const exec_ms =
    dbcompiler::queries::time_runs(/*num_runs=*/5, /*query_id=*/"TPC-H Q21", [&] {
      using dbcompiler::AntiJoinBuildLeftEmitOperator;
      using dbcompiler::AntiJoinBuildLeftProbeOperator;
      using dbcompiler::DistinctKeyInnerJoinProbeOperator;
      using dbcompiler::FilterOperator;
      using dbcompiler::GlobalGroupbyResultOperator;
      using dbcompiler::JoinBuildConcatenateOperator;
      using dbcompiler::JoinBuildMultiChunkOperator;
      using dbcompiler::LocalGroupbyOperator;
      using dbcompiler::MaterializeOperator;
      using dbcompiler::Operator;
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
      AntiJoinBuildLeftProbeOperator not_exists_probe(&not_exists_probe_code, &build_l1_anti);

      // The NOT EXISTS survivors, keyed on l_orderkey, carrying (l_orderkey, l_suppkey, s_name).
      // This is what the orders semi-join probes.
      JoinBuildMultiChunkOperator build_orders_semi(
        &l1_build_code, /*build_output=*/{0u, 1u, 2u}, l1_build_types, /*bloom=*/true);
      SemiJoinBuildLeftProbeOperator orders_semi_probe(&orders_semi_probe_code, &build_orders_semi);

      JoinBuildMultiChunkOperator build_l1_semi(
        &l1_build_code, /*build_output=*/{2u}, {DataType{DataType::STRING}}, /*bloom=*/true);
      SemiJoinBuildLeftProbeOperator exists_probe(&exists_probe_code, &build_l1_semi);

      // 1. build_nation: scan nation, filter n_name = 'SAUDI ARABIA', and hash
      //    n_nationkey. Materialize n_nationkey before the build.
      {
        std::unique_ptr<Operator> scan = dbcompiler::queries::make_tpch_scan(
          &catalog, "nation", {0u, 1u}, memory_resources.staging, memory_resources.io_cache);
        FilterOperator filter(&nation_filter_code);
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {scan.get(), &filter, &materialize, &build_nation};
        dbcompiler::queries::execute_pipeline(
          pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
      }
      // 2. build_supplier: scan supplier, inner join nation (s_nationkey == n_nationkey).
      {
        std::unique_ptr<Operator> scan = dbcompiler::queries::make_tpch_scan(
          &catalog, "supplier", {0u, 1u, 2u}, memory_resources.staging, memory_resources.io_cache);
        DistinctKeyInnerJoinProbeOperator join(&supplier_nation_probe_code, &build_nation);
        MaterializeOperator materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u, 1u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {scan.get(), &join, &materialize, build_supplier.get()};
        dbcompiler::queries::execute_pipeline(
          pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
      }
      // 3. build_l1_anti: scan lineitem, inner join supplier on l_suppkey == s_suppkey with the
      //    (l_receiptdate > l_commitdate) predicate fused in, and hash l_orderkey. l_orderkey and
      //    l_suppkey are materialized before the build.
      {
        std::unique_ptr<Operator> scan =
          dbcompiler::queries::make_tpch_scan(&catalog,
                                              "lineitem",
                                              {0u, 1u, 2u, 3u},
                                              memory_resources.staging,
                                              memory_resources.io_cache);
        DistinctKeyInnerJoinProbeOperator supplier_join(&lineitem_supplier_probe_code,
                                                        build_supplier.get());
        MaterializeOperator l1_materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/dbcompiler::build_materialize_requests(
            {0u, 1u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                              dbcompiler::RowLayout::dense}));
        Operator* pipeline[] = {scan.get(), &supplier_join, &l1_materialize, &build_l1_anti};
        dbcompiler::queries::execute_pipeline(
          pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
      }
      // 4. NOT EXISTS: anti-probe candidate l1 with all lineitem on
      // (l3.l_orderkey = l1.l_orderkey, l3.l_suppkey != l1.l_suppkey, l3.l_receiptdate >
      // l3.l_commitdate).
      {
        std::unique_ptr<Operator> scan =
          dbcompiler::queries::make_tpch_scan(&catalog,
                                              "lineitem",
                                              {0u, 1u, 2u, 3u},
                                              memory_resources.staging,
                                              memory_resources.io_cache);
        Operator* pipeline[] = {scan.get(), &not_exists_probe};
        dbcompiler::queries::execute_pipeline(
          pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
      }
      // 5a. Build the NOT EXISTS survivors into a semi join keyed on l_orderkey, carrying l_suppkey
      //     and s_name. Materialize l_orderkey.
      {
        AntiJoinBuildLeftEmitOperator emit(&build_l1_anti, &not_exists_probe);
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
        std::unique_ptr<Operator> scan = dbcompiler::queries::make_tpch_scan(
          &catalog, "orders", {0u, 1u}, memory_resources.staging, memory_resources.io_cache);
        Operator* pipeline[] = {scan.get(), &orders_semi_probe};
        dbcompiler::queries::execute_pipeline(
          pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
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
      // 6. EXISTS: semi-probe l1_semi with all lineitem on (l_orderkey ==, l_suppkey !=).
      {
        std::unique_ptr<Operator> scan = dbcompiler::queries::make_tpch_scan(
          &catalog, "lineitem", {0u, 1u}, memory_resources.staging, memory_resources.io_cache);
        Operator* pipeline[] = {scan.get(), &exists_probe};
        dbcompiler::queries::execute_pipeline(
          pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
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
        SemiJoinBuildLeftEmitOperator emit(&build_l1_semi, &exists_probe);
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

  dbcompiler::queries::write_table_to_parquet(
    std::move(result), "tpch_q21.parquet", {"s_name", "numwait"}, stream, mr, /*limit=*/100);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
