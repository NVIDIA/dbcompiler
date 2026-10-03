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
-- TPC-H Query 4
select
        o_orderpriority,
        count(*) as order_count
from
        orders
where
        o_orderdate >= date '1993-07-01'
        and o_orderdate < date '1993-07-01' + interval '3' month
        and exists (
                select
                        *
                from
                        lineitem
                where
                        l_orderkey = o_orderkey
                        and l_commitdate < l_receiptdate
        )
group by
        o_orderpriority
order by
        o_orderpriority
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/result_emitter.hpp>
#include <dbcompiler/operator/semi_join.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// Default rows per loaded catalog partition; the in-memory scan emits one partition per chunk.
constexpr dbcompiler::SizeType default_load_chunk_rows = 200'000'000;

// o_orderdate is stored as int32 days since the 1970-01-01 epoch:
//   date '1993-07-01' -> 8582, date '1993-10-01' (+ 3 months) -> 8674.
constexpr int orderdate_lo = 8582;
constexpr int orderdate_hi = 8674;

// Q4 builds the semi-join hash table on the (much smaller) filtered orders, so orders is the build
// (left) side and lineitem is the probe (right) side. The build-side Bloom filter, populated from
// o_orderkey, lets the probe reject the large majority of lineitem rows whose orderkey is not among
// the qualifying orders before touching the hash table.

// orders projection:
// col 0 o_orderkey (int64)
// col 1 o_orderdate (DATE/int32)
// col 2 o_orderpriority (STRING)
//
// lineitem projection:
// col 0 l_orderkey (int64)
// col 1 l_commitdate (DATE/int32)
// col 2 l_receiptdate (DATE/int32)

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;

/// The projected orders columns the date filter reads. All are dense and uncompressed.
std::vector<ColumnDescriptor> orders_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DATE}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// The build side of the semi join: filtered orders with the join key materialized dense. The other
/// two columns still indirect through the filter's position list, which is part of the shape
/// because it decides where every later column's slots land.
std::vector<ColumnDescriptor> orders_build_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .has_pos_list = true},
          ColumnDescriptor{.type = DataType{DataType::STRING}, .has_pos_list = true}};
}

/// The probe side of the semi join: the dense lineitem scan projection.
std::vector<ColumnDescriptor> lineitem_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DATE}},
          ColumnDescriptor{.type = DataType{DataType::DATE}}};
}

/// The single o_orderpriority column the local groupby stage reads. The emit's position list is
/// resolved by the materialize ahead of it, so the column is dense.
std::vector<ColumnDescriptor> groupby_key_descriptors()
{ return {ColumnDescriptor{.type = DataType{DataType::STRING}}}; }

/// The local groupby's output, which the global groupby stage reads: the string group key followed
/// by the partial count.
std::vector<ColumnDescriptor> partial_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

// o_orderdate >= 1993-07-01 and o_orderdate < 1993-10-01. The scan feeds the filter dense rows, so
// no position-list resolution is needed here.
dbcompiler::NvrtcSource make_orders_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, orders_descriptors())
    .bind("orderdate", 1)
    .set_body("  return orderdate >= 8582 && orderdate < 8674;")
    .render("orders_filter.cu");
}

// Build-side hasher on o_orderkey (col 0, int64). The filtered orders key is materialized before
// build, so the row index addresses the key buffer directly.
std::string const orderkey_build_hasher_src =
  dbcompiler::queries::make_int64_join_hasher_src("row_hash_left", orders_build_descriptors(), 0u);

// Probe-side hasher on l_orderkey (col 0, int64). Must agree with the build hasher on equal keys.
std::string const orderkey_probe_hasher_src =
  dbcompiler::queries::make_int64_join_hasher_src("row_hash_right", lineitem_descriptors(), 0u);

// Build-left makes lineitem the probe (primary side).
dbcompiler::NvrtcSource make_orderkey_predicate_source()
{
  return FragmentBuilder{FragmentKind::join_row_predicate}
    .set_columns(FragmentSide::primary, lineitem_descriptors())
    .set_columns(FragmentSide::secondary, orders_build_descriptors())
    .bind("o_orderkey", 0, FragmentSide::secondary)
    .bind("l_orderkey", 0, FragmentSide::primary)
    .bind("commitdate", 1, FragmentSide::primary)
    .bind("receiptdate", 2, FragmentSide::primary)
    .set_body(R"(  if (o_orderkey != l_orderkey) { return false; }
  return commitdate < receiptdate;)")
    .render("row_predicate.cu");
}

// --- Groupby fragments: group by o_orderpriority (STRING), aggregate count(*). ---
// The local groupby consumes materialized o_orderpriority, so the local fragments read it directly.
// The local output is dense, so the global fragments also read it directly.

// Hashes the o_orderpriority group key. The two groupby stages hash a positionally identical key
// column, so they differ only in the descriptors that resolve it.
dbcompiler::NvrtcSource make_hasher_source(std::vector<ColumnDescriptor> descriptors)
{
  return FragmentBuilder{FragmentKind::row_hash}
    .set_columns(FragmentSide::primary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("orderpriority", 0)
    .set_body("  return xxhash32_string(orderpriority, orderpriority_chars, 0u);")
    .render("row_hash.cu");
}

// Compares the o_orderpriority group key for equality.
dbcompiler::NvrtcSource make_comparator_source(std::vector<ColumnDescriptor> descriptors)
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

// count(*) aggregate: the state is a single int64 counter.
std::string const count_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

// Local update folds one matched orders row into the count; it reads no input column.
dbcompiler::NvrtcSource make_local_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, groupby_key_descriptors())
    .set_body("  atomicAdd(reinterpret_cast<unsigned long long*>(state), 1ULL);")
    .render("aggregate_update.cu");
}

// Global update merges a local partial count (column 1) into the count.
dbcompiler::NvrtcSource make_global_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, partial_descriptors())
    .bind("partial", 1)
    .set_body(R"(  atomicAdd(reinterpret_cast<unsigned long long*>(state),
            static_cast<unsigned long long>(partial));)")
    .render("aggregate_update.cu");
}

// Local extract: copy the materialized o_orderpriority StringView word into output key column 0 and
// the count into output column 1. The operator's varlen fixup then compacts the long-string bytes
// the copied word still references in the source column.
dbcompiler::NvrtcSource make_local_extract_source()
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, groupby_key_descriptors())
    .set_output_columns(partial_descriptors())
    .bind("orderpriority", 0);
  return builder
    .set_body(std::format(
      R"(  {0} = orderpriority;
  {1} = *static_cast<long long const*>(state);)",
      builder.output_expression(0),
      builder.output_expression(1)))
    .render("aggregate_extract.cu");
}

// Global extract: write a packed (chunk_idx, row_idx) reference for the string key (resolved
// against the stored partial chunks by the operator's varlen gather), and copy the merged count.
dbcompiler::NvrtcSource make_global_extract_source()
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

  dbcompiler::SizeType const load_chunk_rows =
    cmd_arguments->scan_chunk_rows > 0 ? cmd_arguments->scan_chunk_rows : default_load_chunk_rows;

  // o_orderkey and l_orderkey must share a width so their hashes agree; use INT64 (scale-safe).
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_tpch_table(
    &catalog,
    "orders",
    {"o_orderkey", "o_orderdate", "o_orderpriority"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "orders.parquet")},
    cmd_arguments->input_location,
    /*soft_row_limit=*/load_chunk_rows,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_tpch_table(
    &catalog,
    "lineitem",
    {"l_orderkey", "l_commitdate", "l_receiptdate"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "lineitem.parquet")},
    cmd_arguments->input_location,
    /*soft_row_limit=*/load_chunk_rows,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  std::vector<DataType> const key_column_types    = {DataType{DataType::STRING}};
  std::vector<DataType> const agg_column_types    = {DataType{DataType::INT64}};
  constexpr dbcompiler::SizeType count_state_size = sizeof(int64_t);

  dbcompiler::initialize_nvrtc_compiler();
  auto const jit_start = std::chrono::steady_clock::now();

  dbcompiler::FilterCodeContainer orders_filter_code(make_orders_filter_source());
  dbcompiler::JoinBuildCodeContainer build_code(
    dbcompiler::NvrtcSource{orderkey_build_hasher_src, "row_hash_left.cu"},
    dbcompiler::JoinBuildSide::left);
  dbcompiler::SemiJoinBuildLeftProbeCodeContainer semi_join_code(
    dbcompiler::NvrtcSource{orderkey_probe_hasher_src, "row_hash_right.cu"},
    make_orderkey_predicate_source());
  dbcompiler::LocalGroupbyCodeContainer local_code(
    make_hasher_source(groupby_key_descriptors()),
    make_comparator_source(groupby_key_descriptors()),
    dbcompiler::NvrtcSource{count_init_src, "aggregate_init.cu"},
    make_local_update_source(),
    make_local_extract_source(),
    /*use_preagg=*/true);
  dbcompiler::GlobalGroupbyCodeContainer global_code(
    make_hasher_source(partial_descriptors()),
    make_comparator_source(partial_descriptors()),
    dbcompiler::NvrtcSource{count_init_src, "aggregate_init.cu"},
    make_global_update_source(),
    make_global_extract_source());

  dbcompiler::compile_in_parallel(
    {&orders_filter_code, &build_code, &semi_join_code, &local_code, &global_code});

  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms = dbcompiler::queries::time_runs(/*num_runs=*/5, /*query_id=*/"TPC-H Q4", [&] {
    // Pipeline 1: scan + date-filter orders, then build the semi-join hash table and Bloom filter
    // over the qualifying orders (build_output_column 2 = o_orderpriority, emitted by the emit
    // source).
    std::unique_ptr<dbcompiler::Operator> orders_scan = dbcompiler::queries::make_tpch_scan(
      &catalog, "orders", {0u, 1u, 2u}, memory_resources.staging, memory_resources.io_cache);
    dbcompiler::FilterOperator orders_filter(&orders_filter_code);
    // Resolve the date filter's position list on the join key (o_orderkey, col 0) once, so the
    // build hasher and the semi-join probe predicate read it densely instead of indirecting per
    // access. The build buffers the chunk by value, so the materialized key buffer lives through
    // probe and emit.
    dbcompiler::MaterializeOperator orders_key_materialize(
      /*relocation_requests=*/{},
      /*materialize_requests=*/
      dbcompiler::build_materialize_requests(
        {0u},
        dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                          dbcompiler::RowLayout::dense}));
    dbcompiler::JoinBuildMultiChunkOperator build(
      &build_code,
      /*build_output_column_indices=*/{2u},
      /*build_output_column_types=*/{key_column_types[0]},
      /*enable_bloom_filter=*/true);
    {
      dbcompiler::Operator* build_pipeline[] = {
        orders_scan.get(), &orders_filter, &orders_key_materialize, &build};
      dbcompiler::queries::execute_pipeline(
        build_pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
    }

    // Pipeline 2: scan lineitem and probe; the probe marks the matched build rows in a shared
    // mask. The fused predicate applies l_commitdate < l_receiptdate, so no separate lineitem
    // filter is needed.
    dbcompiler::SemiJoinBuildLeftProbeOperator semi_probe(&semi_join_code, &build);
    {
      std::unique_ptr<dbcompiler::Operator> lineitem_scan = dbcompiler::queries::make_tpch_scan(
        &catalog, "lineitem", {0u, 1u, 2u}, memory_resources.staging, memory_resources.io_cache);
      dbcompiler::Operator* probe_pipeline[] = {lineitem_scan.get(), &semi_probe};
      dbcompiler::queries::execute_pipeline(
        probe_pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
    }

    // Pipeline 3: emit the matched orders rows (projected to o_orderpriority) and group + count.
    dbcompiler::GlobalGroupbyResultOperator global_groupby(
      &global_code, count_state_size, {0u}, key_column_types, agg_column_types, false);
    {
      dbcompiler::SemiJoinBuildLeftEmitOperator emit(&build, &semi_probe);
      // Resolve the emit's position list on the groupby key (o_orderpriority, col 0) per emitted
      // chunk, so the local groupby hashes and compares it densely. The gathered StringView words
      // keep referencing the build chunk's varlen, which outlives this pipeline.
      dbcompiler::MaterializeOperator groupby_key_materialize(
        /*relocation_requests=*/{},
        /*materialize_requests=*/
        dbcompiler::build_materialize_requests(
          {0u},
          dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                            dbcompiler::RowLayout::dense}));
      dbcompiler::LocalGroupbyOperator local_groupby(
        &local_code, count_state_size, {0u}, key_column_types, agg_column_types);
      dbcompiler::Operator* groupby_pipeline[] = {
        &emit, &groupby_key_materialize, &local_groupby, &global_groupby};
      dbcompiler::execute_single_thread(groupby_pipeline, stream, mr);
    }

    // ORDER BY o_orderpriority.
    dbcompiler::ResultEmitter emit_groupby(&global_groupby, dbcompiler::ResultEmission::transfer);
    dbcompiler::PrecompiledGlobalSortOperator global_sort({{.column_idx = 0}});
    dbcompiler::Operator* sort_pipeline[] = {&emit_groupby, &global_sort};
    dbcompiler::execute_single_thread(sort_pipeline, stream, mr);

    result = global_sort.release_result();
    stream.synchronize();
  });

  dbcompiler::queries::write_table_to_parquet(
    std::move(result), "tpch_q4.parquet", {"o_orderpriority", "order_count"}, stream, mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
