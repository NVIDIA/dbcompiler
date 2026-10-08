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

The compressed form of Q4: l_orderkey is RLE over LINEAR run values, o_orderkey is referenced
against a whole-column line, and o_orderdate keeps whole-column FOR.

o_orderkey fits a line well: it is generated in order with a slope of roughly four, so its residuals
need only 5 bits on SF100 (12.8x), whereas
whole-column FOR leaves 30 (2.1x). The column is read once, through the gather the date filter's
position list drives, so only the qualifying rows are decoded.

o_orderdate keeps whole-column FOR because a local minimum buys it nothing: its absolute day number
is wider than its column-wide range.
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
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/result_emitter.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>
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
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// Rows per loaded catalog partition; the in-memory scan emits one partition per chunk.
constexpr dbcompiler::SizeType load_chunk_rows = 200'000'000;

// o_orderdate is stored as int32 days since the 1970-01-01 epoch:
//   date '1993-07-01' -> 8582, date '1993-10-01' (+ 3 months) -> 8674.
constexpr int orderdate_lo = 8582;
constexpr int orderdate_hi = 8674;

// Q4 builds the semi-join hash table on the (much smaller) filtered orders, so orders is the build
// (left) side and lineitem is the probe (right) side. The build-side Bloom filter, populated from
// o_orderkey, lets the probe reject the large majority of lineitem rows whose orderkey is not among
// the qualifying orders before touching the hash table.

// orders projection:
// col 0 o_orderkey (int64, LINEAR)
// col 1 o_orderdate (DATE/int32, FOR-bitpacked)
// col 2 o_orderpriority (STRING)
//
// lineitem projection:
// col 0 l_orderkey (int64, RLE encoded)
// col 1 l_commitdate (DATE/int32, FOR-bitpacked)
// col 2 l_receiptdate (DATE/int32, FOR-bitpacked)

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

/// The projected orders columns as ingested: o_orderkey referenced against a line,
/// o_orderdate whole-column FOR-bitpacked, o_orderpriority plain. None of them indirects through a
/// position list.
std::vector<ColumnDescriptor> orders_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = linear_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

/// Only the packed o_orderdate bytes (col 1) are staged into the filter's shared tile.
std::vector<dbcompiler::SizeType> const filter_preload_columns = {1u};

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

// o_orderdate >= 1993-07-01 and o_orderdate < 1993-10-01. The packed date data is staged in shared
// memory, so the binding decodes it out of the current tile.
dbcompiler::NvrtcSource make_orders_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, orders_descriptors(), filter_preload_columns)
    .bind("orderdate", 1)
    .set_body("  return orderdate >= 8582 && orderdate < 8674;")
    .render("orders_filter.cu");
}

// Build-side hasher on o_orderkey (col 0, int64). The materialize ahead of the build resolves the
// key to a dense, decoded column, so it is described here as plain and lands in slot 0; the
// remaining orders columns follow it and do not affect that slot.
std::string const orderkey_build_hasher_src = dbcompiler::queries::make_int64_join_hasher_src(
  "row_hash_left", {ColumnDescriptor{.type = DataType{DataType::INT64}}}, 0u);

// Probe-side run hasher: hashes one int64 l_orderkey run value. Must agree with the build hasher
// (row_hash_left) so equal keys hash identically and the Bloom/slot protocol lines up.
std::string const rle_probe_hash_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_hash(long long run_value) {
  return xxhash32(static_cast<unsigned long long>(run_value), 0u);
}
)";

/// The probe kernel consumes RLE `l_orderkey`; the fragment reads only the date columns.
std::vector<ColumnDescriptor> lineitem_probe_descriptors(
  std::shared_ptr<CodecSpec const> const& orderkey_spec)
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}, .value_spec = orderkey_spec},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()}};
}

// The residual runs per candidate run-member: l_commitdate (probe col 1) < l_receiptdate (col 2).
// Nothing is read from the build side.
dbcompiler::NvrtcSource make_rle_probe_residual_source(
  std::shared_ptr<CodecSpec const> const& orderkey_spec)
{
  return FragmentBuilder{FragmentKind::rle_probe_residual}
    .set_columns(FragmentSide::primary, lineitem_probe_descriptors(orderkey_spec))
    .bind("commitdate", 1, FragmentSide::primary)
    .bind("receiptdate", 2, FragmentSide::primary)
    .set_body("  return commitdate < receiptdate;")
    .render("rle_probe_residual.cu");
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

  // Keep the loader and generated descriptors on the same resolved encoding.
  ColumnEncoding const orderkey_encoding = dbcompiler::queries::resolve_column_encoding(
    ColumnEncodingPolicy{
      .device = ColumnEncoding{.value_spec = rle_spec(linear_spec(), plain_spec())},
      .host   = ColumnEncoding{.value_spec = rle_spec(linear_spec(), delta_bitpack_spec())}},
    cmd_arguments->input_location);

  // o_orderkey and l_orderkey must share a width so their hashes agree; use INT64 (scale-safe).
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "orders",
    {"o_orderkey", "o_orderdate", "o_orderpriority"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "orders.parquet")},
    {ColumnEncoding{.value_spec = linear_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{}},
    /*soft_row_limit=*/load_chunk_rows,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);

  // Load l_orderkey as RLE with LINEAR run values and the date columns as whole-column FOR.
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_orderkey", "l_commitdate", "l_receiptdate"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "lineitem.parquet")},
    {orderkey_encoding,
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()}},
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
  dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer rle_probe_code(
    dbcompiler::NvrtcSource{rle_probe_hash_src, "rle_probe_hash.cu"},
    make_rle_probe_residual_source(orderkey_encoding.value_spec),
    dbcompiler::CodecKind::linear);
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

  dbcompiler::queries::compile_in_parallel(
    {&orders_filter_code, &build_code, &rle_probe_code, &local_code, &global_code});

  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms = dbcompiler::queries::time_runs(
    /*num_runs=*/5, /*query_id=*/"TPC-H Q4 compressed", [&] {
      // Pipeline 1: scan + date-filter orders, then build the semi-join hash table and Bloom filter
      // over the qualifying orders (build_output_column 2 = o_orderpriority, emitted by the emit
      // source).
      dbcompiler::TableScanOperator orders_scan(&catalog, "orders", {0u, 1u, 2u});
      dbcompiler::FilterOperator orders_filter(&orders_filter_code);
      // Resolve the date filter's position list on the join key (o_orderkey, col 0) once, so the
      // build hasher and the semi-join probe predicate read it densely instead of indirecting per
      // access. This is the LINEAR decode-gather path: only the qualifying rows are decoded.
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
          &orders_scan, &orders_filter, &orders_key_materialize, &build};
        dbcompiler::execute_single_thread(build_pipeline, stream, mr);
      }

      // Pipeline 2: scan lineitem (whole RLE partitions) and probe; the run-oriented probe marks
      // the matched build rows in a shared mask. Its JIT fragments apply the key hash and the fused
      // l_commitdate < l_receiptdate predicate, so no separate lineitem filter is needed.
      dbcompiler::RleSemiJoinBuildLeftProbeOperator rle_probe(
        &rle_probe_code, &build, /*build_key_column_idx=*/0, /*probe_key_column_idx=*/0);
      {
        dbcompiler::TableScanOperator lineitem_scan(&catalog, "lineitem", {0u, 1u, 2u});
        // Host input keeps the RLE run boundaries delta-bitpacked. Restore only those boundaries so
        // the probe can binary-search the runs; device input already satisfies this target.
        dbcompiler::MaterializeOperator probe_key_materialize(
          /*relocation_requests=*/{},
          /*materialize_requests=*/
          dbcompiler::build_materialize_requests(
            {0u},
            dbcompiler::MaterializationTarget{dbcompiler::AccessClass::searchable,
                                              dbcompiler::RowLayout::dense}));
        dbcompiler::Operator* probe_pipeline[] = {
          &lineitem_scan, &probe_key_materialize, &rle_probe};
        dbcompiler::execute_single_thread(probe_pipeline, stream, mr);
      }

      // Pipeline 3: emit the matched orders rows (projected to o_orderpriority) and group + count.
      dbcompiler::GlobalGroupbyResultOperator global_groupby(
        &global_code, count_state_size, {0u}, key_column_types, agg_column_types, false);
      {
        dbcompiler::RleSemiJoinBuildLeftEmitOperator emit(&build, &rle_probe);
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

  dbcompiler::queries::write_table_to_parquet(std::move(result),
                                              "tpch_q4_compressed.parquet",
                                              {"o_orderpriority", "order_count"},
                                              stream,
                                              mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
