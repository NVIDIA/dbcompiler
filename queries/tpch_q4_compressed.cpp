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
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>
#include <dbcompiler/operator/single_emitter.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/operator/table_scan.hpp>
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
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr dbcompiler::SizeType chunk_size = 200'000'000;

// o_orderdate is stored as int32 days since the 1970-01-01 epoch:
//   date '1993-07-01' -> 8582, date '1993-10-01' (+ 3 months) -> 8674.
constexpr int orderdate_lo = 8582;
constexpr int orderdate_hi = 8674;

// Q4 builds the semi-join hash table on the (much smaller) filtered orders, so orders is the build
// (left) side and lineitem is the probe (right) side. The build-side Bloom filter, populated from
// o_orderkey, lets the probe reject the large majority of lineitem rows whose orderkey is not among
// the qualifying orders before touching the hash table.

// orders projection:
// col 0 o_orderkey (int64, FOR-bitpacked)
// col 1 o_orderdate (DATE/int32, FOR-bitpacked)
// col 2 o_orderpriority (STRING)
//
// lineitem projection:
// col 0 l_orderkey (int64, RLE encoded)
// col 1 l_commitdate (DATE/int32)
// col 2 l_receiptdate (DATE/int32)

// o_orderdate >= 1993-07-01 and o_orderdate < 1993-10-01. The packed date data is staged in shared
// memory, so local_idx addresses the current tile.
std::string const orders_filter_src = R"(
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

// Build-side hasher on o_orderkey (col 0, int64). The filtered orders key is materialized before
// build, so row_idx directly addresses the key buffer.
std::string const orderkey_build_hasher_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash_left(void const* const* columns, unsigned int row_idx) {
  auto const* keys = static_cast<unsigned long long const*>(column_data(columns, 0));
  return xxhash32(keys[row_idx], 0u);
}
)";

// Probe-side run hasher: hashes one int64 l_orderkey run value. Must agree with the build hasher
// (row_hash_left) so equal keys hash identically and the Bloom/slot protocol lines up.
std::string const rle_probe_hash_src = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int rle_probe_hash(long long run_value) {
  return xxhash32(static_cast<unsigned long long>(run_value), 0u);
}
)";

// Probe-side residual for the EXISTS subquery. The run's key equality is checked in the kernel, so
// this applies only the non-key condition l_commitdate < l_receiptdate to one probe (lineitem) row
// (l_commitdate is column 1, l_receiptdate column 2). The build columns/row are unused here.
std::string const rle_probe_residual_src = R"(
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

// --- Groupby fragments: group by o_orderpriority (STRING), aggregate count(*). ---
// The local groupby consumes materialized o_orderpriority, so the local fragments read it directly.
// The local output is dense, so the global fragments also read it directly.

std::string const local_groupby_hasher_src = R"(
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

std::string const local_groupby_comparator_src = R"(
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

std::string const global_groupby_hasher_src = R"(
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

std::string const global_groupby_comparator_src = R"(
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

// count(*) aggregate: the state is a single int64 counter.
std::string const count_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

// Local update folds one matched orders row into the count.
std::string const count_local_update_src = R"(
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

// Global update merges a local partial count (column 1) into the count.
std::string const count_global_update_src = R"(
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

// Local extract: copy the materialized o_orderpriority StringView word into output key column 0 and
// the count into output column 1. The operator's varlen fixup then compacts the long-string bytes
// the copied word still references in the source column.
std::string const local_groupby_extract_src = R"(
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

// Global extract: write a packed (chunk_idx, row_idx) reference for the string key (resolved
// against the stored partial chunks by the operator's varlen gather), and copy the merged count.
std::string const global_groupby_extract_src = R"(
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

// ORDER BY o_orderpriority (output key column 0), ascending.
std::string const sort_less_src = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>

using namespace dbcompiler;

extern "C" __device__ bool sort_less(void const* const* columns,
                                     unsigned int lhs_row_idx,
                                     unsigned int rhs_row_idx) {
  return string_column_compare(columns, 0, lhs_row_idx, columns, 0, rhs_row_idx) < 0;
}
)";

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

  using dbcompiler::Compression;
  using dbcompiler::DataType;

  // o_orderkey and l_orderkey must share a width so their hashes agree; use INT64 (scale-safe).
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "orders",
    {"o_orderkey", "o_orderdate", "o_orderpriority"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "orders.parquet")},
    {Compression::FOR_BITPACK, Compression::FOR_BITPACK, Compression::NONE},
    /*soft_row_limit=*/chunk_size,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);

  // Register lineitem with l_orderkey marked RLE, then load: the parquet loader run-length-encodes
  // the key column on the device as it ingests, so the catalog holds the RLE blob. l_commitdate and
  // l_receiptdate stay dense (the probe kernel reads them per row for the fused predicate).
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_orderkey", "l_commitdate", "l_receiptdate"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "lineitem.parquet")},
    {Compression::RLE, Compression::NONE, Compression::NONE},
    /*soft_row_limit=*/chunk_size,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  std::vector<DataType> const key_column_types    = {DataType{DataType::STRING}};
  std::vector<DataType> const agg_column_types    = {DataType{DataType::INT64}};
  constexpr dbcompiler::SizeType count_state_size = sizeof(int64_t);

  dbcompiler::initialize_jit_compiler();
  auto const jit_start = std::chrono::steady_clock::now();

  dbcompiler::FilterCodeContainer orders_filter_code(
    dbcompiler::NvrtcSource{orders_filter_src, "orders_filter.cu"});
  dbcompiler::JoinBuildCodeContainer build_code(
    dbcompiler::NvrtcSource{orderkey_build_hasher_src, "row_hash_left.cu"},
    dbcompiler::JoinBuildSide::left);
  dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer rle_probe_code(
    dbcompiler::NvrtcSource{rle_probe_hash_src, "rle_probe_hash.cu"},
    dbcompiler::NvrtcSource{rle_probe_residual_src, "rle_probe_residual.cu"});
  dbcompiler::LocalGroupbyCodeContainer local_code(
    dbcompiler::NvrtcSource{local_groupby_hasher_src, "row_hash.cu"},
    dbcompiler::NvrtcSource{local_groupby_comparator_src, "row_equal.cu"},
    dbcompiler::NvrtcSource{count_init_src, "aggregate_init.cu"},
    dbcompiler::NvrtcSource{count_local_update_src, "aggregate_update.cu"},
    dbcompiler::NvrtcSource{local_groupby_extract_src, "aggregate_extract.cu"});
  dbcompiler::GlobalGroupbyCodeContainer global_code(
    dbcompiler::NvrtcSource{global_groupby_hasher_src, "row_hash.cu"},
    dbcompiler::NvrtcSource{global_groupby_comparator_src, "row_equal.cu"},
    dbcompiler::NvrtcSource{count_init_src, "aggregate_init.cu"},
    dbcompiler::NvrtcSource{count_global_update_src, "aggregate_update.cu"},
    dbcompiler::NvrtcSource{global_groupby_extract_src, "aggregate_extract.cu"});
  dbcompiler::SortCodeContainer sort_code(dbcompiler::NvrtcSource{sort_less_src, "sort_less.cu"});

  dbcompiler::compile_in_parallel(
    {&orders_filter_code, &build_code, &rle_probe_code, &local_code, &global_code, &sort_code});

  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms = dbcompiler::queries::time_runs(
    /*num_runs=*/5, /*query_id=*/"TPC-H Q4 RLE + FOR-bitpack", [&] {
      // Pipeline 1: scan + date-filter orders, then build the semi-join hash table and Bloom filter
      // over the qualifying orders (build_output_column 2 = o_orderpriority, emitted by the emit
      // source).
      dbcompiler::TableScanOperator orders_scan(&catalog, "orders", {0u, 1u, 2u}, chunk_size);
      dbcompiler::FilterOperator orders_filter(&orders_filter_code, /*preload_columns=*/{1u});
      // Resolve the date filter's position list on the join key (o_orderkey, col 0) once, so the
      // build hasher and the semi-join probe predicate read it densely instead of indirecting per
      // access.
      dbcompiler::MaterializeOperator orders_key_materialize(/*preload_columns=*/{},
                                                             /*resolve_columns=*/{0u});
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
      dbcompiler::RleSemiJoinBuildLeftProbeOperator rle_probe(&rle_probe_code, &build);
      {
        dbcompiler::TableScanOperator lineitem_scan(&catalog, "lineitem", {0u, 1u, 2u}, chunk_size);
        dbcompiler::Operator* probe_pipeline[] = {&lineitem_scan, &rle_probe};
        dbcompiler::execute_single_thread(probe_pipeline, stream, mr);
      }

      // Pipeline 3: emit the matched orders rows (projected to o_orderpriority) and group + count.
      dbcompiler::GlobalGroupbyOperator global_groupby(
        &global_code, count_state_size, {0u}, key_column_types, agg_column_types);
      {
        dbcompiler::RleSemiJoinBuildLeftEmitOperator emit(&build, &rle_probe);
        // Resolve the emit's position list on the groupby key (o_orderpriority, col 0) per emitted
        // chunk, so the local groupby hashes and compares it densely. The gathered StringView words
        // keep referencing the build chunk's varlen, which outlives this pipeline.
        dbcompiler::MaterializeOperator groupby_key_materialize(/*preload_columns=*/{},
                                                                /*resolve_columns=*/{0u});
        dbcompiler::LocalGroupbyOperator local_groupby(
          &local_code, count_state_size, {0u}, key_column_types, agg_column_types);
        dbcompiler::Operator* groupby_pipeline[] = {
          &emit, &groupby_key_materialize, &local_groupby, &global_groupby};
        dbcompiler::execute_single_thread(groupby_pipeline, stream, mr);
      }

      // ORDER BY o_orderpriority.
      dbcompiler::SingleEmitter<dbcompiler::GlobalGroupbyOperator> emit_groupby(&global_groupby);
      dbcompiler::GlobalSortOperator global_sort(&sort_code);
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
