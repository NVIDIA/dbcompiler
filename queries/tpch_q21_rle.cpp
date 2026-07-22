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
-- TPC-H Query 21, run with lineitem's l_orderkey run-length encoded.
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
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/anti_join.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/rle_anti_join.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>
#include <dbcompiler/operator/semi_join.hpp>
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

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr dbcompiler::SizeType chunk_size = 200'000'000;

// ---------------------------------------------------------------------------------------------
// Key hashers. All join keys are INT64. The source builder is shared via helper.hpp.
// ---------------------------------------------------------------------------------------------

using dbcompiler::queries::make_int64_join_hasher_src;
using dbcompiler::queries::make_int64_join_hasher_src_legacy;

std::string const hash_right_col0_src =
  make_int64_join_hasher_src_legacy("row_hash_right", 0u, /*resolve_pos_list=*/false);
std::string const hash_left_col0_src =
  make_int64_join_hasher_src_legacy("row_hash_left", 0u, /*resolve_pos_list=*/true);
// The lineitem-supplier probe TMA-stages the FOR-bitpacked l_suppkey column and hashes the decoded
// value from the shared tile.
std::string const hash_left_col1_src = R"(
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
// The supplier-nation probe reads a fresh dense supplier scan.
std::string const hash_left_col2_src =
  make_int64_join_hasher_src("row_hash_left", 2u, /*resolve_pos_list=*/false);

// ---------------------------------------------------------------------------------------------
// Dimension filter.
// ---------------------------------------------------------------------------------------------

// n_name == 'SAUDI ARABIA' (col 1).
std::string const nation_filter_src = R"(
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

// ---------------------------------------------------------------------------------------------
// Join predicates, in logical (left, right) order.
// ---------------------------------------------------------------------------------------------

// supplier (left) inner join nation (right): s_nationkey (left col 2) == n_nationkey (right col 0).
std::string const supplier_nation_predicate_src = R"(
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
// with the l1 predicate l_receiptdate (left col 3) > l_commitdate (left col 2) fused in. The three
// referenced lineitem columns are FOR-bitpacked and TMA-staged; l_orderkey (col 0) stays RLE
// encoded through this join and is decoded later by the materialize step.
std::string const lineitem_supplier_predicate_src = R"(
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

// lineitem-orders semi-join (left = l1 candidate, right = orders), with the o_orderstatus = 'F'
// filter fused into the join condition: candidate.l_orderkey (left col 0) == o_orderkey (right col
// 0) and o_orderstatus (right col 1) == 'F'.
std::string const orders_f_equal_predicate_src = R"(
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
std::string const exists_rle_residual_src = R"(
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

// NOT EXISTS residual: candidate.l_suppkey (build col 1) != l3.l_suppkey (probe col 1)
// and l3.l_receiptdate (probe col 3) > l3.l_commitdate (probe col 2). The key hash is the shared
// orderkey_rle_hash_src above.
std::string const not_exists_rle_residual_src = R"(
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

// ---------------------------------------------------------------------------------------------
// Group by s_name (STRING), aggregate count(*).
// ---------------------------------------------------------------------------------------------

std::string const groupby_hasher_src = R"(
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

std::string const groupby_comparator_src = R"(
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

// count(*): the state is a single int64 counter.
std::string const count_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

// Local update folds one qualifying l1 row into the count.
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

// Local extract: copy the materialized s_name StringView word into output key column 0 and the
// count into column 1. The operator's varlen fixup compacts the bytes the word references.
std::string const local_groupby_extract_src = R"(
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

  using dbcompiler::Compression;
  using dbcompiler::DataType;
  using dbcompiler::NvrtcSource;

  // All identifier columns use INT64.
  auto const& dataset = cmd_arguments->dataset_path;
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "nation",
    {"n_nationkey", "n_name"},
    {dbcompiler::queries::tpch_table_path(dataset, "nation.parquet")},
    {dbcompiler::Compression::NONE, dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "supplier",
    {"s_suppkey", "s_name", "s_nationkey"},
    {dbcompiler::queries::tpch_table_path(dataset, "supplier.parquet")},
    {dbcompiler::Compression::NONE, dbcompiler::Compression::NONE, dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "orders",
    {"o_orderkey", "o_orderstatus"},
    {dbcompiler::queries::tpch_table_path(dataset, "orders.parquet")},
    {dbcompiler::Compression::NONE, dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_orderkey", "l_suppkey", "l_commitdate", "l_receiptdate"},
    {dbcompiler::queries::tpch_table_path(dataset, "lineitem.parquet")},
    {Compression::RLE,
     Compression::FOR_BITPACK,
     Compression::FOR_BITPACK,
     Compression::FOR_BITPACK},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  dbcompiler::initialize_jit_compiler();
  auto const jit_start = std::chrono::steady_clock::now();

  // One build-right hasher (hash col 0) shared by two builds (nation, supplier).
  dbcompiler::JoinBuildCodeContainer right_build_code(
    NvrtcSource{hash_right_col0_src, "row_hash_right.cu"}, dbcompiler::JoinBuildSide::right);
  // Build-left hash on l1.l_orderkey, shared by the three l1-keyed candidate builds: NOT EXISTS,
  // the orders semi-join, and EXISTS.
  dbcompiler::JoinBuildCodeContainer l1_build_code(
    NvrtcSource{hash_left_col0_src, "row_hash_left.cu"}, dbcompiler::JoinBuildSide::left);

  dbcompiler::FilterCodeContainer nation_filter_code(
    NvrtcSource{nation_filter_src, "nation_filter.cu"});

  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer supplier_nation_probe_code(
    NvrtcSource{hash_left_col2_src, "row_hash_left.cu"},
    NvrtcSource{supplier_nation_predicate_src, "row_predicate.cu"});
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer lineitem_supplier_probe_code(
    NvrtcSource{hash_left_col1_src, "row_hash_left.cu"},
    NvrtcSource{lineitem_supplier_predicate_src, "row_predicate.cu"});
  // EXISTS now probes the RLE-encoded l_orderkey run by run.
  dbcompiler::RleSemiJoinBuildLeftProbeCodeContainer exists_probe_code(
    NvrtcSource{orderkey_rle_hash_src, "rle_probe_hash.cu"},
    NvrtcSource{exists_rle_residual_src, "rle_probe_residual.cu"});
  dbcompiler::SemiJoinBuildLeftProbeCodeContainer orders_semi_probe_code(
    NvrtcSource{hash_right_col0_src, "row_hash_right.cu"},
    NvrtcSource{orders_f_equal_predicate_src, "row_predicate.cu"});
  // NOT EXISTS also probes the RLE-encoded l_orderkey run by run, sharing the self-join run hash.
  dbcompiler::RleAntiJoinBuildLeftProbeCodeContainer not_exists_probe_code(
    NvrtcSource{orderkey_rle_hash_src, "rle_probe_hash.cu"},
    NvrtcSource{not_exists_rle_residual_src, "rle_probe_residual.cu"});

  dbcompiler::LocalGroupbyCodeContainer local_code(
    NvrtcSource{groupby_hasher_src, "row_hash.cu"},
    NvrtcSource{groupby_comparator_src, "row_equal.cu"},
    NvrtcSource{count_init_src, "aggregate_init.cu"},
    NvrtcSource{count_local_update_src, "aggregate_update.cu"},
    NvrtcSource{local_groupby_extract_src, "aggregate_extract.cu"});
  dbcompiler::GlobalGroupbyCodeContainer global_code(
    NvrtcSource{groupby_hasher_src, "row_hash.cu"},
    NvrtcSource{groupby_comparator_src, "row_equal.cu"},
    NvrtcSource{count_init_src, "aggregate_init.cu"},
    NvrtcSource{count_global_update_src, "aggregate_update.cu"},
    NvrtcSource{global_groupby_extract_src, "aggregate_extract.cu"});

  dbcompiler::compile_in_parallel({&right_build_code,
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
    dbcompiler::queries::time_runs(/*num_runs=*/5, /*query_id=*/"TPC-H Q21 RLE", [&] {
      using dbcompiler::DistinctKeyInnerJoinProbeOperator;
      using dbcompiler::FilterOperator;
      using dbcompiler::GlobalGroupbyOperator;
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
      using dbcompiler::SingleEmitter;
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
      RleAntiJoinBuildLeftProbeOperator not_exists_probe(&not_exists_probe_code, &build_l1_anti);

      // The NOT EXISTS survivors, keyed on l_orderkey, carrying (l_orderkey, l_suppkey, s_name).
      // This is what the orders semi-join probes.
      JoinBuildMultiChunkOperator build_orders_semi(
        &l1_build_code, /*build_output=*/{0u, 1u, 2u}, l1_build_types, /*bloom=*/true);
      SemiJoinBuildLeftProbeOperator orders_semi_probe(&orders_semi_probe_code, &build_orders_semi);

      JoinBuildMultiChunkOperator build_l1_semi(
        &l1_build_code, /*build_output=*/{2u}, {DataType{DataType::STRING}}, /*bloom=*/true);
      RleSemiJoinBuildLeftProbeOperator exists_probe(&exists_probe_code, &build_l1_semi);

      // 1. build_nation: scan nation, filter n_name = 'SAUDI ARABIA', and hash
      //    n_nationkey. Materialize n_nationkey before the build.
      {
        TableScanOperator scan(&catalog, "nation", {0u, 1u}, chunk_size);
        FilterOperator filter(&nation_filter_code);
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u});
        Operator* pipeline[] = {&scan, &filter, &materialize, &build_nation};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 2. build_supplier: scan supplier, inner join nation (s_nationkey == n_nationkey).
      {
        TableScanOperator scan(&catalog, "supplier", {0u, 1u, 2u}, chunk_size);
        DistinctKeyInnerJoinProbeOperator join(&supplier_nation_probe_code, &build_nation);
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u, 1u});
        Operator* pipeline[] = {&scan, &join, &materialize, build_supplier.get()};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 3. build_l1_anti: scan lineitem keeping l_orderkey RLE encoded, inner join supplier on
      //    l_suppkey == s_suppkey with the (l_receiptdate > l_commitdate) predicate fused in, and
      //    hash l_orderkey. The inner join carries l_orderkey (col 0) as an RLE payload with a
      //    matched-row position list; the following l1_materialize gather-decodes its matched rows
      //    (and resolves l_suppkey) into dense columns before the build.
      {
        TableScanOperator scan(&catalog, "lineitem", {0u, 1u, 2u, 3u}, chunk_size);
        DistinctKeyInnerJoinProbeOperator supplier_join(&lineitem_supplier_probe_code,
                                                        build_supplier.get(),
                                                        /*tma_preload_columns=*/{1u, 2u, 3u});
        MaterializeOperator l1_materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u, 1u});
        Operator* pipeline[] = {&scan, &supplier_join, &l1_materialize, &build_l1_anti};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 4. NOT EXISTS: scan lineitem keeping l_orderkey RLE encoded, then
      // run-oriented anti-probe candidate l1 with all lineitem on
      // (l3.l_orderkey = l1.l_orderkey, l3.l_suppkey != l1.l_suppkey,
      // l3.l_receiptdate > l3.l_commitdate). l_orderkey (col 0) is consumed run by run by the
      // probe.
      {
        TableScanOperator scan(&catalog, "lineitem", {0u, 1u, 2u, 3u}, chunk_size);
        Operator* pipeline[] = {&scan, &not_exists_probe};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 5a. Build the NOT EXISTS survivors into a semi join keyed on l_orderkey, carrying l_suppkey
      //     and s_name. Materialize l_orderkey.
      {
        RleAntiJoinBuildLeftEmitOperator emit(&build_l1_anti, &not_exists_probe);
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u});
        Operator* pipeline[] = {&emit, &materialize, &build_orders_semi};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 5b. Semi-join with the orders table: scan orders and probe the candidate on
      //     (l1.l_orderkey == o_orderkey and o_orderstatus = 'F').
      {
        TableScanOperator scan(&catalog, "orders", {0u, 1u}, chunk_size);
        Operator* pipeline[] = {&scan, &orders_semi_probe};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 5c. Emit the orders semi join results and rebuild on l_orderkey for the EXISTS probe.
      {
        SemiJoinBuildLeftEmitOperator emit(&build_orders_semi, &orders_semi_probe);
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u, 1u});
        Operator* pipeline[] = {&emit, &materialize, &build_l1_semi};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 6. EXISTS: semi-probe l1_semi with all lineitem on (l_orderkey ==, l_suppkey !=). The
      //    l_orderkey column stays RLE encoded and is consumed run by run by the probe.
      {
        TableScanOperator scan(&catalog, "lineitem", {0u, 1u}, chunk_size);
        Operator* pipeline[] = {&scan, &exists_probe};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }
      // 7. Emit the surviving EXISTS rows and group by s_name, count(*).
      constexpr dbcompiler::SizeType count_state_size = sizeof(int64_t);
      GlobalGroupbyOperator global_groupby(&global_code,
                                           count_state_size,
                                           {0u},
                                           {DataType{DataType::STRING}},
                                           {DataType{DataType::INT64}});
      {
        RleSemiJoinBuildLeftEmitOperator emit(&build_l1_semi, &exists_probe);
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u});
        LocalGroupbyOperator local_groupby(&local_code,
                                           count_state_size,
                                           {0u},
                                           {DataType{DataType::STRING}},
                                           {DataType{DataType::INT64}});
        Operator* pipeline[] = {&emit, &materialize, &local_groupby, &global_groupby};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      // ORDER BY numwait DESC, s_name ASC.
      SingleEmitter<GlobalGroupbyOperator> emit_groupby(&global_groupby);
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
    std::move(result), "tpch_q21_rle.parquet", {"s_name", "numwait"}, stream, mr, /*limit=*/100);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
