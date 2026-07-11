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
-- TPC-H Query 1
select
        l_returnflag,
        l_linestatus,
        sum(l_quantity) as sum_qty,
        sum(l_extendedprice) as sum_base_price,
        sum(l_extendedprice * (1 - l_discount)) as sum_disc_price,
        sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) as sum_charge,
        avg(l_quantity) as avg_qty,
        avg(l_extendedprice) as avg_price,
        avg(l_discount) as avg_disc,
        count(*) as count_order
from
        lineitem
where
        l_shipdate <= date '1998-12-01' - interval '90' day
group by
        l_returnflag,
        l_linestatus
order by
        l_returnflag,
        l_linestatus
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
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
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr dbcompiler::SizeType chunk_size = 200'000'000;

// Projected lineitem columns:
//   col 0: l_returnflag     (STRING,            DICT_FOR_BITPACK)
//   col 1: l_linestatus     (STRING,            DICT_FOR_BITPACK)
//   col 2: l_quantity       (DECIMAL64 scale 2, DICT_FOR_BITPACK, staged indices: aggregate)
//   col 3: l_extendedprice  (DECIMAL64 scale 2, FOR-bitpacked int64, staged: aggregate)
//   col 4: l_discount       (DECIMAL64 scale 2, FOR-bitpacked int64, staged: aggregate)
//   col 5: l_tax            (DECIMAL64 scale 2, FOR-bitpacked int64, staged: aggregate)
//   col 6: l_shipdate       (DATE,              FOR-bitpacked int32, staged: mapping/filter)

// Filter literal:
//   date '1998-12-01' - interval '90' day = 1998-09-02 -> days <= 10471
// l_shipdate (col 6) is FOR-bitpacked and staged into the mapping tile, so it is decoded from the
// shared slice at local_idx.
std::string const filter_src = R"(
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

// Hash the two string group keys, l_returnflag (col 0) and l_linestatus (col 1), by chaining
// xxHash32 across both StringView words. Both keys are DICT_FOR_BITPACK-encoded at load time. A
// null position-list slot means the keys are already materialized (the global group-by stage reads
// local-stage output), so the row indexes the dictionary directly.
std::string const string_key_hasher_src = R"(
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

// Compare the two string group keys, l_returnflag (col 0) and l_linestatus (col 1), for equality.
std::string const string_key_comparator_src = R"(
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
// AggState layout. The AggState layout is shared by the local and global groupby stages -- both
// allocate a sizeof(int64_t) * 6 aggregate slot, run this same init_src over it, and accumulate
// into this exact struct.
std::string const agg_preamble_src = R"(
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

std::string const init_src = agg_preamble_src + R"(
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

std::string const local_update_src = agg_preamble_src + R"(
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

std::string const global_update_src = agg_preamble_src + R"(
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

std::string const local_extract_src = agg_preamble_src + R"(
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

std::string const sort_less_src = R"(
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

std::string const global_extract_src = agg_preamble_src + R"(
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

  using dbcompiler::Compression;
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_returnflag",
     "l_linestatus",
     "l_quantity",
     "l_extendedprice",
     "l_discount",
     "l_tax",
     "l_shipdate"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "lineitem.parquet")},
    {Compression::DICT_FOR_BITPACK,
     Compression::DICT_FOR_BITPACK,
     Compression::DICT_FOR_BITPACK,
     Compression::FOR_BITPACK,
     Compression::FOR_BITPACK,
     Compression::FOR_BITPACK,
     Compression::FOR_BITPACK},
    /*soft_row_limit=*/chunk_size,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  std::vector<DataType> const key_column_types       = {DataType{DataType::STRING},
                                                        DataType{DataType::STRING}};
  std::vector<DataType> const local_agg_column_types = {
    DataType{DataType::DECIMAL64, /*scale=*/2},
    DataType{DataType::DECIMAL64, /*scale=*/2},
    DataType{DataType::DECIMAL64, /*scale=*/4},
    DataType{DataType::DECIMAL64, /*scale=*/4},
    DataType{DataType::DECIMAL64, /*scale=*/2},
    DataType{DataType::INT64},
  };
  std::vector<DataType> const final_agg_column_types = {
    DataType{DataType::DECIMAL64, /*scale=*/2},
    DataType{DataType::DECIMAL64, /*scale=*/2},
    DataType{DataType::DECIMAL64, /*scale=*/4},
    DataType{DataType::DECIMAL64, /*scale=*/4},
    DataType{DataType::DECIMAL64, /*scale=*/2},
    DataType{DataType::DECIMAL64, /*scale=*/2},
    DataType{DataType::DECIMAL64, /*scale=*/2},
    DataType{DataType::INT64},
  };

  dbcompiler::initialize_jit_compiler();
  auto const jit_start = std::chrono::steady_clock::now();
  dbcompiler::LocalGroupbyCodeContainer local_code(
    dbcompiler::NvrtcSource{string_key_hasher_src, "row_hash.cu"},
    dbcompiler::NvrtcSource{string_key_comparator_src, "row_equal.cu"},
    dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
    dbcompiler::NvrtcSource{local_update_src, "aggregate_update.cu"},
    dbcompiler::NvrtcSource{local_extract_src, "aggregate_extract.cu"},
    dbcompiler::NvrtcSource{filter_src, "filter_predicate.cu"},
    /*use_preagg=*/true);
  dbcompiler::GlobalGroupbyCodeContainer global_code(
    dbcompiler::NvrtcSource{string_key_hasher_src, "row_hash.cu"},
    dbcompiler::NvrtcSource{string_key_comparator_src, "row_equal.cu"},
    dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
    dbcompiler::NvrtcSource{global_update_src, "aggregate_update.cu"},
    dbcompiler::NvrtcSource{global_extract_src, "aggregate_extract.cu"});
  dbcompiler::SortCodeContainer sort_code(dbcompiler::NvrtcSource{sort_less_src, "sort_less.cu"});
  dbcompiler::compile_in_parallel({&local_code, &global_code, &sort_code});
  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms = dbcompiler::queries::time_runs(/*num_runs=*/5, /*query_id=*/"TPC-H Q1", [&] {
    // Columns: ["l_returnflag", "l_linestatus", "l_quantity", "l_extendedprice", "l_discount",
    // "l_tax", "l_shipdate"]
    dbcompiler::TableScanOperator scan(
      &catalog, "lineitem", {0u, 1u, 2u, 3u, 4u, 5u, 6u}, chunk_size);
    dbcompiler::MaterializeOperator preload_keys_and_quantity_dictionary(
      /*preload_columns=*/{{.column_idx = 0u, .buffers = dbcompiler::all_buffers},
                           {.column_idx = 1u, .buffers = dbcompiler::all_buffers},
                           {.column_idx = 2u, .buffers = dbcompiler::dictionary_buffers}},
      /*resolve_columns=*/{});
    dbcompiler::LocalGroupbyOperator local_groupby(&local_code,
                                                   sizeof(int64_t) * 6,
                                                   /*key_input_column_indices=*/{0u, 1u},
                                                   key_column_types,
                                                   local_agg_column_types,
                                                   /*mapping_preload_columns=*/{6u},
                                                   /*aggregate_preload_columns=*/{2u, 3u, 4u, 5u});
    dbcompiler::GlobalGroupbyOperator global_groupby(
      &global_code, sizeof(int64_t) * 6, {0u, 1u}, key_column_types, final_agg_column_types);
    dbcompiler::Operator* pipeline_ops[] = {
      &scan, &preload_keys_and_quantity_dictionary, &local_groupby, &global_groupby};
    dbcompiler::execute_single_thread(pipeline_ops, stream, mr);

    dbcompiler::SingleEmitter<dbcompiler::GlobalGroupbyOperator> emit_groupby(&global_groupby);
    dbcompiler::GlobalSortOperator global_sort(&sort_code);
    dbcompiler::Operator* sort_pipeline[] = {&emit_groupby, &global_sort};
    dbcompiler::execute_single_thread(sort_pipeline, stream, mr);
    result = global_sort.release_result();

    stream.synchronize();
  });

  // result is already sorted; write_table_to_parquet's to_cudf conversion resolves the sort's
  // position list.
  dbcompiler::queries::write_table_to_parquet(std::move(result),
                                              "tpch_q1_compressed.parquet",
                                              {"l_returnflag",
                                               "l_linestatus",
                                               "sum_qty",
                                               "sum_base_price",
                                               "sum_disc_price",
                                               "sum_charge",
                                               "avg_qty",
                                               "avg_price",
                                               "avg_disc",
                                               "count_order"},
                                              stream,
                                              mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);
  return 0;
}
