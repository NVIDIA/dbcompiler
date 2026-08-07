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
#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/result_emitter.hpp>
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
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr dbcompiler::SizeType chunk_size = 200'000'000;

// Projected lineitem columns:
//   col 0: l_returnflag     (STRING,            DICT_FOR_BITPACK, staged: mapping)
//   col 1: l_linestatus     (STRING,            DICT_FOR_BITPACK, staged: mapping)
//   col 2: l_quantity       (DECIMAL64 scale 2, DICT_FOR_BITPACK, staged: aggregate)
//   col 3: l_extendedprice  (DECIMAL64 scale 2, FOR-bitpacked int64, staged: aggregate)
//   col 4: l_discount       (DECIMAL64 scale 2, FOR-bitpacked int64, staged: aggregate)
//   col 5: l_tax            (DECIMAL64 scale 2, FOR-bitpacked int64, staged: aggregate)
//   col 6: l_shipdate       (DATE,              FOR-bitpacked int32, staged: mapping/filter)

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;

/// The projected lineitem columns the local groupby stage reads. `DICT_FOR_BITPACK` leaves the
/// dictionary values uncompressed in the data buffer and FOR-bitpacks the codes into a position
/// list, so cols 0-2 gather through a FOR-bitpacked position list; cols 3-6 are whole-column
/// FOR-bitpacked in place.
std::vector<ColumnDescriptor> lineitem_descriptors()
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

/// The local groupby's output, which the global groupby stage reads: the two string group keys
/// followed by the six partial aggregates. The extract fragment writes StringView words densely, so
/// nothing here indirects through a position list and nothing is compressed.
std::vector<ColumnDescriptor> partial_descriptors()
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

/// The global groupby's output: the two string group keys followed by the eight finalized
/// aggregates. It must match `final_agg_column_types` in `run`, because that is the table the
/// extract's writes actually land in.
std::vector<ColumnDescriptor> final_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/4}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/4}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

/// Columns the local groupby stages for its mapping phase: the two dictionary key columns (their
/// codes) and the filter's l_shipdate. Passed to LocalGroupbyOperator so the fragments and the
/// operator cannot disagree.
std::vector<dbcompiler::SizeType> const mapping_preload_columns = {0u, 1u, 6u};

/// Columns the local groupby stages for its aggregate phase: l_quantity's dictionary codes and the
/// three FOR-bitpacked measures.
std::vector<dbcompiler::SizeType> const aggregate_preload_columns = {2u, 3u, 4u, 5u};

// The aggregate state layout, shared by the local and global groupby stages: both allocate a
// sizeof(int64_t) * 6 slot, run the same init fragment over it, and accumulate into this struct.
std::string const agg_state_decl = R"(struct AggState {
  long long sum_qty;
  long long sum_base_price;
  long long sum_disc_price;
  long long sum_charge;
  long long sum_discount;
  long long count_order;
};)";

// The init fragment touches no input columns, so it is plain source rather than a built fragment.
std::string const init_src = R"(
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

// Filter literal:
//   date '1998-12-01' - interval '90' day = 1998-09-02 -> days <= 10471
// l_shipdate (col 6) is FOR-bitpacked and staged into the mapping tile, so the builder decodes it
// from the shared slice at the tile-local row.
dbcompiler::NvrtcSource make_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, lineitem_descriptors(), mapping_preload_columns)
    .bind("shipdate", 6)
    .set_body("  return shipdate <= 10471;")
    .render("filter_predicate.cu");
}

// Hashes the two string group keys by chaining xxHash32 across both StringView words. The two
// groupby stages hash positionally identical key columns, so they differ only in the descriptors
// and staging that resolve them: the local stage decodes each key's FOR-bitpacked dictionary code
// from the mapping tile and gathers the StringView word behind it, while the global stage reads the
// local stage's already-materialized keys directly at the row.
dbcompiler::NvrtcSource make_hasher_source(std::vector<ColumnDescriptor> descriptors,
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

// Compares the two string group keys for equality. Only the probing (lhs) side has the staged tile
// in scope; the rhs is a representative row addressed globally, so it never reads from shared.
dbcompiler::NvrtcSource make_comparator_source(std::vector<ColumnDescriptor> descriptors,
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

// l_quantity (col 2) is dictionary-encoded, so its staged FOR-bitpacked code selects the value from
// the dictionary in global memory; l_extendedprice / l_discount / l_tax (cols 3-5) are
// FOR-bitpacked and decoded straight out of the aggregate tile.
dbcompiler::NvrtcSource make_local_update_source()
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

dbcompiler::NvrtcSource make_global_update_source()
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

// Extract runs after the staged tile is gone, so the two dictionary keys are resolved from global
// memory: the FOR-bitpacked code at the group's representative row selects the StringView word.
dbcompiler::NvrtcSource make_local_extract_source()
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, lineitem_descriptors())
    .set_output_columns(partial_descriptors())
    .add_preamble(agg_state_decl)
    .bind("returnflag", 0)
    .bind("linestatus", 1);
  return builder
    .set_body(std::format(
      R"(  {0} = returnflag;
  {1} = linestatus;

  auto const* aggregate = static_cast<AggState const*>(state);
  {2} = aggregate->sum_qty;
  {3} = aggregate->sum_base_price;
  {4} = aggregate->sum_disc_price;
  {5} = aggregate->sum_charge;
  {6} = aggregate->sum_discount;
  {7} = aggregate->count_order;)",
      builder.output_expression(0),
      builder.output_expression(1),
      builder.output_expression(2),
      builder.output_expression(3),
      builder.output_expression(4),
      builder.output_expression(5),
      builder.output_expression(6),
      builder.output_expression(7)))
    .render("aggregate_extract.cu");
}

// The final extract reads no input column: it re-emits the group's identity from the chunk and row
// index, which the sort resolves afterwards.
dbcompiler::NvrtcSource make_global_extract_source()
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, partial_descriptors())
    .set_output_columns(final_descriptors())
    .add_preamble(agg_state_decl);
  return builder
    .set_body(std::format(
      R"(  {0} =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  {1} =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);

  auto const* aggregate = static_cast<AggState const*>(state);
  long long const count_order = aggregate->count_order;
  {2} = aggregate->sum_qty;
  {3} = aggregate->sum_base_price;
  {4} = aggregate->sum_disc_price;
  {5} = aggregate->sum_charge;
  {6} = aggregate->sum_qty / count_order;
  {7} = aggregate->sum_base_price / count_order;
  {8} = aggregate->sum_discount / count_order;
  {9} = count_order;)",
      builder.output_expression(0),
      builder.output_expression(1),
      builder.output_expression(2),
      builder.output_expression(3),
      builder.output_expression(4),
      builder.output_expression(5),
      builder.output_expression(6),
      builder.output_expression(7),
      builder.output_expression(8),
      builder.output_expression(9)))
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

  using dbcompiler::for_bitpack_spec;
  using dbcompiler::queries::ColumnEncoding;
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
    {ColumnEncoding{.has_pos_list = true, .pos_list_spec = for_bitpack_spec()},
     ColumnEncoding{.has_pos_list = true, .pos_list_spec = for_bitpack_spec()},
     ColumnEncoding{.has_pos_list = true, .pos_list_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()}},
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
    make_hasher_source(lineitem_descriptors(), mapping_preload_columns),
    make_comparator_source(lineitem_descriptors(), mapping_preload_columns),
    dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
    make_local_update_source(),
    make_local_extract_source(),
    make_filter_source(),
    /*use_preagg=*/true,
    /*use_dict_preagg=*/true);
  dbcompiler::GlobalGroupbyCodeContainer global_code(
    make_hasher_source(partial_descriptors(), /*preload_columns=*/{}),
    make_comparator_source(partial_descriptors(), /*preload_columns=*/{}),
    dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
    make_global_update_source(),
    make_global_extract_source());
  dbcompiler::compile_in_parallel({&local_code, &global_code});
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
                                                   mapping_preload_columns,
                                                   aggregate_preload_columns);
    dbcompiler::GlobalGroupbyOperator global_groupby(
      &global_code, sizeof(int64_t) * 6, {0u, 1u}, key_column_types, final_agg_column_types);
    dbcompiler::Operator* pipeline_ops[] = {
      &scan, &preload_keys_and_quantity_dictionary, &local_groupby, &global_groupby};
    dbcompiler::execute_single_thread(pipeline_ops, stream, mr);

    dbcompiler::ResultEmitter emit_groupby(&global_groupby, dbcompiler::ResultEmission::transfer);
    // ORDER BY l_returnflag, l_linestatus.
    dbcompiler::PrecompiledGlobalSortOperator global_sort({{.column_idx = 0}, {.column_idx = 1}});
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
