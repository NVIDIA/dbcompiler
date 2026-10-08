/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 */

/*
-- TPC-H Query 18
select c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
from customer, orders, lineitem
where o_orderkey in (
  select l_orderkey from lineitem group by l_orderkey having sum(l_quantity) > 300
)
and c_custkey = o_custkey and o_orderkey = l_orderkey
group by c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
order by o_totalprice desc, o_orderdate
limit 100;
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
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/project.hpp>
#include <dbcompiler/operator/result_emitter.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;

constexpr dbcompiler::SizeType chunk_size = 200'000'000;
constexpr int64_t quantity_threshold      = 30'000;  // 300.00 at DECIMAL64 scale 2.
constexpr bool kv_together                = true;
constexpr bool use_identity_hash          = true;

std::vector<ColumnDescriptor> lineitem_descriptors()
{
  return {ColumnDescriptor{.type       = DataType{DataType::INT64},
                           .value_spec = dbcompiler::for_bitpack_spec()},
          ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = dbcompiler::for_bitpack_spec()}};
}

std::vector<ColumnDescriptor> order_total_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}}};
}

std::vector<ColumnDescriptor> orders_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DATE}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}}};
}

std::vector<ColumnDescriptor> customer_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::STRING}}};
}

// Rows after joining orders to the qualifying aggregate: o_orderkey, c_custkey, o_orderdate,
// o_totalprice, sum_l_quantity.
std::vector<ColumnDescriptor> qualified_orders_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = DataType{DataType::DATE}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}}};
}

using dbcompiler::queries::make_int64_join_hasher_src;

std::string const build_col0_hasher_src = make_int64_join_hasher_src(
  "row_hash_right", {ColumnDescriptor{.type = DataType{DataType::INT64}}}, 0u);
std::string const probe_col0_hasher_src = make_int64_join_hasher_src(
  "row_hash_left", {ColumnDescriptor{.type = DataType{DataType::INT64}}}, 0u);
std::string const probe_orders_customer_hasher_src =
  make_int64_join_hasher_src("row_hash_left", qualified_orders_descriptors(), 1u);

dbcompiler::NvrtcSource make_qualifying_filter_source()
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, order_total_descriptors())
    .bind("sum_quantity", 1)
    .set_body(std::format("  return sum_quantity > {};", quantity_threshold))
    .render("qualifying_orders_filter.cu");
}

dbcompiler::NvrtcSource make_order_qualified_predicate_source()
{
  return FragmentBuilder{FragmentKind::join_row_predicate}
    .set_columns(FragmentSide::primary, orders_descriptors())
    .set_columns(FragmentSide::secondary, order_total_descriptors())
    .bind("orderkey", 0, FragmentSide::primary)
    .bind("qualified_orderkey", 0, FragmentSide::secondary)
    .set_body("  return orderkey == qualified_orderkey;")
    .render("orders_qualified_predicate.cu");
}

dbcompiler::NvrtcSource make_orders_customer_predicate_source()
{
  return FragmentBuilder{FragmentKind::join_row_predicate}
    .set_columns(FragmentSide::primary, qualified_orders_descriptors())
    .set_columns(FragmentSide::secondary, customer_descriptors())
    .bind("custkey", 1, FragmentSide::primary)
    .bind("customer_key", 0, FragmentSide::secondary)
    .set_body("  return custkey == customer_key;")
    .render("orders_customer_predicate.cu");
}

dbcompiler::NvrtcSource make_orderkey_hasher(std::vector<ColumnDescriptor> descriptors)
{
  auto f = FragmentBuilder{FragmentKind::row_hash}
             .set_columns(FragmentSide::primary, std::move(descriptors))
             .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
             .bind("orderkey", 0);
  return (use_identity_hash
            ? f.set_body("   return static_cast<unsigned long long>(orderkey);")
            : f.set_body("  return xxhash32(static_cast<unsigned long long>(orderkey), 0u);"))
    .render("row_hash.cu");
}

dbcompiler::NvrtcSource make_orderkey_comparator(std::vector<ColumnDescriptor> descriptors)
{
  return FragmentBuilder{FragmentKind::row_equal}
    .set_columns(FragmentSide::primary, descriptors)
    .set_columns(FragmentSide::secondary, std::move(descriptors))
    .bind("lhs_orderkey", 0, FragmentSide::primary)
    .bind("rhs_orderkey", 0, FragmentSide::secondary)
    .set_body("  return lhs_orderkey == rhs_orderkey;")
    .render("row_equal.cu");
}

dbcompiler::NvrtcSource make_orderkey_pack(std::vector<ColumnDescriptor> descriptors)
{
  return FragmentBuilder{FragmentKind::row_pack}
    .set_columns(FragmentSide::primary, std::move(descriptors))
    .bind("orderkey", 0)
    .set_body("  return static_cast<unsigned long long>(orderkey);")
    .render("row_pack.cu");
}

dbcompiler::NvrtcSource make_orderkey_unpack()
{
  FragmentBuilder builder{FragmentKind::row_unpack};
  builder.set_output_columns(order_total_descriptors());
  return builder
    .set_body(
      std::format("  {} = static_cast<long long>(packed_key);", builder.output_expression(0)))
    .render("row_unpack.cu");
}

std::string const sum_init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)";

dbcompiler::NvrtcSource make_quantity_update(std::vector<ColumnDescriptor> descriptors,
                                             dbcompiler::SizeType quantity_column)
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, std::move(descriptors))
    .bind("quantity", quantity_column)
    .set_body(
      "  atomicAdd(reinterpret_cast<unsigned long long*>(state), "
      "static_cast<unsigned long long>(quantity));")
    .render("aggregate_update.cu");
}

dbcompiler::NvrtcSource make_qualifying_extract_source(bool use_kv_together)
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_output_columns(order_total_descriptors());
  if (!use_kv_together) {
    builder.set_columns(FragmentSide::primary, lineitem_descriptors()).bind("orderkey", 0);
  }
  std::string const key_extract =
    use_kv_together ? "" : std::format("  {} = orderkey;\n", builder.output_expression(0));
  return builder
    .set_body(std::format(
      "{}  {} = *static_cast<long long const*>(state);", key_extract, builder.output_expression(1)))
    .render("qualifying_aggregate_extract.cu");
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

  dbcompiler::Catalog catalog;
  auto const& dataset = cmd_arguments->dataset_path;
  for (auto const& table :
       {std::pair{"customer", std::vector<std::string>{"c_custkey", "c_name"}},
        std::pair{
          "orders",
          std::vector<std::string>{"o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"}}}) {
    dbcompiler::queries::register_tpch_table(
      &catalog,
      table.first,
      table.second,
      {dbcompiler::queries::tpch_table_path(dataset, std::string{table.first} + ".parquet")},
      cmd_arguments->input_location,
      chunk_size,
      DataType::INT64,
      stream,
      mr,
      storage_mr);
  }
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_orderkey", "l_quantity"},
    {dbcompiler::queries::tpch_table_path(dataset, "lineitem.parquet")},
    {dbcompiler::ColumnEncoding{.value_spec = dbcompiler::for_bitpack_spec()},
     dbcompiler::ColumnEncoding{.value_spec = dbcompiler::for_bitpack_spec()}},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  std::uint64_t const orders_row_count = catalog.num_rows("orders");
  DBCOMPILER_EXPECTS(orders_row_count <= std::numeric_limits<dbcompiler::SizeType>::max(),
                     "TPC-H Q18: orders row count exceeds SizeType");
  dbcompiler::SizeType const orders_cardinality_upper_bound =
    static_cast<dbcompiler::SizeType>(orders_row_count);

  std::vector<DataType> const quantity_agg = {DataType{DataType::DECIMAL64, /*scale=*/2}};

  dbcompiler::initialize_nvrtc_compiler();
  auto const jit_start = std::chrono::steady_clock::now();
  dbcompiler::FilterCodeContainer qualifying_filter_code(make_qualifying_filter_source());
  dbcompiler::JoinBuildCodeContainer build_col0_code(
    dbcompiler::NvrtcSource{build_col0_hasher_src, "row_hash_right.cu"},
    dbcompiler::JoinBuildSide::right);
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer orders_qualified_code(
    dbcompiler::NvrtcSource{probe_col0_hasher_src, "row_hash_left.cu"},
    make_order_qualified_predicate_source());
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer orders_customer_code(
    dbcompiler::NvrtcSource{probe_orders_customer_hasher_src, "row_hash_left.cu"},
    make_orders_customer_predicate_source());
  std::unique_ptr<dbcompiler::GlobalGroupbyCodeContainer> qualifying_groupby_code;
  if (kv_together) {
    qualifying_groupby_code = std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
      make_orderkey_hasher(lineitem_descriptors()),
      make_orderkey_comparator(lineitem_descriptors()),
      make_orderkey_pack(lineitem_descriptors()),
      make_orderkey_unpack(),
      dbcompiler::NvrtcSource{sum_init_src, "aggregate_init.cu"},
      make_quantity_update(lineitem_descriptors(), 1),
      make_qualifying_extract_source(/*use_kv_together=*/true));
  } else {
    qualifying_groupby_code = std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
      make_orderkey_hasher(lineitem_descriptors()),
      make_orderkey_comparator(lineitem_descriptors()),
      dbcompiler::NvrtcSource{sum_init_src, "aggregate_init.cu"},
      make_quantity_update(lineitem_descriptors(), 1),
      make_qualifying_extract_source(/*use_kv_together=*/false));
  }
  dbcompiler::queries::compile_in_parallel({&qualifying_filter_code,
                                            &build_col0_code,
                                            &orders_qualified_code,
                                            &orders_customer_code,
                                            qualifying_groupby_code.get()});
  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::JoinBuildConcatenateOperator> customer_holder;
  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms = dbcompiler::queries::time_runs(/*num_runs=*/1, "TPC-H Q18", [&] {
    using dbcompiler::DistinctKeyInnerJoinProbeOperator;
    using dbcompiler::FilterOperator;
    using dbcompiler::GlobalGroupbyResultOperator;
    using dbcompiler::JoinBuildConcatenateOperator;
    using dbcompiler::MaterializeOperator;
    using dbcompiler::Operator;
    using dbcompiler::ProjectOperator;

    // Each lineitem order key references one orders row, so this is an upper bound on the number
    // of groups for a valid TPC-H dataset.
    GlobalGroupbyResultOperator qualifying_groupby(qualifying_groupby_code.get(),
                                                   sizeof(int64_t),
                                                   {0u},
                                                   {DataType{DataType::INT64}},
                                                   quantity_agg,
                                                   false,
                                                   orders_cardinality_upper_bound);
    {
      nvtxRangePushA("GROUPBY");
      std::unique_ptr<Operator> scan = dbcompiler::queries::make_tpch_scan(
        &catalog, "lineitem", {0u, 1u}, memory_resources.staging, memory_resources.io_cache);
      Operator* pipeline[] = {scan.get(), &qualifying_groupby};
      dbcompiler::queries::execute_pipeline(
        pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
      nvtxRangePop();
    }

    auto customer_build = std::make_unique<JoinBuildConcatenateOperator>(
      &build_col0_code,
      std::vector<dbcompiler::SizeType>{1u},
      std::vector<DataType>{DataType{DataType::STRING}},
      /*bloom=*/true);
    {
      std::unique_ptr<Operator> scan = dbcompiler::queries::make_tpch_scan(
        &catalog, "customer", {0u, 1u}, memory_resources.staging, memory_resources.io_cache);
      Operator* pipeline[] = {scan.get(), customer_build.get()};
      dbcompiler::queries::execute_pipeline(
        pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
    }

    JoinBuildConcatenateOperator qualified_orders_build(
      &build_col0_code, {1u}, quantity_agg, /*bloom=*/true);
    {
      dbcompiler::ResultEmitter emit(&qualifying_groupby, dbcompiler::ResultEmission::transfer);
      FilterOperator filter(&qualifying_filter_code);
      MaterializeOperator materialize(
        /*relocation_requests=*/{},
        /*materialize_requests=*/dbcompiler::build_materialize_requests(
          {0u, 1u},
          dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                            dbcompiler::RowLayout::dense}));
      Operator* build_pipeline[] = {&emit, &filter, &materialize, &qualified_orders_build};
      dbcompiler::execute_single_thread(build_pipeline, stream, mr);
    }

    {
      std::unique_ptr<Operator> scan = dbcompiler::queries::make_tpch_scan(
        &catalog, "orders", {0u, 1u, 2u, 3u}, memory_resources.staging, memory_resources.io_cache);
      DistinctKeyInnerJoinProbeOperator qualified_join(&orders_qualified_code,
                                                       &qualified_orders_build);
      MaterializeOperator orders_materialize(
        /*relocation_requests=*/{},
        /*materialize_requests=*/dbcompiler::build_materialize_requests(
          {0u, 1u, 2u, 3u, 4u},
          dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                            dbcompiler::RowLayout::dense}));
      DistinctKeyInnerJoinProbeOperator customer_join(&orders_customer_code, customer_build.get());
      ProjectOperator reorder({5u, 1u, 0u, 2u, 3u, 4u});
      MaterializeOperator materialize_result(
        /*relocation_requests=*/{},
        /*materialize_requests=*/dbcompiler::build_materialize_requests(
          {0u, 1u, 2u, 3u, 4u, 5u},
          dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                            dbcompiler::RowLayout::dense}));
      dbcompiler::PrecompiledGlobalSortOperator sort(
        {{.column_idx = 4u, .ascending = false}, {.column_idx = 3u}});
      Operator* pipeline[] = {scan.get(),
                              &qualified_join,
                              &orders_materialize,
                              &customer_join,
                              &reorder,
                              &materialize_result,
                              &sort};
      dbcompiler::queries::execute_pipeline(
        pipeline, cmd_arguments->num_threads, stream, *memory_resources.runtime);
      result = sort.release_result();
    }
    customer_holder = std::move(customer_build);
    stream.synchronize();
  });

  dbcompiler::queries::write_table_to_parquet(
    std::move(result),
    "tpch_q18_compressed.parquet",
    {"c_name", "c_custkey", "o_orderkey", "o_orderdate", "o_totalprice", "sum_l_quantity"},
    stream,
    mr,
    /*limit=*/100);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);
  return 0;
}
