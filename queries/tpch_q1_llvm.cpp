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

Sibling of tpch_q1.cpp. That file hard-codes the groupby NVRTC fragments; this file builds Q1 as an
Expression / AggregationNode AST, lowers it to libNVVM bitcode via
emit_local_groupby / emit_global_groupby, and feeds the bitcode + reported metadata
into the Local/Global groupby operators. The scan, pipeline, sort, and result write-out stay
identical so the two binaries are diff-comparable on the same input.
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/types.hpp>

#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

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

constexpr dbcompiler::SizeType chunk_size = 200'000'000;

// Projected lineitem columns:
//   col 0: l_returnflag     (STRING)
//   col 1: l_linestatus     (STRING)
//   col 2: l_quantity       (DECIMAL64 scale 2, stored as int64)
//   col 3: l_extendedprice  (DECIMAL64 scale 2, stored as int64)
//   col 4: l_discount       (DECIMAL64 scale 2, stored as int64)
//   col 5: l_tax            (DECIMAL64 scale 2, stored as int64)
//   col 6: l_shipdate       (DATE,             stored as int32 days-since-epoch)

// Filter: l_shipdate <= date '1998-12-01' - interval '90' day = 1998-09-02 (10471 days since
// epoch).
std::shared_ptr<dbcompiler::Expression const> build_q1_predicate()
{
  using namespace dbcompiler;
  auto shipdate = std::make_shared<ColumnRefExpression>(6u, DataType{DataType::DATE});
  auto cutoff   = std::make_shared<LiteralExpression>(LiteralExpression::date(10471));
  return std::make_shared<BinaryExpression>(BinaryOperator::LESS_EQUAL, shipdate, cutoff);
}

// Grouping keys: l_returnflag (col 0), l_linestatus (col 1), both STRING.
std::vector<std::shared_ptr<dbcompiler::Expression const>> build_q1_keys()
{
  using namespace dbcompiler;
  return {std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING}),
          std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING})};
}

// The eight aggregates, in output-column order. Decimal scales: quantity / extendedprice / discount
// / tax are DECIMAL64(2); disc_price = extendedprice * (1 - discount) is scale 4; charge =
// disc_price * (1 + tax) is scale 6, divided by 1.00 (DECIMAL64 scale 2) to truncate back to scale
// 4 -- matching the reference output. SUM(quantity) and AVG(quantity) share a partial, as do
// extendedprice's; all AVGs and COUNT(*) share the row count.
std::vector<dbcompiler::AggregationNode::Aggregate> build_q1_aggregates()
{
  using namespace dbcompiler;
  auto const decimal2 = DataType{DataType::DECIMAL64, /*scale=*/2};
  auto const column   = [&](SizeType idx) {
    return std::make_shared<ColumnRefExpression>(idx, decimal2);
  };
  auto const one = [&] {
    return std::make_shared<LiteralExpression>(LiteralExpression::decimal64(100, 2));
  };  // 1.00

  auto quantity = column(2);
  auto extprice = column(3);
  auto discount = column(4);
  auto tax      = column(5);

  // disc_price = l_extendedprice * (1 - l_discount)  -> scale 4
  auto one_minus_discount =
    std::make_shared<BinaryExpression>(BinaryOperator::SUB, one(), discount);
  auto disc_price =
    std::make_shared<BinaryExpression>(BinaryOperator::MUL, extprice, one_minus_discount);
  // charge = disc_price * (1 + l_tax) / 1.00  -> scale 6, then /scale2 = scale 4 (truncating)
  auto one_plus_tax = std::make_shared<BinaryExpression>(BinaryOperator::ADD, one(), tax);
  auto charge_raw =
    std::make_shared<BinaryExpression>(BinaryOperator::MUL, disc_price, one_plus_tax);
  auto charge = std::make_shared<BinaryExpression>(BinaryOperator::DIV, charge_raw, one());

  using Fn = dbcompiler::AggregationNode::AggregateFunction;
  return {{quantity, Fn::SUM},    // sum_qty
          {extprice, Fn::SUM},    // sum_base_price
          {disc_price, Fn::SUM},  // sum_disc_price
          {charge, Fn::SUM},      // sum_charge
          {quantity, Fn::AVG},    // avg_qty
          {extprice, Fn::AVG},    // avg_price
          {discount, Fn::AVG},    // avg_disc
          {nullptr, Fn::COUNT}};  // count_order
}

std::vector<dbcompiler::ColumnDescriptor> make_plain_descriptors(
  std::vector<dbcompiler::DataType> const& column_types)
{
  std::vector<dbcompiler::ColumnDescriptor> descriptors;
  descriptors.reserve(column_types.size());
  for (dbcompiler::DataType const column_type : column_types) {
    descriptors.push_back(dbcompiler::ColumnDescriptor{.type = column_type});
  }
  return descriptors;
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
    {ColumnEncoding{},
     ColumnEncoding{},
     ColumnEncoding{},
     ColumnEncoding{},
     ColumnEncoding{},
     ColumnEncoding{},
     ColumnEncoding{}},
    /*soft_row_limit=*/chunk_size,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  // Build the Q1 plan and lower it to libNVVM bitcode. The emitter reports the aggregate state
  // size, key mapping/types, and aggregate output column types, so this file no longer mirrors the
  // partial/final schema by hand. The predicate is fused into the local groupby. The TableScanNode
  // input documents the scanned columns at the plan level; this binary still configures the
  // TableScanOperator manually below (the plan driver in runtime/driver.hpp is what resolves and
  // validates scan nodes).
  auto const input =
    std::make_shared<dbcompiler::TableScanNode>("lineitem",
                                                std::vector<std::string>{"l_returnflag",
                                                                         "l_linestatus",
                                                                         "l_quantity",
                                                                         "l_extendedprice",
                                                                         "l_discount",
                                                                         "l_tax",
                                                                         "l_shipdate"});
  auto const predicate  = build_q1_predicate();
  auto const keys       = build_q1_keys();
  auto const aggregates = build_q1_aggregates();
  dbcompiler::AggregationNode agg_node{
    input, predicate, aggregates, keys, dbcompiler::AggregationNode::Tuning{}};

  // The projected lineitem schema listed above. Slot assignment follows from it -- the two STRING
  // columns each own a varlen slot -- so it must match the table the operators are handed.
  std::vector<dbcompiler::DataType> const lineitem_types{
    dbcompiler::DataType{dbcompiler::DataType::STRING},
    dbcompiler::DataType{dbcompiler::DataType::STRING},
    dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2},
    dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2},
    dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2},
    dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2},
    dbcompiler::DataType{dbcompiler::DataType::DATE}};

  dbcompiler::initialize_jit_compiler();
  auto const jit_start = std::chrono::steady_clock::now();
  std::vector<dbcompiler::ColumnDescriptor> const lineitem_columns =
    make_plain_descriptors(lineitem_types);
  auto local_bitcode = dbcompiler::emit_local_groupby(agg_node.predicate(),
                                                      agg_node.key_expressions(),
                                                      agg_node.aggregates(),
                                                      lineitem_columns,
                                                      {},
                                                      {});
  // The global phase reads the local output: the key columns followed by the partials, with the
  // keys addressing their positions in that table rather than their original lineitem columns.
  dbcompiler::LocalOutputInterface const local_output = dbcompiler::describe_local_output(
    local_bitcode.key_column_types, local_bitcode.partial_column_types);
  auto global_bitcode =
    dbcompiler::emit_global_groupby(local_output.keys,
                                    agg_node.aggregates(),
                                    local_output.columns,
                                    {},
                                    dbcompiler::GlobalGroupbyInputMode::merge_partials);

  dbcompiler::LocalGroupbyCodeContainer local_code{std::move(local_bitcode.hasher_source),
                                                   std::move(local_bitcode.comparator_source),
                                                   std::move(local_bitcode.init_source),
                                                   std::move(local_bitcode.update_source),
                                                   std::move(local_bitcode.extract_source),
                                                   std::move(local_bitcode.filter_source),
                                                   /*use_preagg=*/true};
  dbcompiler::GlobalGroupbyCodeContainer global_code{std::move(global_bitcode.hasher_source),
                                                     std::move(global_bitcode.comparator_source),
                                                     std::move(global_bitcode.init_source),
                                                     std::move(global_bitcode.update_source),
                                                     std::move(global_bitcode.extract_source)};
  dbcompiler::compile_in_parallel({&local_code, &global_code});
  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms =
    dbcompiler::queries::time_runs(/*num_runs=*/5, /*query_id=*/"TPC-H Q1 LLVM", [&] {
      dbcompiler::TableScanOperator scan(
        &catalog, "lineitem", {0u, 1u, 2u, 3u, 4u, 5u, 6u}, chunk_size);
      dbcompiler::LocalGroupbyOperator local_groupby(&local_code,
                                                     local_bitcode.state_size,
                                                     local_bitcode.key_input_column_indices,
                                                     local_bitcode.key_column_types,
                                                     local_bitcode.partial_column_types);
      dbcompiler::GlobalGroupbyOperator global_groupby(&global_code,
                                                       global_bitcode.state_size,
                                                       global_bitcode.key_input_column_indices,
                                                       global_bitcode.key_column_types,
                                                       global_bitcode.final_column_types);
      dbcompiler::Operator* pipeline_ops[] = {&scan, &local_groupby, &global_groupby};
      dbcompiler::execute_single_thread(pipeline_ops, stream, mr);
      result = global_groupby.release_result();
      stream.synchronize();
    });

  auto cudf_result = dbcompiler::to_cudf(std::move(result), stream, mr);
  auto sorted_result =
    cudf::sort(cudf_result->view(),
               std::vector<cudf::order>(cudf_result->num_columns(), cudf::order::ASCENDING),
               std::vector<cudf::null_order>(cudf_result->num_columns(), cudf::null_order::AFTER),
               stream,
               mr);

  dbcompiler::queries::write_cudf_table_to_parquet(std::move(sorted_result),
                                                   "tpch_q1_llvm.parquet",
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
                                                   stream);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
