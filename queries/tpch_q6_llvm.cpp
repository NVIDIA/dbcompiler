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
-- TPC-H Query 6 (LLVM codegen path)
select
        sum(l_extendedprice * l_discount) as revenue
from
        lineitem
where
        l_shipdate >= date '1994-01-01'
        and l_shipdate < date '1994-01-01' + interval '1' year
        and l_discount between 0.06 - 0.01 and 0.06 + 0.01
        and l_quantity < 24

Sibling of tpch_q6.cpp. That file hard-codes the 5 NVRTC fragments (init/update/merge/
extract/filter); this file builds the same predicate and aggregate as an Expression /
AggregationNode AST, lowers them to bitcode via `emit_reduce`, and feeds the bitcode into
ReduceCodeContainer's NVVM ctor. The scan, pipeline driver,
and result write-out stay identical so the two binaries are byte-comparable on the same
input.
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/reduce.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

namespace {

double to_ms(std::chrono::steady_clock::duration duration)
{ return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3; }

// Q6 projection: l_quantity, l_extendedprice, l_discount, l_shipdate. The scan emits
// chunks with column positions matching this order, so AST ColumnRefExpression indices are:
constexpr dbcompiler::SizeType col_quantity = 0;
constexpr dbcompiler::SizeType col_extprice = 1;
constexpr dbcompiler::SizeType col_discount = 2;
constexpr dbcompiler::SizeType col_shipdate = 3;
constexpr int32_t scale_decimal2            = 2;

/// Builds the Q6 filter predicate AST: the four BETWEEN / range / threshold conditions
/// chained left-deep with LOGICAL_AND. The order matches the SQL textual order rather
/// than selectivity; reordering for selectivity is a future planner decision.
std::shared_ptr<dbcompiler::Expression const> build_q6_predicate()
{
  using namespace dbcompiler;

  auto const date_type    = DataType{DataType::DATE};
  auto const decimal_type = DataType{DataType::DECIMAL64, scale_decimal2};

  // l_shipdate >= date '1994-01-01' (8766 days since epoch).
  auto shipdate_ref_lo = std::make_shared<ColumnRefExpression>(col_shipdate, date_type);
  auto shipdate_lo     = std::make_shared<LiteralExpression>(LiteralExpression::date(8766));
  auto shipdate_gte =
    std::make_shared<BinaryExpression>(BinaryOperator::GREATER_EQUAL, shipdate_ref_lo, shipdate_lo);

  // l_shipdate < date '1995-01-01' (9131 days since epoch).
  auto shipdate_ref_hi = std::make_shared<ColumnRefExpression>(col_shipdate, date_type);
  auto shipdate_hi     = std::make_shared<LiteralExpression>(LiteralExpression::date(9131));
  auto shipdate_lt =
    std::make_shared<BinaryExpression>(BinaryOperator::LESS, shipdate_ref_hi, shipdate_hi);

  // l_discount >= 0.05 -- DECIMAL64(scale=2) raw = 5.
  auto discount_ref_lo = std::make_shared<ColumnRefExpression>(col_discount, decimal_type);
  auto discount_lo =
    std::make_shared<LiteralExpression>(LiteralExpression::decimal64(5, scale_decimal2));
  auto discount_gte =
    std::make_shared<BinaryExpression>(BinaryOperator::GREATER_EQUAL, discount_ref_lo, discount_lo);

  // l_discount <= 0.07 -- DECIMAL64(scale=2) raw = 7.
  auto discount_ref_hi = std::make_shared<ColumnRefExpression>(col_discount, decimal_type);
  auto discount_hi =
    std::make_shared<LiteralExpression>(LiteralExpression::decimal64(7, scale_decimal2));
  auto discount_lte =
    std::make_shared<BinaryExpression>(BinaryOperator::LESS_EQUAL, discount_ref_hi, discount_hi);

  // l_quantity < 24.00 -- DECIMAL64(scale=2) raw = 2400. Strict-scale rules require the
  // literal to be encoded as DECIMAL64(2) rather than the SQL integer 24.
  auto quantity_ref = std::make_shared<ColumnRefExpression>(col_quantity, decimal_type);
  auto quantity_hi =
    std::make_shared<LiteralExpression>(LiteralExpression::decimal64(2400, scale_decimal2));
  auto quantity_lt =
    std::make_shared<BinaryExpression>(BinaryOperator::LESS, quantity_ref, quantity_hi);

  // Left-deep AND chain: (((shipdate_gte AND shipdate_lt) AND discount_gte) AND discount_lte)
  //                     AND quantity_lt
  auto and1 =
    std::make_shared<BinaryExpression>(BinaryOperator::LOGICAL_AND, shipdate_gte, shipdate_lt);
  auto and2 = std::make_shared<BinaryExpression>(BinaryOperator::LOGICAL_AND, and1, discount_gte);
  auto and3 = std::make_shared<BinaryExpression>(BinaryOperator::LOGICAL_AND, and2, discount_lte);
  return std::make_shared<BinaryExpression>(BinaryOperator::LOGICAL_AND, and3, quantity_lt);
}

/// Builds the Q6 revenue expression: `l_extendedprice * l_discount`. Both inputs are
/// DECIMAL64(scale=2); the MUL result is DECIMAL64(scale=4) by the strict-scale rules.
std::shared_ptr<dbcompiler::Expression const> build_q6_revenue_expression()
{
  using namespace dbcompiler;
  auto const decimal_type = DataType{DataType::DECIMAL64, scale_decimal2};
  auto extprice           = std::make_shared<ColumnRefExpression>(col_extprice, decimal_type);
  auto discount           = std::make_shared<ColumnRefExpression>(col_discount, decimal_type);
  return std::make_shared<BinaryExpression>(BinaryOperator::MUL, extprice, discount);
}

}  // namespace

int main(int argc, char** argv)
{
  auto const cmd_arguments = dbcompiler::queries::parse_cmd_arguments(argc, argv);
  if (!cmd_arguments) { return 1; }

  // Force the primary CUDA context to initialize before any driver-API calls for LTOIRModule.
  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  dbcompiler::queries::MemoryResources memory_resources =
    dbcompiler::queries::make_query_mr(cmd_arguments->input_location);
  rmm::device_async_resource_ref mr         = memory_resources.scratch;
  rmm::device_async_resource_ref storage_mr = memory_resources.storage;

  using dbcompiler::DataType;

  // 1. Register the projected lineitem schema and load the parquet partition (shared with
  // the hand-coded NVRTC path).
  using dbcompiler::queries::ColumnEncoding;
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_quantity", "l_extendedprice", "l_discount", "l_shipdate"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "lineitem.parquet")},
    {ColumnEncoding{}, ColumnEncoding{}, ColumnEncoding{}, ColumnEncoding{}},
    /*soft_row_limit=*/100'000'000,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  // 2. Build the Q6 plan: predicate AST + SUM(extprice * discount) wrapped in an
  // AggregationNode. The node is the plan-level data carrier; codegen happens by handing
  // its accessors to the emitter so aggregate.hpp doesn't have to depend on LLVM.
  auto const input  = std::make_shared<dbcompiler::PlanNode>();
  auto predicate    = build_q6_predicate();
  auto revenue_expr = build_q6_revenue_expression();
  std::vector<dbcompiler::AggregationNode::Aggregate> aggregates{
    {revenue_expr, dbcompiler::AggregationNode::AggregateFunction::SUM}};
  dbcompiler::AggregationNode agg_node{input, predicate, aggregates};

  // 3. Lower the node to libNVVM bitcode (aggregate + filter) via the LLVM emitter.
  // state_size and output_column_types come back from the emitter so the host does not
  // have to mirror the SUM-output rule (DECIMAL64(2) * DECIMAL64(2) -> DECIMAL64(4)).
  dbcompiler::initialize_jit_compiler();
  auto const jit_start = std::chrono::steady_clock::now();
  // Stage only l_shipdate (col 3) -- the narrowest, most selective predicate column -- to mirror
  // the hand-coded NVRTC path (tpch_q6.cpp). The same set must feed emit_reduce and ReduceOperator
  // so the baked per-column routing agrees.
  std::vector<dbcompiler::SizeType> const preload_columns{col_shipdate};
  // The projected lineitem schema, in column order; slot assignment follows from it.
  std::vector<dbcompiler::DataType> const lineitem_types{
    dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2},  // l_quantity
    dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2},  // l_extendedprice
    dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, /*scale=*/2},  // l_discount
    dbcompiler::DataType{dbcompiler::DataType::DATE}};                   // l_shipdate
  auto bitcode = dbcompiler::emit_reduce(
    agg_node.predicate(), agg_node.aggregates(), lineitem_types, preload_columns);
  dbcompiler::ReduceCodeContainer code{std::move(bitcode.aggregate_source),
                                       std::move(bitcode.filter_source)};
  dbcompiler::compile_in_parallel({&code});
  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms =
    dbcompiler::queries::time_runs(/*num_runs=*/5, /*query_id=*/"TPC-H Q6 LLVM", [&] {
      // 4. Build the scan / reduce pipeline. ReduceOperator consumes the state size and
      // output column types reported by the emitter.
      dbcompiler::TableScanOperator scan(&catalog, "lineitem", {0u, 1u, 2u, 3u});
      dbcompiler::ReduceOperator reduce(&code,
                                        bitcode.state_size,
                                        bitcode.output_column_types,
                                        stream,
                                        mr,
                                        preload_columns,
                                        dbcompiler::reduce_default_tile_rows,
                                        /*block_size=*/128);
      dbcompiler::Operator* pipeline_ops[] = {&scan, &reduce};
      dbcompiler::execute_single_thread(pipeline_ops, stream, mr);
      result = reduce.release_result();
      stream.synchronize();
    });

  dbcompiler::queries::write_table_to_parquet(
    std::move(result), "tpch_q6_llvm.parquet", {"revenue"}, stream, mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
