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
-- TPC-H Query 6
select
        sum(l_extendedprice * l_discount) as revenue
from
        lineitem
where
        l_shipdate >= date '1994-01-01'
        and l_shipdate < date '1994-01-01' + interval '1' year
        and l_discount between 0.06 - 0.01 and 0.06 + 0.01
        and l_quantity < 24
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/parquet_scan.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <format>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

// Projected lineitem columns are positionally aligned with this ordering:
//   col 0: l_quantity       (DECIMAL64 scale 2, stored as int64)
//   col 1: l_extendedprice  (DECIMAL64 scale 2, stored as int64)
//   col 2: l_discount       (DECIMAL64 scale 2, stored as int64)
//   col 3: l_shipdate       (DATE,             stored as int32 days-since-epoch)
//
// Filter literals:
//   l_shipdate >= 1994-01-01 -> days >= 8766
//   l_shipdate <  1995-01-01 -> days <  9131
//   l_discount in [0.05, 0.07] -> raw in [5, 7]
//   l_quantity <  24           -> raw <  2400
//
// SUM(l_extendedprice * l_discount) is a DECIMAL64 with scale 4, so the aggregate state
// is a single int64 storing the raw scale-4 sum.
using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;

/// The projected lineitem columns, all dense and uncompressed.
std::vector<ColumnDescriptor> lineitem_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/2}},
          ColumnDescriptor{.type = DataType{DataType::DATE}}};
}

/// Only `l_shipdate` (col 3) is staged into the shared tile.
std::vector<dbcompiler::SizeType> const preload_columns = {3u};

dbcompiler::NvrtcSource make_filter_source()
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, lineitem_descriptors(), preload_columns)
    .bind("shipdate", 3);
  // The conjuncts short-circuit most-selective first (shipdate ~14% -> discount ~27% -> quantity
  // ~46%), so discount and quantity are declared inside the predicate rather than bound: they load
  // only for the rows shipdate kept.
  return builder
    .set_body(std::format("  if (!(shipdate >= 8766 && shipdate < 9131)) {{ return false; }}\n"
                          "{}"
                          "  if (!(discount >= 5 && discount <= 7)) {{ return false; }}\n"
                          "{}"
                          "  return quantity < 2400;",
                          builder.declare("discount", 2),
                          builder.declare("quantity", 0)))
    .render("filter_predicate.cu");
}

std::string const init_src = R"(
extern "C" __device__ void aggregate_init(void* aggregate) {
  *static_cast<long long*>(aggregate) = 0;
}
)";

// Aggregate columns are not preloaded, so `l_extendedprice` and `l_discount` are both read from
// global at `global_idx` (only for the ~2% of rows that pass).
dbcompiler::NvrtcSource make_update_source()
{
  return FragmentBuilder{FragmentKind::reduce_aggregate_update}
    .set_columns(FragmentSide::primary, lineitem_descriptors(), preload_columns)
    .bind("extendedprice", 1)
    .bind("discount", 2)
    // The preload kernel hands each thread its own (uncontended) accumulator slot, so the per-row
    // update is a plain add; cross-thread/-block combination happens in aggregate_merge.
    .set_body("  *static_cast<long long*>(aggregate) += extendedprice * discount;")
    .render("aggregate_update.cu");
}

std::string const merge_src = R"(
extern "C" __device__ void aggregate_merge(void* dst, void const* src) {
  atomicAdd(static_cast<unsigned long long*>(dst),
            *static_cast<unsigned long long const*>(src));
}
)";

std::string const extract_src = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(void const* state,
                                             void* const* output_cols) {
  static_cast<long long*>(output_cols[0u])[0] =
      *static_cast<long long const*>(state);
}
)";

double to_ms(std::chrono::steady_clock::duration duration)
{ return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3; }

// Shared-memory sub-tile size for the preload path, tuned for this (uncompressed) query. Must be a
// positive multiple of 128; tune independently from the compressed q6 variant.
constexpr dbcompiler::SizeType tile_rows = 1024;

// Thread-block size for the preload kernel. The dense path reads most columns straight from global
// memory and is fastest with the narrower 128-thread block the pre-compression kernel used; the
// compressed q6 variant keeps the wider default (256). Per-query, so it does not affect that path.
constexpr dbcompiler::SizeType block_size = 128;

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

  // 1. Register the projected lineitem schema via the shared TPC-H helper, which owns the
  // canonical column-name -> DataType mapping. With `--input-location file` the table stays on
  // disk and is streamed by ParquetScanOperator during every run; otherwise it is loaded into
  // catalog partitions up front.
  std::vector<std::string> const lineitem_columns = {
    "l_quantity", "l_extendedprice", "l_discount", "l_shipdate"};
  std::string const lineitem_path =
    dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "lineitem.parquet");
  constexpr std::size_t soft_row_limit = 100'000'000;

  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_tpch_table(&catalog,
                                           "lineitem",
                                           lineitem_columns,
                                           {lineitem_path},
                                           cmd_arguments->input_location,
                                           soft_row_limit,
                                           /*identifier_type=*/DataType::INT64,
                                           stream,
                                           mr,
                                           storage_mr);
  stream.synchronize();

  // In-memory scan chunk size: the query default, or the --scan-chunk-rows override.
  dbcompiler::SizeType const scan_rows = cmd_arguments->scan_chunk_rows > 0
                                           ? cmd_arguments->scan_chunk_rows
                                           : static_cast<dbcompiler::SizeType>(soft_row_limit);

  // 2. JIT compile the four aggregate fragments and the filter predicate.
  dbcompiler::initialize_jit_compiler();
  auto const jit_start = std::chrono::steady_clock::now();
  dbcompiler::ReduceCodeContainer code(dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
                                       make_update_source(),
                                       dbcompiler::NvrtcSource{merge_src, "aggregate_merge.cu"},
                                       dbcompiler::NvrtcSource{extract_src, "aggregate_extract.cu"},
                                       make_filter_source());
  dbcompiler::compile_in_parallel({&code});
  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms = dbcompiler::queries::time_runs(/*num_runs=*/5, /*query_id=*/"TPC-H Q6", [&] {
    // 3. Build the scan / reduce pipeline. Preload only l_shipdate (col 3) via TMA -- the narrowest
    // (4 B) and most selective predicate column -- to keep the shared tile small; all other columns
    // stay in global memory. The scan source is either the in-memory view dispenser or the
    // streaming NVCOMP-parquet reader, depending on --input-location.
    std::unique_ptr<dbcompiler::Operator> scan = dbcompiler::queries::make_tpch_scan(
      &catalog, "lineitem", {0u, 1u, 2u, 3u}, memory_resources.staging, scan_rows);
    dbcompiler::ReduceOperator reduce(&code,
                                      sizeof(int64_t),
                                      {DataType{DataType::DECIMAL64, /*scale=*/4}},
                                      stream,
                                      mr,
                                      /*preload_columns=*/{3u},
                                      tile_rows,
                                      block_size);
    dbcompiler::Operator* pipeline_ops[] = {scan.get(), &reduce};
    dbcompiler::queries::execute_pipeline(pipeline_ops, cmd_arguments->num_threads, stream, mr);
    result = reduce.release_result();
    stream.synchronize();
  });

  dbcompiler::queries::write_table_to_parquet(
    std::move(result), "tpch_q6.parquet", {"revenue"}, stream, mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
