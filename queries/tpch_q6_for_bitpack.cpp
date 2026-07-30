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
-- TPC-H Query 6, run directly on FOR + bit-packed columns.
select
        sum(l_extendedprice * l_discount) as revenue
from
        lineitem
where
        l_shipdate >= date '1994-01-01'
        and l_shipdate < date '1994-01-01' + interval '1' year
        and l_discount between 0.06 - 0.01 and 0.06 + 0.01
        and l_quantity < 24

This variant compresses all four projected columns with FOR + bit-packing and consumes them while
still packed: the filter fully decodes each value (min + delta) and compares in the value domain;
only the ~2% of rows that pass reconstruct l_extendedprice and re-read l_discount to accumulate
revenue.
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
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
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// Projected lineitem columns (all FOR-compressed):
//   col 0: l_quantity       (int64)  -- staged
//   col 1: l_extendedprice  (int64)  -- global, unpacked only on a filter hit
//   col 2: l_discount       (int64)  -- staged
//   col 3: l_shipdate       (int32)  -- staged
using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;

/// The projected lineitem columns, every one whole-column FOR-bitpacked.
std::vector<ColumnDescriptor> lineitem_descriptors()
{
  return {ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type       = DataType{DataType::DECIMAL64, /*scale=*/2},
                           .value_spec = for_bitpack_spec()},
          ColumnDescriptor{.type = DataType{DataType::DATE}, .value_spec = for_bitpack_spec()}};
}

/// The filter columns are staged; l_extendedprice (col 1) stays in global memory.
std::vector<dbcompiler::SizeType> const preload_columns = {0u, 2u, 3u};

dbcompiler::NvrtcSource make_filter_source()
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, lineitem_descriptors(), preload_columns)
    .bind("ship_date", 3);
  // Conjuncts run most-selective first (shipdate -> discount -> quantity), so discount and
  // quantity are declared inside the predicate rather than bound: they decode only for the rows
  // shipdate kept.
  return builder
    .set_body(std::format("  if (ship_date < 8766 || ship_date > 9130) {{ return false; }}\n"
                          "\n"
                          "{}"
                          "  if (discount < 5 || discount > 7) {{ return false; }}\n"
                          "\n"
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

// Runs only for rows that passed the filter. l_discount (col 2) is staged, so it is read at
// `local_idx`; l_extendedprice (col 1) stays in global memory and is reconstructed lazily here at
// `global_idx` (whole-column FOR).
dbcompiler::NvrtcSource make_update_source()
{
  return FragmentBuilder{FragmentKind::reduce_aggregate_update}
    .set_columns(FragmentSide::primary, lineitem_descriptors(), preload_columns)
    .bind("discount", 2)
    .bind("extendedprice", 1)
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

// Shared-memory tile size for the preload path. Must be a positive multiple of 128. With
// whole-column FOR and packed-byte-sized staging, a tile x preload-count sweep on SF100 found
// staging the three filter columns at tile_rows = 4096 fastest (~1.5 ms).
constexpr dbcompiler::SizeType tile_rows = 4096;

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
  using dbcompiler::for_bitpack_spec;
  using dbcompiler::queries::ColumnEncoding;

  // 1. Register lineitem with all four projected columns marked FOR_BITPACK, then load: the parquet
  // loader compresses each column on the device as it ingests, so the catalog holds packed blobs.
  // Each column is FOR-bitpacked whole-column (a single reference and bit width).
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_quantity", "l_extendedprice", "l_discount", "l_shipdate"},
    {dbcompiler::queries::tpch_table_path(cmd_arguments->dataset_path, "lineitem.parquet")},
    {ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()},
     ColumnEncoding{.value_spec = for_bitpack_spec()}},
    /*soft_row_limit=*/700'000'000,
    /*identifier_type=*/DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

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
  auto const exec_ms =
    dbcompiler::queries::time_runs(/*num_runs=*/5, /*query_id=*/"TPC-H Q6 FOR-bitpack", [&] {
      // 3. Scan / reduce pipeline. Stage the three filter columns (l_shipdate, l_discount,
      // l_quantity); l_extendedprice is read straight from its global packed blob only on a hit.
      dbcompiler::TableScanOperator scan(&catalog, "lineitem", {0u, 1u, 2u, 3u});
      dbcompiler::ReduceOperator reduce(&code,
                                        sizeof(int64_t),
                                        {DataType{DataType::DECIMAL64, /*scale=*/4}},
                                        stream,
                                        mr,
                                        /*preload_columns=*/{0u, 2u, 3u},
                                        tile_rows);
      dbcompiler::Operator* pipeline_ops[] = {&scan, &reduce};
      dbcompiler::execute_single_thread(pipeline_ops, stream, mr);
      result = reduce.release_result();
      stream.synchronize();
    });

  dbcompiler::queries::write_table_to_parquet(
    std::move(result), "tpch_q6_for_bitpack.parquet", {"revenue"}, stream, mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
