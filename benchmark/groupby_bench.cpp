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
Benchmarks GlobalGroupbyOperator on a synthetic single-pass groupby:
  SELECT key, SUM(value) FROM input GROUP BY key
where key is uint32 drawn uniformly from [0, bound) and value is uint32 in [1, 100].

Usage: groupby_bench <n_rows> <bound> [num_runs]
*/

#include "helper.hpp"

#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/random.h>
#include <thrust/tabulate.h>

#include <chrono>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;

constexpr bool kv_together = true;

std::vector<ColumnDescriptor> input_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT32}},
          ColumnDescriptor{.type = DataType{DataType::INT32}}};
}

std::vector<ColumnDescriptor> output_descriptors()
{
  return {ColumnDescriptor{.type = DataType{DataType::INT32}},
          ColumnDescriptor{.type = DataType{DataType::INT64}}};
}

dbcompiler::NvrtcSource make_hasher_source(bool use_kv_together)
{
  if (!use_kv_together) {
    return FragmentBuilder{FragmentKind::row_hash}
      .set_columns(FragmentSide::primary, input_descriptors())
      .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
      .bind("key", 0)
      .set_body("  return xxhash32(static_cast<unsigned int>(key), 0u);")
      .render("row_hash.cu");
  }
  return dbcompiler::NvrtcSource{R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned long long row_pack(ColumnLayout const* cols,
                                                    void const* shared_base,
                                                    unsigned int local_idx,
                                                    unsigned int global_idx);

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                              void const* shared_base,
                                              unsigned int local_idx,
                                              unsigned int global_idx) {
  return xxhash32(static_cast<unsigned int>(row_pack(cols, shared_base, local_idx, global_idx)),
                  0u);
}
)",
                                 "row_hash.cu"};
}

dbcompiler::NvrtcSource make_row_pack_source()
{
  return FragmentBuilder{FragmentKind::row_pack}
    .set_columns(FragmentSide::primary, input_descriptors())
    .bind("key", 0)
    .set_body("  return static_cast<unsigned long long>(key);")
    .render("row_pack.cu");
}

dbcompiler::NvrtcSource make_row_unpack_source()
{
  FragmentBuilder builder{FragmentKind::row_unpack};
  builder.set_output_columns(output_descriptors());
  return builder
    .set_body(
      std::format("  {} = static_cast<unsigned int>(packed_key);", builder.output_expression(0)))
    .render("row_unpack.cu");
}

dbcompiler::NvrtcSource make_comparator_source()
{
  return FragmentBuilder{FragmentKind::row_equal}
    .set_columns(FragmentSide::primary, input_descriptors())
    .set_columns(FragmentSide::secondary, input_descriptors())
    .bind("lhs_key", 0, FragmentSide::primary)
    .bind("rhs_key", 0, FragmentSide::secondary)
    .set_body("  return lhs_key == rhs_key;")
    .render("row_equal.cu");
}

// State: one uint64_t sum.
std::string const init_src = R"(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<unsigned long long*>(state) = 0ULL;
}
)";

dbcompiler::NvrtcSource make_update_source()
{
  return FragmentBuilder{FragmentKind::groupby_aggregate_update}
    .set_columns(FragmentSide::primary, input_descriptors())
    .bind("value", 1)
    .set_body(
      "  atomicAdd(static_cast<unsigned long long*>(state), "
      "static_cast<unsigned long long>(value));")
    .render("aggregate_update.cu");
}

dbcompiler::NvrtcSource make_extract_source(bool use_kv_together)
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_output_columns(output_descriptors());
  if (!use_kv_together) {
    builder.set_columns(FragmentSide::primary, input_descriptors()).bind("key", 0);
  }
  std::string const key_extract =
    use_kv_together ? "" : std::format("  {} = key;\n", builder.output_expression(0));
  return builder
    .set_body(std::format("{}  {} = *static_cast<unsigned long long const*>(state);",
                          key_extract,
                          builder.output_expression(1)))
    .render("aggregate_extract.cu");
}

double to_ms(std::chrono::steady_clock::duration duration)
{ return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3; }

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::cerr << "usage: " << (argc > 0 ? argv[0] : "groupby_bench")
              << " <n_rows> <bound> [num_runs]\n";
    return 1;
  }

  dbcompiler::SizeType const n_rows = static_cast<dbcompiler::SizeType>(std::stoull(argv[1]));
  DBCOMPILER_EXPECTS(n_rows > 0, "n_rows must be positive");

  uint32_t const bound = static_cast<uint32_t>(std::stoull(argv[2]));
  DBCOMPILER_EXPECTS(bound > 0, "bound must be positive");

  int const num_runs = argc > 3 ? static_cast<int>(std::stoull(argv[3])) : 5;

  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  dbcompiler::queries::MemoryResources memory_resources =
    dbcompiler::queries::make_query_mr(dbcompiler::queries::InputLocation::device);
  rmm::device_async_resource_ref mr = memory_resources.scratch;

  auto key_col =
    dbcompiler::Column::create_fixed_width_column(DataType{DataType::INT32}, n_rows, stream, mr);
  auto val_col =
    dbcompiler::Column::create_fixed_width_column(DataType{DataType::INT32}, n_rows, stream, mr);

  auto* keys_ptr = static_cast<uint32_t*>(key_col->mutable_data());
  auto* vals_ptr = static_cast<uint32_t*>(val_col->mutable_data());

  thrust::tabulate(
    thrust::cuda::par.on(stream.value()),
    thrust::device_ptr<uint32_t>(keys_ptr),
    thrust::device_ptr<uint32_t>(keys_ptr + n_rows),
    [bound] __device__(int row_idx) {
      thrust::default_random_engine rng(static_cast<uint32_t>(row_idx) * 2654435761u);
      return thrust::uniform_int_distribution<uint32_t>{0u, bound - 1u}(rng);
    });
  thrust::tabulate(
    thrust::cuda::par.on(stream.value()),
    thrust::device_ptr<uint32_t>(vals_ptr),
    thrust::device_ptr<uint32_t>(vals_ptr + n_rows),
    [] __device__(int row_idx) {
      thrust::default_random_engine rng(~static_cast<uint32_t>(row_idx) * 2654435761u);
      return thrust::uniform_int_distribution<uint32_t>{1u, 100u}(rng);
    });

  std::vector<std::unique_ptr<dbcompiler::Column>> columns;
  columns.push_back(std::move(key_col));
  columns.push_back(std::move(val_col));
  auto input_table = std::make_unique<dbcompiler::Table>(n_rows, std::move(columns));

  stream.synchronize();

  dbcompiler::initialize_nvrtc_compiler();
  auto const jit_start = std::chrono::steady_clock::now();
  std::unique_ptr<dbcompiler::GlobalGroupbyCodeContainer> global_code;
  if (kv_together) {
    global_code = std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
      make_hasher_source(/*use_kv_together=*/true),
      make_comparator_source(),
      make_row_pack_source(),
      make_row_unpack_source(),
      dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
      make_update_source(),
      make_extract_source(/*use_kv_together=*/true));
  } else {
    global_code = std::make_unique<dbcompiler::GlobalGroupbyCodeContainer>(
      make_hasher_source(/*use_kv_together=*/false),
      make_comparator_source(),
      dbcompiler::NvrtcSource{init_src, "aggregate_init.cu"},
      make_update_source(),
      make_extract_source(/*use_kv_together=*/false));
  }
  dbcompiler::JitCompileService compile_service;
  compile_service.submit({global_code.get()}).wait();
  auto const jit_end = std::chrono::steady_clock::now();

  std::unique_ptr<dbcompiler::Table> result;
  auto const exec_ms = dbcompiler::queries::time_runs(num_runs, "groupby_bench", [&] {
    dbcompiler::GlobalGroupbyResultOperator global_groupby(global_code.get(),
                                                           sizeof(uint64_t),
                                                           {0u},
                                                           {DataType{DataType::INT32}},
                                                           {DataType{DataType::INT64}},
                                                           false,
                                                           bound);

    std::unique_ptr<dbcompiler::Table> ignored;
    global_groupby.execute(input_table->view(), ignored, stream, mr);
    global_groupby.finalize(stream, mr);
    result = global_groupby.release_result();

    stream.synchronize();
  });

  dbcompiler::queries::write_table_to_parquet(
    std::move(result), "groupby_bench.parquet", {"key", "sum_value"}, stream, mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);
  return 0;
}
