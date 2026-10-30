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

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/join.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using dbcompiler::Column;
using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::SizeType;
using dbcompiler::Table;
using Clock = std::chrono::steady_clock;

struct Config {
  SizeType build_rows;
  SizeType probe_rows;
  double matching_rate;
  unsigned int runs;
};

template <typename Value>
Value parse_number(std::string_view text)
{
  Value value{};
  auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  DBCOMPILER_EXPECTS(error == std::errc{} && end == text.data() + text.size(),
                     "Invalid numeric argument");
  return value;
}

Config parse_config(int argc, char** argv)
{
  DBCOMPILER_EXPECTS(argc == 5, "Expected: build_rows probe_rows matching_rate runs");
  Config config{.build_rows    = parse_number<SizeType>(argv[1]),
                .probe_rows    = parse_number<SizeType>(argv[2]),
                .matching_rate = parse_number<double>(argv[3]),
                .runs          = parse_number<unsigned int>(argv[4])};
  DBCOMPILER_EXPECTS(
    config.build_rows > 0 && config.build_rows <= (std::numeric_limits<SizeType>::max() - 1u) / 2u,
    "build_rows must fit the join hash table (2 * rows + 1)");
  DBCOMPILER_EXPECTS(
    config.probe_rows > 0 && config.probe_rows < std::numeric_limits<SizeType>::max(),
    "probe_rows must be positive and below the SizeType limit");
  DBCOMPILER_EXPECTS(config.matching_rate >= 0 && config.matching_rate <= 1,
                     "matching_rate must be in [0, 1]");
  DBCOMPILER_EXPECTS(config.runs > 0 && config.runs < std::numeric_limits<unsigned int>::max(),
                     "runs must be positive and below the unsigned int limit");
  return config;
}

// SplitMix64 with a fixed seed makes every repetition use the same input data.
__device__ uint64_t mix(uint64_t value)
{
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

__global__ void generate_keys(int64_t* keys, SizeType rows, Config config, bool is_build)
{
  for (uint64_t row_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row_idx < rows;
       row_idx += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
    if (is_build) {
      keys[row_idx] = static_cast<int64_t>(row_idx);
    } else {
      uint64_t const random_value = mix(row_idx + 42);
      double const probability    = static_cast<double>(random_value >> 11) * 0x1.0p-53;
      keys[row_idx]               = probability < config.matching_rate
                                      ? static_cast<int64_t>(mix(random_value) % config.build_rows)
                                      : -static_cast<int64_t>(row_idx) - 1;
    }
  }
}

std::unique_ptr<Table> make_table(SizeType rows,
                                  Config config,
                                  bool is_build,
                                  cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr)
{
  auto column = Column::create_fixed_width_column(DataType{DataType::INT64}, rows, stream, mr);
  generate_keys<<<std::min<uint64_t>((static_cast<uint64_t>(rows) + 255) / 256, 4096),
                  256,
                  0,
                  stream.get()>>>(
    static_cast<int64_t*>(column->mutable_data()), rows, config, is_build);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(column));
  return std::make_unique<Table>(rows, std::move(columns));
}

double elapsed_ms(Clock::time_point start)
{ return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

void run(Config const& config)
{
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  cuda::stream_ref stream{cudaStream_t{nullptr}};
  // Reserve a bounded pool based on this workload, leaving room for compiler/device overhead.
  std::size_t const pool_bytes = (uint64_t{64} * config.build_rows +
                                  uint64_t{48} * config.probe_rows + (256ULL << 20) + 255ULL) &
                                 ~255ULL;
  std::size_t free_bytes{}, total_bytes{};
  DBCOMPILER_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  DBCOMPILER_EXPECTS(pool_bytes < free_bytes, "Insufficient free GPU memory. Reduce input sizes");
  dbcompiler::CudaAsyncMemoryResource pool{pool_bytes};
  rmm::device_async_resource_ref mr{pool};
  int device{};
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  int visible_sms{};
  DBCOMPILER_CUDA_TRY(cudaDeviceGetAttribute(&visible_sms, cudaDevAttrMultiProcessorCount, device));

  dbcompiler::initialize_nvrtc_compiler();
  auto const jit_start = Clock::now();
  DataType const key_type{DataType::INT64};
  std::vector<ColumnDescriptor> const columns{{.type = key_type}};
  std::vector<std::shared_ptr<dbcompiler::Expression const>> const join_keys{
    std::make_shared<dbcompiler::ColumnRefExpression>(0, key_type)};
  // Both inputs join on their only column, using the same generator as query plan lowering.
  dbcompiler::EqualityJoinBitcode bitcode =
    dbcompiler::emit_equality_join(join_keys, join_keys, nullptr, columns, columns);
  dbcompiler::JoinBuildCodeContainer build_code(std::move(bitcode.build_hasher_source));
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer probe_code(
    std::move(bitcode.probe_hasher_source), std::move(bitcode.predicate_source));
  dbcompiler::JitCompileService compile_service;
  compile_service.submit({&build_code, &probe_code}).wait();
  double const jit_ms = elapsed_ms(jit_start);

  std::cout << "build_rows,probe_rows,matching_rate,run,jit_ms,build_ms,probe_ms,"
               "output_rows,expected_rows,visible_sms\n";
  // Run zero warms both build and probe with the full workload. Every run owns a fresh hash table.
  for (unsigned int run_idx = 0; run_idx <= config.runs; ++run_idx) {
    auto build_table = make_table(config.build_rows, config, true, stream, mr);
    auto probe_table = make_table(config.probe_rows, config, false, stream, mr);
    auto const keys =
      thrust::device_pointer_cast(static_cast<int64_t const*>(probe_table->column(0)->data()));
    SizeType const expected_rows =
      static_cast<SizeType>(thrust::count_if(thrust::cuda::par.on(stream.get()),
                                             keys,
                                             keys + config.probe_rows,
                                             [] __device__(int64_t key) { return key >= 0; }));
    dbcompiler::JoinBuildConcatenateOperator build(&build_code, {0}, {DataType{DataType::INT64}});
    std::unique_ptr<Table> ignored;
    build.execute(std::move(build_table), ignored, stream, mr);
    stream.sync();
    auto const build_start = Clock::now();
    build.finalize(stream, mr);
    stream.sync();
    double const build_ms = elapsed_ms(build_start);

    dbcompiler::DistinctKeyInnerJoinProbeOperator probe(&probe_code, &build);
    std::unique_ptr<Table> output;
    auto const probe_start = Clock::now();
    probe.execute(std::move(probe_table), output, stream, mr);
    stream.sync();
    double const probe_ms = elapsed_ms(probe_start);
    DBCOMPILER_EXPECTS(output != nullptr && output->num_rows() == expected_rows,
                       "Join output cardinality does not match generated input");
    if (run_idx != 0) {
      std::cout << std::setprecision(10) << config.build_rows << ',' << config.probe_rows << ','
                << config.matching_rate << ',' << run_idx << ',' << jit_ms << ',' << build_ms << ','
                << probe_ms << ',' << output->num_rows() << ',' << expected_rows << ','
                << visible_sms << '\n';
    }
  }
}
}  // namespace

int main(int argc, char** argv)
{
  if (argc == 2 && std::string_view{argv[1]} == "--help") {
    std::cout << "Usage: join_benchmark build_rows probe_rows matching_rate runs\n"
                 "All four arguments are required. Fixed seed 42, Bloom filter off.\n"
                 "One warmup, then one CSV row per measured run. Times are milliseconds.\n";
    return 0;
  }
  try {
    run(parse_config(argc, argv));
    return 0;
  } catch (std::exception const& error) {
    std::cerr << "join_benchmark: " << error.what() << '\n';
    return 1;
  }
}
