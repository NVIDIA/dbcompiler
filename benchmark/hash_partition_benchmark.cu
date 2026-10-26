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

// Single-GPU benchmark of the production shared-memory hash partition implementation.
// Metadata timing preallocates routing buffers; column-copy timing prepares routing outside timing.
// End-to-end timing includes production allocation, metadata, copying, and synchronization.
// Compilation, input generation, output reclamation, and correctness checks are outside timing.
// CUDA-event durations include host submission gaps. Publication retains output without transport.
// Build and run from the repository root in the dbcompiler environment:
//   cmake --build build --target hash_partition_benchmark -j
//   ./build/benchmark/hash_partition_benchmark --rows 10000000 --columns 1 --mode metadata

#include "../src/operator/shuffle/partition_materialization.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/row_hash.hpp>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/operator/shuffle.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/utilities/cuda_event.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>
#include <dbcompiler/utilities/nvtx.hpp>
#include <dbcompiler/utilities/random.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/version.cuh>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::ColumnLayoutResult;
using dbcompiler::DataType;
using dbcompiler::HashPartitionCodeContainer;
using dbcompiler::SizeType;
using dbcompiler::Table;
using Clock = std::chrono::steady_clock;

constexpr SizeType block_size    = 128;
constexpr SizeType max_grid_size = 80000;

enum class Distribution { uniform, hot };

struct Options {
  std::vector<SizeType> rows{1000000, 10000000, 100000000};
  std::vector<SizeType> columns{1, 4, 8};
  std::vector<SizeType> partitions{2, 4, 8, 16};
  std::vector<Distribution> distributions{Distribution::uniform, Distribution::hot};
  SizeType warmup    = 3;
  SizeType runs      = 10;
  SizeType seed      = 42;
  SizeType tile_rows = dbcompiler::default_preload_tile_rows;
  int device         = 0;
  bool preload_key   = false;
  bool help          = false;
  std::string mode   = "all";
  std::string csv_path;
};

char const* distribution_name(Distribution distribution)
{ return distribution == Distribution::uniform ? "uniform" : "hot"; }

void print_help()
{
  std::cout << "Usage: hash_partition_benchmark [options]\n"
            << "  --rows LIST          Row counts (default 1000000,10000000,100000000)\n"
            << "  --columns LIST       Total INT64 columns including key (default 1,4,8)\n"
            << "  --partitions LIST    Partition counts (default 2,4,8,16)\n"
            << "  --distribution LIST  uniform,hot (default both; hot has 90% equal keys)\n"
            << "  --warmup N           Warmup runs per experiment (default 3)\n"
            << "  --runs N             Measured runs per experiment (default 10)\n"
            << "  --seed N             Input generator seed (default 42)\n"
            << "  --device N           CUDA device ordinal (default 0)\n"
            << "  --tile-rows N        Hash-key preload tile size (default 1024)\n"
            << "  --preload-key        Stage the key with the production TMA path\n"
            << "  --mode MODE          all,operator,stages,metadata (default all)\n"
            << "  --csv PATH           Write results and configuration as CSV\n"
            << "  --help               Show this help\n\n"
            << "Input is dense, plain, non-nullable device memory. Generation, JIT, validation,\n"
            << "and output cleanup are excluded. End-to-end retains production allocations and\n"
            << "synchronization; metadata preallocates routing, and column copy prepares routing\n"
            << "outside timing. wall_ms includes completion; stream_ms is CUDA-event elapsed\n"
            << "time and can include host submission gaps. Logical IO excludes batch ranges,\n"
            << "atomics, pointer tables, and cache/transaction amplification.\n";
}

SizeType parse_number(std::string const& value)
{
  DBCOMPILER_EXPECTS(!value.empty() && value.find_first_not_of("0123456789") == std::string::npos,
                     "Expected a nonnegative integer, got: " + value);
  unsigned long long const number = std::stoull(value);
  DBCOMPILER_EXPECTS(number <= std::numeric_limits<SizeType>::max(), "Integer exceeds SizeType");
  return static_cast<SizeType>(number);
}

std::vector<std::string> split_list(std::string const& value)
{
  DBCOMPILER_EXPECTS(!value.empty() && value.back() != ',', "Expected a nonempty comma list");
  std::vector<std::string> result;
  std::istringstream input{value};
  std::string item;
  while (std::getline(input, item, ',')) {
    DBCOMPILER_EXPECTS(!item.empty(), "Empty list entry");
    result.push_back(item);
  }
  return result;
}

std::vector<SizeType> parse_numbers(std::string const& value)
{
  std::vector<SizeType> result;
  for (std::string const& item : split_list(value)) {
    result.push_back(parse_number(item));
  }
  return result;
}

Options parse_options(int argc, char** argv)
{
  Options options;
  for (int argument_idx = 1; argument_idx < argc; ++argument_idx) {
    std::string const argument = argv[argument_idx];
    if (argument == "--help") {
      options.help = true;
      return options;
    }
    if (argument == "--preload-key") {
      options.preload_key = true;
      continue;
    }
    DBCOMPILER_EXPECTS(argument_idx + 1 < argc, "Missing value for " + argument);
    std::string const value = argv[++argument_idx];
    if (argument == "--rows") {
      options.rows = parse_numbers(value);
    } else if (argument == "--columns") {
      options.columns = parse_numbers(value);
    } else if (argument == "--partitions") {
      options.partitions = parse_numbers(value);
    } else if (argument == "--distribution") {
      options.distributions.clear();
      for (std::string const& item : split_list(value)) {
        DBCOMPILER_EXPECTS(item == "uniform" || item == "hot", "Unknown distribution: " + item);
        options.distributions.push_back(item == "uniform" ? Distribution::uniform
                                                          : Distribution::hot);
      }
    } else if (argument == "--warmup") {
      options.warmup = parse_number(value);
    } else if (argument == "--runs") {
      options.runs = parse_number(value);
    } else if (argument == "--seed") {
      options.seed = parse_number(value);
    } else if (argument == "--tile-rows") {
      options.tile_rows = parse_number(value);
    } else if (argument == "--device") {
      SizeType const device = parse_number(value);
      DBCOMPILER_EXPECTS(device <= std::numeric_limits<int>::max(), "Device ordinal exceeds int");
      options.device = static_cast<int>(device);
    } else if (argument == "--csv") {
      options.csv_path = value;
    } else if (argument == "--mode") {
      options.mode = value;
    } else {
      throw dbcompiler::LogicError{"Unknown option: " + argument};
    }
  }
  DBCOMPILER_EXPECTS(options.runs > 0, "--runs must be positive");
  DBCOMPILER_EXPECTS(dbcompiler::is_valid_preload_tile_rows(options.tile_rows),
                     "--tile-rows must be a positive multiple of 128");
  DBCOMPILER_EXPECTS(options.mode == "all" || options.mode == "operator" ||
                       options.mode == "stages" || options.mode == "metadata",
                     "--mode must be all, operator, stages, or metadata");
  for (SizeType column_count : options.columns) {
    DBCOMPILER_EXPECTS(column_count > 0 && column_count <= dbcompiler::column_layout_max_slots,
                       "--columns must be in [1, 128]");
  }
  for (SizeType partition_count : options.partitions) {
    DBCOMPILER_EXPECTS(partition_count > 0, "--partitions must be positive");
    DBCOMPILER_EXPECTS(
      dbcompiler::partition_metadata_fits(partition_count, dbcompiler::hash_partition_batch_rows),
      "--partitions exceeds the 16-bit partition ID limit",
      dbcompiler::NotImplementedError);
  }
  return options;
}

__global__ void initialize_column_kernel(
  int64_t* output, int32_t const* random_values, SizeType num_rows, SizeType column_idx, bool hot)
{
  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < num_rows;
       row += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
    uint64_t const low_word =
      column_idx == 0 ? static_cast<uint32_t>(random_values[row]) : column_idx;
    uint64_t const value = (row << 32) | low_word;
    // Spread hot rows throughout the input instead of grouping them into one contiguous run.
    output[row] = hot && column_idx == 0 && row % 10 < 9 ? 0 : static_cast<int64_t>(value);
  }
}

std::unique_ptr<Table> make_input(SizeType num_rows,
                                  SizeType num_columns,
                                  Distribution distribution,
                                  Options const& options,
                                  cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<int32_t> random_values(num_rows, stream, mr);
  dbcompiler::generate_uniform_int32(
    random_values.data(), num_rows, std::numeric_limits<int32_t>::max(), options.seed, stream);
  std::vector<std::unique_ptr<Column>> columns;
  for (SizeType column_idx = 0; column_idx < num_columns; ++column_idx) {
    std::unique_ptr<Column> column =
      Column::create_fixed_width_column(DataType{DataType::INT64}, num_rows, stream, mr);
    if (num_rows > 0) {
      SizeType const grid_size =
        std::min(dbcompiler::divide_round_up(num_rows, block_size), max_grid_size);
      initialize_column_kernel<<<grid_size, block_size, 0, stream.get()>>>(
        static_cast<int64_t*>(column->mutable_data()),
        random_values.data(),
        num_rows,
        column_idx,
        distribution == Distribution::hot);
      DBCOMPILER_CUDA_TRY(cudaGetLastError());
    }
    columns.push_back(std::move(column));
  }
  stream.sync();
  return std::make_unique<Table>(num_rows, std::move(columns));
}

struct Workspace {
  Workspace(SizeType rows,
            SizeType partitions,
            cuda::stream_ref stream,
            rmm::device_async_resource_ref mr)
    : num_rows{rows},
      num_partitions{partitions},
      row_metadata(rows, stream, mr),
      batch_ranges(static_cast<std::size_t>(
                     dbcompiler::divide_round_up(rows, dbcompiler::hash_partition_batch_rows)) *
                     dbcompiler::batch_partition_capacity(partitions),
                   stream,
                   mr),
      batch_counts(
        dbcompiler::divide_round_up(rows, dbcompiler::hash_partition_batch_rows), stream, mr),
      partition_counts(partitions, stream, mr)
  {
  }

  SizeType num_rows;
  SizeType num_partitions;
  rmm::device_uvector<SizeType> row_metadata;
  rmm::device_uvector<dbcompiler::BatchPartitionRange> batch_ranges;
  rmm::device_uvector<SizeType> batch_counts;
  rmm::device_uvector<SizeType> partition_counts;
};

void launch_metadata(HashPartitionCodeContainer const& code,
                     ColumnLayoutResult& layout,
                     Workspace& workspace,
                     SizeType preload_rows,
                     cuda::stream_ref stream)
{
  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(workspace.partition_counts.data(),
                                      0,
                                      workspace.partition_counts.size() * sizeof(SizeType),
                                      stream.get()));
  if (workspace.num_rows == 0) { return; }
  DBCOMPILER_EXPECTS(layout.tile_buffer_bytes <= code.max_dynamic_smem_bytes(),
                     "Hash preload exceeds the shared-memory limit");
  SizeType const grid_size =
    std::min(dbcompiler::divide_round_up(workspace.num_rows, dbcompiler::hash_partition_batch_rows),
             dbcompiler::hash_partition_max_grid_size);
  SizeType* row_metadata                        = workspace.row_metadata.data();
  dbcompiler::BatchPartitionRange* batch_ranges = workspace.batch_ranges.data();
  SizeType* batch_counts                        = workspace.batch_counts.data();
  SizeType* partition_counts                    = workspace.partition_counts.data();
  void* arguments[]                             = {&layout.cols,
                                                   &workspace.num_rows,
                                                   &preload_rows,
                                                   &workspace.num_partitions,
                                                   &row_metadata,
                                                   &batch_ranges,
                                                   &batch_counts,
                                                   &partition_counts};
  DBCOMPILER_CU_TRY(cuLaunchKernel(code.partition_kernel(),
                                   grid_size,
                                   1,
                                   1,
                                   dbcompiler::hash_partition_block_size,
                                   1,
                                   1,
                                   static_cast<unsigned int>(layout.tile_buffer_bytes),
                                   stream.get(),
                                   arguments,
                                   nullptr));
}

struct OutputState {
  std::mutex mutex;
  std::vector<std::unique_ptr<Table>> chunks;
  bool finished = false;
};

class HoldingPublication final : public dbcompiler::ExchangePublication {
 public:
  explicit HoldingPublication(OutputState& state) : state_{state} {}
  void append_to_all(std::unique_ptr<Table>,
                     cuda::stream_ref,
                     rmm::device_async_resource_ref) override
  { throw dbcompiler::NotImplementedError{"This benchmark uses targeted publication"}; }
  void append_to(SizeType receiver,
                 std::unique_ptr<Table> chunk,
                 cuda::stream_ref,
                 rmm::device_async_resource_ref) override
  {
    DBCOMPILER_EXPECTS(receiver == 0 && chunk != nullptr, "Invalid benchmark publication");
    std::lock_guard lock{state_.mutex};
    DBCOMPILER_EXPECTS(!state_.finished, "Publication already finished");
    state_.chunks.push_back(std::move(chunk));
  }
  void finish() override
  {
    DBCOMPILER_EXPECTS(!state_.finished, "Publication finished twice");
    state_.finished = true;
  }

 private:
  OutputState& state_;
};

// Check routing with xxHash independently of the JIT row hasher. Payloads identify source rows;
// a one-column hot input instead checks the number of indistinguishable zero keys separately.
__global__ void verify_rows_kernel(int64_t const* input_keys,
                                   int64_t const* output_keys,
                                   int64_t const* row_ids,
                                   SizeType* source_rows,
                                   SizeType count,
                                   SizeType num_rows,
                                   SizeType partition,
                                   SizeType num_partitions,
                                   bool indistinguishable_hot,
                                   unsigned int* occurrences,
                                   unsigned int* hot_count,
                                   unsigned int* failure)
{
  for (uint64_t output_row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       output_row < count;
       output_row += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
    int64_t const key = output_keys[output_row];
    SizeType const expected_partition =
      dbcompiler::xxhash32(static_cast<unsigned long long>(key), dbcompiler::hash_partition_seed) %
      num_partitions;
    if (partition != expected_partition) { atomicOr(failure, 1u); }
    source_rows[output_row] = 0;
    if (indistinguishable_hot && key == 0) {
      atomicAdd(hot_count, 1u);
      continue;
    }
    uint64_t const source_row = static_cast<uint64_t>(row_ids[output_row]) >> 32;
    if (source_row >= num_rows) {
      atomicOr(failure, 1u);
      continue;
    }
    source_rows[output_row] = static_cast<SizeType>(source_row);
    if (input_keys[source_row] != key || atomicAdd(occurrences + source_row, 1u) != 0) {
      atomicOr(failure, 1u);
    }
  }
}

__global__ void verify_column_kernel(int64_t const* input,
                                     int64_t const* output,
                                     SizeType const* indices,
                                     SizeType num_rows,
                                     unsigned int* failure)
{
  for (uint64_t row_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row_idx < num_rows;
       row_idx += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
    if (output[row_idx] != input[indices[row_idx]]) { atomicOr(failure, 1u); }
  }
}

__global__ void verify_occurrences_kernel(unsigned int const* occurrences,
                                          SizeType num_rows,
                                          bool indistinguishable_hot,
                                          unsigned int* failure)
{
  for (uint64_t row_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row_idx < num_rows;
       row_idx += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
    unsigned int const expected = indistinguishable_hot && row_idx % 10 < 9 ? 0 : 1;
    if (occurrences[row_idx] != expected) { atomicOr(failure, 1u); }
  }
}

void validate_output(Table const& input,
                     std::vector<SizeType> const& counts,
                     Distribution distribution,
                     OutputState const& state,
                     cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr)
{
  rmm::device_scalar<unsigned int> failure =
    dbcompiler::zeroed_device_scalar<unsigned int>(stream, mr);
  rmm::device_scalar<unsigned int> hot_count =
    dbcompiler::zeroed_device_scalar<unsigned int>(stream, mr);
  rmm::device_uvector<unsigned int> occurrences(input.num_rows(), stream, mr);
  if (input.num_rows() > 0) {
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(
      occurrences.data(), 0, occurrences.size() * sizeof(unsigned int), stream.get()));
  }
  bool const indistinguishable_hot = input.num_columns() == 1 && distribution == Distribution::hot;
  std::size_t chunk_idx            = 0;
  for (SizeType partition = 0; partition < counts.size(); ++partition) {
    SizeType const count = counts[partition];
    if (count == 0) { continue; }
    DBCOMPILER_EXPECTS(chunk_idx < state.chunks.size(), "Missing output partition");
    Table const& output = *state.chunks[chunk_idx++];
    DBCOMPILER_EXPECTS(output.num_rows() == count && output.num_columns() == input.num_columns(),
                       "Output shape differs from partition counts");
    for (SizeType column_idx = 0; column_idx < output.num_columns(); ++column_idx) {
      Column const* column = output.column(column_idx);
      DBCOMPILER_EXPECTS(column->owns_data() && column->pos_list() == nullptr &&
                           column->data_sequence().spec().is_plain(),
                         "Output is not dense, plain, owning storage");
    }
    SizeType const grid_size =
      std::min(dbcompiler::divide_round_up(count, block_size), max_grid_size);
    rmm::device_uvector<SizeType> actual_rows(count, stream, mr);
    SizeType const row_id_column = input.num_columns() > 1 ? 1 : 0;
    verify_rows_kernel<<<grid_size, block_size, 0, stream.get()>>>(
      static_cast<int64_t const*>(input.column(0)->data()),
      static_cast<int64_t const*>(output.column(0)->data()),
      static_cast<int64_t const*>(output.column(row_id_column)->data()),
      actual_rows.data(),
      count,
      input.num_rows(),
      partition,
      static_cast<SizeType>(counts.size()),
      indistinguishable_hot,
      occurrences.data(),
      hot_count.data(),
      failure.data());
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
    for (SizeType column_idx = 0; column_idx < output.num_columns(); ++column_idx) {
      verify_column_kernel<<<grid_size, block_size, 0, stream.get()>>>(
        static_cast<int64_t const*>(input.column(column_idx)->data()),
        static_cast<int64_t const*>(output.column(column_idx)->data()),
        actual_rows.data(),
        count,
        failure.data());
      DBCOMPILER_CUDA_TRY(cudaGetLastError());
    }
  }
  DBCOMPILER_EXPECTS(chunk_idx == state.chunks.size(), "Unexpected extra output partitions");
  if (input.num_rows() > 0) {
    SizeType const grid_size =
      std::min(dbcompiler::divide_round_up(input.num_rows(), block_size), max_grid_size);
    verify_occurrences_kernel<<<grid_size, block_size, 0, stream.get()>>>(
      occurrences.data(), input.num_rows(), indistinguishable_hot, failure.data());
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
  }
  SizeType const expected_hot =
    indistinguishable_hot ? input.num_rows() - input.num_rows() / 10 : 0;
  DBCOMPILER_EXPECTS(hot_count.value(stream) == expected_hot,
                     "Hot-key multiplicity differs from input");
  DBCOMPILER_EXPECTS(failure.value(stream) == 0,
                     "Partition, row completeness, or column values failed");
}

double median(std::vector<double> values)
{
  std::sort(values.begin(), values.end());
  std::size_t const middle = values.size() / 2;
  return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2 : values[middle];
}

struct Timing {
  double wall_ms   = 0;
  double stream_ms = 0;
  SizeType samples = 0;
};

template <typename Prepare, typename Operation>
Timing measure(char const* phase,
               Options const& options,
               cuda::stream_ref stream,
               Prepare&& prepare,
               Operation&& operation)
{
  dbcompiler::CudaEvent start{cudaEventDefault};
  dbcompiler::CudaEvent stop{cudaEventDefault};
  {
    dbcompiler::ScopedRange range{"warmup"};
    for (SizeType warmup_idx = 0; warmup_idx < options.warmup; ++warmup_idx) {
      prepare();
      stream.sync();
      operation();
      stream.sync();
    }
  }
  std::vector<double> wall_samples;
  std::vector<double> stream_samples;
  for (SizeType run_idx = 0; run_idx < options.runs; ++run_idx) {
    prepare();
    stream.sync();
    dbcompiler::ScopedRange range{phase};
    start.record(stream);
    Clock::time_point const wall_start = Clock::now();
    operation();
    stop.record(stream);
    stop.synchronize();
    wall_samples.push_back(
      std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count());
    stream_samples.push_back(dbcompiler::elapsed_ms(start, stop));
  }
  return {median(wall_samples), median(stream_samples), options.runs};
}

struct PhaseResult {
  char const* phase;
  Timing timing;
  std::optional<uint64_t> logical_bytes;
  uint64_t counts_d2h_bytes = 0;
};

std::string csv_quote(std::string const& value)
{
  std::string quoted = "\"";
  for (char character : value) {
    if (character == '"') { quoted += '"'; }
    quoted += character;
  }
  return quoted + '"';
}

void run_case(Table const& input,
              HashPartitionCodeContainer const& code,
              SizeType num_partitions,
              Distribution distribution,
              Options const& options,
              cudaDeviceProp const& device,
              std::ostream* csv,
              cuda::stream_ref stream,
              rmm::device_async_resource_ref mr)
{
  std::string const case_name = "hash_partition rows=" + std::to_string(input.num_rows()) +
                                " columns=" + std::to_string(input.num_columns()) +
                                " partitions=" + std::to_string(num_partitions) +
                                " distribution=" + distribution_name(distribution);
  dbcompiler::ScopedRange case_range{case_name.c_str()};
  auto workspace = std::make_unique<Workspace>(input.num_rows(), num_partitions, stream, mr);
  ColumnLayoutResult layout =
    input.column_layout(code.preload_columns(), options.tile_rows, stream);
  launch_metadata(code, layout, *workspace, options.tile_rows, stream);
  std::vector<SizeType> counts(num_partitions);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(counts.data(),
                                      workspace->partition_counts.data(),
                                      counts.size() * sizeof(SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();
  DBCOMPILER_EXPECTS(std::accumulate(counts.begin(), counts.end(), uint64_t{0}) == input.num_rows(),
                     "Metadata partition counts do not cover the input");

  uint64_t const rows = input.num_rows();
  uint64_t const metadata_bytes =
    workspace->row_metadata.size() * sizeof(SizeType) +
    workspace->batch_ranges.size() * sizeof(dbcompiler::BatchPartitionRange) +
    workspace->batch_counts.size() * sizeof(SizeType) +
    workspace->partition_counts.size() * sizeof(SizeType);
  uint64_t const counts_d2h_bytes =
    rows > 0 ? static_cast<uint64_t>(num_partitions) * sizeof(SizeType) : 0;
  OutputState state;
  HoldingPublication publication{state};
  std::vector<PhaseResult> results;
  if (options.mode != "operator") {
    auto no_prepare = [] {};
    Timing const metadata_timing =
      rows == 0 ? Timing{} : measure("metadata", options, stream, no_prepare, [&] {
        launch_metadata(code, layout, *workspace, options.tile_rows, stream);
      });
    results.push_back({"metadata", metadata_timing, rows * 12});
    std::unique_ptr<Table> copy_input;
    auto prepare_copy = [&] {
      state.chunks.clear();
      copy_input = input.view();
      workspace.reset();
      workspace = std::make_unique<Workspace>(input.num_rows(), num_partitions, stream, mr);
      launch_metadata(code, layout, *workspace, options.tile_rows, stream);
    };
    auto copy_columns = [&] {
      std::vector<std::unique_ptr<Table>> partitions =
        dbcompiler::materialize_partitions(*copy_input,
                                           std::move(workspace->row_metadata),
                                           std::move(workspace->batch_ranges),
                                           std::move(workspace->batch_counts),
                                           std::move(workspace->partition_counts),
                                           stream,
                                           mr);
      for (std::unique_ptr<Table>& partition : partitions) {
        if (partition != nullptr) { publication.append_to(0, std::move(partition), stream, mr); }
      }
    };
    if (options.mode == "metadata") {
      // Check the measured routing with one untimed copy, without repeating payload work.
      copy_input = input.view();
      copy_columns();
    } else {
      Timing const copy_timing =
        measure("column_copy", options, stream, prepare_copy, copy_columns);
      results.push_back(
        {"column_copy", copy_timing, rows * input.num_columns() * 20, counts_d2h_bytes});
    }
    validate_output(input, counts, distribution, state, stream, mr);
  }
  workspace.reset();
  if (options.mode == "all" || options.mode == "operator") {
    std::unique_ptr<dbcompiler::HashShuffleSinkOperator> sink;
    std::unique_ptr<Table> input_view;
    std::unique_ptr<Table> output;
    auto prepare_operator = [&] {
      sink.reset();
      state.chunks.clear();
      state.finished = false;
      sink           = std::make_unique<dbcompiler::HashShuffleSinkOperator>(
        &code, options.tile_rows, num_partitions, 1, std::make_unique<HoldingPublication>(state));
      input_view = input.view();
    };
    Timing const timing = measure("end_to_end", options, stream, prepare_operator, [&] {
      dbcompiler::OperatorState const result =
        sink->execute(std::move(input_view), output, stream, mr);
      DBCOMPILER_EXPECTS(result == dbcompiler::OperatorState::finished && output == nullptr,
                         "Unexpected hash shuffle operator state");
      sink->finalize(stream, mr);
    });
    // Key read + packed routing write, then routing read + value read/write for each column.
    // Batch ranges, atomics, and pointer tables are excluded from this logical IO model.
    results.push_back(
      {"end_to_end", timing, rows * (12 + 20 * input.num_columns()), counts_d2h_bytes});
    validate_output(input, counts, distribution, state, stream, mr);
    DBCOMPILER_EXPECTS(state.finished, "Operator did not finalize publication");
  }

  SizeType nonempty = 0;
  SizeType min_rows = input.num_rows();
  SizeType max_rows = 0;
  for (SizeType count : counts) {
    nonempty += count > 0;
    min_rows = std::min(min_rows, count);
    max_rows = std::max(max_rows, count);
  }
  std::string const build_type = std::string{DBCOMPILER_BENCHMARK_BUILD_TYPE}.empty()
                                   ? "unspecified"
                                   : DBCOMPILER_BENCHMARK_BUILD_TYPE;
  std::cout << '\n'
            << case_name << " nonempty=" << nonempty << " min_rows=" << min_rows
            << " max_rows=" << max_rows << " metadata_buffer_bytes=" << metadata_bytes
            << " validation=passed\n";
  for (PhaseResult const& result : results) {
    double const rows_per_second =
      result.timing.wall_ms > 0 ? rows * 1000.0 / result.timing.wall_ms : 0;
    std::optional<double> gbps;
    if (result.logical_bytes && result.timing.wall_ms > 0) {
      gbps = *result.logical_bytes / (result.timing.wall_ms * 1e6);
    }
    std::cout << "  " << std::left << std::setw(12) << result.phase << " wall_ms=" << std::fixed
              << std::setprecision(4) << result.timing.wall_ms
              << " stream_ms=" << result.timing.stream_ms << " Mrows/s=" << rows_per_second / 1e6
              << " logical_GB/s=";
    if (gbps) {
      std::cout << *gbps;
    } else {
      std::cout << "n/a";
    }
    std::cout << '\n';
    if (csv == nullptr) { continue; }
    *csv << rows << ',' << input.num_columns() << ',' << num_partitions << ','
         << distribution_name(distribution) << ',' << options.seed << ',' << options.device << ','
         << options.tile_rows << ',' << options.preload_key << ',' << options.mode << ','
         << result.phase << ',' << options.warmup << ',' << result.timing.samples << ','
         << std::fixed << std::setprecision(6) << result.timing.wall_ms << ','
         << result.timing.stream_ms << ',' << rows_per_second << ',';
    if (result.logical_bytes) { *csv << *result.logical_bytes; }
    *csv << ',';
    if (gbps) { *csv << *gbps; }
    *csv << ',' << nonempty << ',' << min_rows << ',' << max_rows << ',' << result.counts_d2h_bytes
         << ',' << metadata_bytes << ',' << CUB_VERSION << ',' << csv_quote(build_type) << ','
         << csv_quote(device.name) << ',' << device.major << '.' << device.minor << ",passed\n";
  }
  if (csv != nullptr) {
    csv->flush();
    DBCOMPILER_EXPECTS(csv->good(), "Failed to write CSV results");
  }
  state.chunks.clear();
  stream.sync();
}

int run(Options const& options)
{
  DBCOMPILER_CUDA_TRY(cudaSetDevice(options.device));
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  cudaDeviceProp device{};
  DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&device, options.device));
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  cuda::stream_ref const stream{owned_stream};
  uint64_t const max_rows            = *std::max_element(options.rows.begin(), options.rows.end());
  uint64_t const max_columns = *std::max_element(options.columns.begin(), options.columns.end());
  uint64_t const max_partitions =
    *std::max_element(options.partitions.begin(), options.partitions.end());
  // Reserve room for input, output, routing metadata, and untimed validation buffers.
  uint64_t const pool_bytes = dbcompiler::align_up(
    max_rows * (max_columns * 16 + 64) + max_partitions * 64 + (uint64_t{64} << 20), uint64_t{256});
  std::size_t free_bytes  = 0;
  std::size_t total_bytes = 0;
  DBCOMPILER_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  DBCOMPILER_EXPECTS(
    pool_bytes < free_bytes,
    "Benchmark pool exceeds free GPU memory. Reduce --rows, --columns, or --partitions");
  dbcompiler::CudaAsyncMemoryResource pool{static_cast<std::size_t>(pool_bytes)};
  rmm::device_async_resource_ref mr{pool};

  std::vector<dbcompiler::ColumnDescriptor> const descriptors{
    dbcompiler::ColumnDescriptor{.type = DataType{DataType::INT64}}};
  std::vector<std::shared_ptr<dbcompiler::Expression const>> const keys{
    std::make_shared<dbcompiler::ColumnRefExpression>(0, DataType{DataType::INT64})};
  std::vector<SizeType> const preload =
    options.preload_key ? std::vector<SizeType>{0} : std::vector<SizeType>{};
  HashPartitionCodeContainer code{dbcompiler::emit_row_hash_bitcode(keys, descriptors, preload)};
  {
    dbcompiler::JitCompileService service{1};
    service.submit({&code}).wait();
  }
  code.prepare(dbcompiler::GPUDeviceId{options.device});
  std::ofstream csv;
  if (!options.csv_path.empty()) {
    csv.open(options.csv_path);
    DBCOMPILER_EXPECTS(csv.good(), "Cannot open CSV output: " + options.csv_path);
    csv << "rows,columns,partitions,distribution,seed,device,tile_rows,preload_key,mode,phase,"
           "warmup,samples,wall_ms_median,stream_ms_median,rows_per_second,estimated_logical_bytes,"
           "estimated_logical_gbps,nonempty_partitions,min_partition_rows,max_partition_rows,"
           "partition_counts_d2h_bytes,metadata_buffer_bytes,cub_version,build_type,"
           "gpu_name,compute_capability,validation\n";
  }
  std::cout << "GPU: " << device.name << " SM" << device.major << device.minor
            << " CUB=" << CUB_VERSION << " build_type="
            << (std::string{DBCOMPILER_BENCHMARK_BUILD_TYPE}.empty()
                  ? "unspecified"
                  : DBCOMPILER_BENCHMARK_BUILD_TYPE)
            << " pool_bytes=" << pool_bytes << '\n'
            << "Independent stage medians are not additive. Logical IO excludes batch ranges,\n"
            << "atomics, pointer tables, and memory-transaction/cache amplification. "
               "No inter-GPU transport.\n";
  for (SizeType num_rows : options.rows) {
    for (SizeType num_columns : options.columns) {
      for (Distribution distribution : options.distributions) {
        std::unique_ptr<Table> input =
          make_input(num_rows, num_columns, distribution, options, stream, mr);
        for (SizeType num_partitions : options.partitions) {
          run_case(*input,
                   code,
                   num_partitions,
                   distribution,
                   options,
                   device,
                   csv.is_open() ? &csv : nullptr,
                   stream,
                   mr);
        }
        input.reset();
        stream.sync();
      }
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    Options const options = parse_options(argc, argv);
    if (options.help) {
      print_help();
      return 0;
    }
    return run(options);
  } catch (std::exception const& error) {
    std::cerr << "hash_partition_benchmark: " << error.what() << '\n';
    return 1;
  }
}
