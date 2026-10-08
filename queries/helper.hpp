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

#pragma once

#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/nvtx.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cudf {
class table;
}  // namespace cudf

namespace dbcompiler::io {
class IOCache;
}

namespace dbcompiler::queries {

/// Where the input table lives during the query: device memory (default), THP-backed host
/// memory, or on disk as NVCOMP-parquet files.
enum class InputLocation { device, host, file };

struct CmdArguments {
  std::string dataset_path;
  InputLocation input_location = InputLocation::device;
  /// Worker threads driving the query pipelines.
  SizeType num_threads = 1;
  /// Override for the soft row limit per loaded catalog partition; 0 keeps each query's default.
  /// Partitions are the in-memory scan's morsel granularity. File-backed scans ignore it and emit
  /// one row group at a time.
  SizeType scan_chunk_rows = 0;
};

/**
 * @brief Parses query executable arguments.
 *
 * Accepts `<tpch_dataset_path> [--input-location <device|host|file>] [--num-threads <N>]
 * [--scan-chunk-rows <N>]`. Prints a short usage line to stderr and returns `std::nullopt` if the
 * arguments are missing or invalid.
 *
 * @param[in] argc Argument count from `main`.
 * @param[in] argv Argument values from `main`.
 * @return Parsed arguments, or `std::nullopt` when the arguments are invalid.
 */
[[nodiscard]] std::optional<CmdArguments> parse_cmd_arguments(int argc, char** argv);

/**
 * @brief Builds the path to a TPC-H table parquet file under a dataset directory.
 *
 * @param[in] dataset_path    Root path to the TPC-H dataset.
 * @param[in] table_file_name Table parquet file name.
 * @return Full path to the table parquet file.
 */
[[nodiscard]] std::string tpch_table_path(std::string const& dataset_path,
                                          std::string const& table_file_name);

/**
 * @brief Builds NVRTC source for a single-column INT64 join-key hasher.
 *
 * Emits a device function named `function_name` with the standard hasher signature
 * `(ColumnLayout const* cols, void const* shared_base, unsigned int local_idx, unsigned int
 * global_idx)` that hashes the INT64 key in column `column_idx` with `xxhash32` (seed 0). Whether
 * the key resolves through a position list follows from its descriptor, as does its layout slot,
 * which is why the whole column list is needed and not just the key's index.
 *
 * The emitted code reads the key from global memory at the absolute row, so an `NvrtcSource`
 * wrapping this text must leave its `preload_columns` empty.
 *
 * @param[in] function_name Name of the emitted `extern "C" __device__` hasher.
 * @param[in] descriptors   One descriptor per column of the probed table, in column order.
 * @param[in] column_idx    Index of the column holding the INT64 key.
 * @return NVRTC source defining the hasher.
 */
[[nodiscard]] std::string make_int64_join_hasher_src(
  std::string const& function_name,
  std::vector<dbcompiler::ColumnDescriptor> descriptors,
  dbcompiler::SizeType column_idx);

/**
 * @brief Returns 90% of the current device's total memory, rounded down to 256 bytes.
 *
 * @return Pool size in bytes.
 */
[[nodiscard]] std::size_t device_memory_pool_size();

/**
 * @brief Owns the memory resources a query uses and exposes its scratch/storage references.
 *
 * Always holds the device pool, used for all transient load scratch, compression temporaries, and
 * query execution. When host input storage is requested it additionally holds the THP-backed host
 * pool that the loaded input table is staged into.
 *
 * Must outlive every consumer of `scratch`/`storage`, including the catalog that owns the loaded
 * table buffers.
 */
struct MemoryResources {
  /// Device allocation and reusable worker resources shared by all timed runs.
  std::shared_ptr<GPURuntime> runtime;
  /// Device resource for load scratch, compression, and query execution.
  rmm::device_async_resource_ref scratch;
  /// Load target for the persistent table buffers, equals `scratch` for device input, the host THP
  /// pool for host input.
  rmm::device_async_resource_ref storage;
  /// Pinned staging pool reference for streaming scans; only set for file input.
  std::optional<rmm::host_device_async_resource_ref> staging;
  dbcompiler::io::IOCache* io_cache = nullptr;
};

/**
 * @brief Builds the device memory pool and, for host input, the host memory pool.
 *
 * File input uses RMM's free-list pool. Other modes use a CUDA async pool. Both pools reserve and
 * cap their capacity at 90% of total device memory. Installs the device pool as the current device
 * resource.
 *
 * @param[in] input_location Where the input table is stored: device, host, or file.
 *
 * @return Owned memory resources.
 */
[[nodiscard]] MemoryResources make_query_mr(InputLocation input_location);

/**
 * @brief Writes a dbcompiler table to a Parquet file via libcudf.
 *
 * The table is consumed because the dbcompiler-to-cudf conversion moves owned buffers into the
 * cudf table when possible.
 *
 * @param[in] table        Table to write; ownership is taken.
 * @param[in] path         Destination Parquet path.
 * @param[in] column_names Output column names, one per table column.
 * @param[in] stream       CUDA stream used for conversion and writing.
 * @param[in] mr           Device memory resource used for conversion allocations.
 * @param[in] limit        Optional row limit. When set, only the first `limit` rows are written.
 *
 * @throw LogicError if `table` is null or `column_names` does not match the table width.
 */
void write_table_to_parquet(std::unique_ptr<Table> table,
                            std::string const& path,
                            std::vector<std::string> const& column_names,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr,
                            std::optional<SizeType> limit = std::nullopt);

/**
 * @brief Writes a cudf table to a Parquet file, naming each output column.
 *
 * @param[in] table        cudf table to write; ownership is taken.
 * @param[in] path         Destination Parquet path.
 * @param[in] column_names Output column names, one per table column.
 * @param[in] stream       CUDA stream used for writing.
 *
 * @throw LogicError if `table` is null or `column_names` does not match the table width.
 */
void write_cudf_table_to_parquet(std::unique_ptr<cudf::table> table,
                                 std::string const& path,
                                 std::vector<std::string> const& column_names,
                                 rmm::cuda_stream_view stream);

/**
 * @brief Drives one pipeline using the runtime's reusable workers when num_threads > 1.
 */
inline void execute_pipeline(std::span<dbcompiler::Operator* const> pipeline,
                             SizeType num_threads,
                             rmm::cuda_stream_view stream,
                             GPURuntime& runtime)
{
  dbcompiler::CPUAffinityGuard const affinity{
    runtime.host_runtime() == nullptr ? std::vector<int>{} : runtime.host_runtime()->cpus()};
  if (num_threads > 1) {
    runtime.workers().execute(pipeline, num_threads, stream, runtime.mr());
  } else {
    dbcompiler::execute_single_thread(pipeline, stream, runtime.mr());
  }
}

/**
 * @brief Runs a query multiple times and returns each run's wall-clock duration.
 *
 * `run` must perform one complete execution: construct the operators, drive the pipeline(s), and
 * retrieve the result, and must synchronize the stream before returning so the measured time
 * includes the device work. Build a fresh set of operators inside `run` on every call.
 *
 * @param[in] num_runs Number of timed runs.
 * @param[in] query_id Query identifier used to label the per-run NVTX range, e.g. `"TPC-H Q6"`.
 * @param[in] run      Callable invoked once per run.
 *
 * @return One elapsed time in milliseconds per run, in run order.
 */
template <typename Fn>
[[nodiscard]] std::vector<double> time_runs(int num_runs, std::string const& query_id, Fn&& run)
{
  std::vector<double> samples_ms;
  samples_ms.reserve(static_cast<std::size_t>(num_runs > 0 ? num_runs : 0));
  std::string const run_range_name = "Run " + query_id;
  for (int run_idx = 0; run_idx < num_runs; ++run_idx) {
    ScopedRange const run_range{run_range_name};
    auto const start = std::chrono::steady_clock::now();
    run();
    auto const end = std::chrono::steady_clock::now();
    samples_ms.push_back(
      static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count()) /
      1e3);
  }
  return samples_ms;
}

/**
 * @brief Prints the JIT time, every execution sample, and the fastest sample to stdout.
 *
 * Emits three lines:
 * @code
 * jit_ms=<jit_ms>
 * exec_ms=<run0>,<run1>,...
 * exec_ms_min=<min>
 * @endcode
 *
 * @param[in] jit_ms  One-time JIT compilation time in milliseconds.
 * @param[in] exec_ms Per-run execution times in milliseconds; must be non-empty.
 */
void report_run_timings(double jit_ms, std::vector<double> const& exec_ms);

/**
 * @brief Compiles code containers on a temporary JitCompileService and waits for them.
 *
 * The service uses the calling thread's current CUDA context, so the kernels load on its GPU. Its
 * worker threads start in this call and stop before it returns.
 *
 * @param[in] containers  Containers to compile, each in `CompileState::not_compiled`.
 * @param[in] num_threads Maximum number of worker threads. Zero, the default, uses
 *                        `std::thread::hardware_concurrency()`.
 *
 * @throw LogicError if the calling thread has no current CUDA context or a container is invalid.
 * @throw The first compilation or link failure, after every started step has finished.
 */
void compile_in_parallel(std::vector<CodeContainer*> const& containers, SizeType num_threads = 0);

}  // namespace dbcompiler::queries
