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
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/nvtx.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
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

namespace dbcompiler::queries {

/// Where the input table lives during the query: device memory (default), THP-backed host
/// memory, or on disk as NVCOMP-parquet files.
enum class InputLocation { device, host, file };

struct CmdArguments {
  std::string dataset_path;
  InputLocation input_location = InputLocation::device;
  /// Worker threads driving the query pipelines; values above 1 select `execute_multi_thread`.
  SizeType num_threads = 1;
  /// Soft row limit override for the in-memory scan sources; 0 keeps each query's default.
  /// File-backed scans ignore it and always emit one partition per row group.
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
 * @brief Builds NVRTC source for a single-column INT64 join-key hasher using the legacy ABI.
 *
 * Emits a device function named `function_name` with the standard hasher signature
 * `(void const* const* columns, unsigned int row_idx)` that hashes the INT64 key in column
 * `column_idx` with `xxhash32` (seed 0). Build and probe sides must hash the matching key column so
 * equal keys hash equally.
 *
 * When `resolve_pos_list` is true the function reads the column's position list and indexes through
 * it, so it works on late-materialized input (e.g. a filter or join-probe result). Pass false only
 * when the column is known to be dense, which skips the indirection.
 *
 * @param[in] function_name    Name of the emitted `extern "C" __device__` hasher.
 * @param[in] column_idx       Index of the column holding the INT64 key.
 * @param[in] resolve_pos_list Whether to resolve the column's position list before reading the key.
 * @return NVRTC source defining the hasher.
 */
[[nodiscard]] std::string make_int64_join_hasher_src_legacy(std::string const& function_name,
                                                            unsigned int column_idx,
                                                            bool resolve_pos_list);

/**
 * @brief Builds NVRTC source for a single-column INT64 join-key hasher.
 *
 * Emits a device function named `function_name` with the standard hasher signature
 * `(ColumnLayout const* cols, void const* shared_base, unsigned int local_idx, unsigned int
 * global_idx)` that hashes the INT64 key in column `column_idx` with `xxhash32` (seed 0). Whether
 * the key resolves through a position list follows from its descriptor, as does its layout slot,
 * which is why the whole column list is needed and not just the key's index.
 *
 * The emitted code reads the key from global memory at the absolute row, so the operator must not
 * TMA-preload the column.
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
 * @brief Returns 90% of the current device's total memory, rounded up to 256 bytes.
 *
 * @return Pool size in bytes.
 */
[[nodiscard]] std::size_t device_memory_pool_size();

/**
 * @brief Returns the host-memory pool size for host-backed table storage.
 *
 * Defaults to 80% of total host RAM, rounded down to the upstream allocation alignment.
 * Overridable via the `DBCOMPILER_HOST_POOL_BYTES` environment variable.
 *
 * @param[in] allocation_alignment Alignment/granularity used by the upstream memory resource.
 * @return Pool size in bytes.
 */
[[nodiscard]] std::size_t host_memory_pool_size(std::size_t allocation_alignment);

/**
 * @brief Owns the memory resources a query uses and exposes its scratch/storage references.
 *
 * Always holds the device pool , used for all transient load scratch, compression temporaries, and
 * query execution. When host input storage is requested it additionally holds the THP-backed host
 * pool that the loaded input table is staged into.
 *
 * Must outlive every consumer of `scratch`/`storage`, including the catalog that owns the loaded
 * table buffers.
 */
struct MemoryResources {
  std::unique_ptr<rmm::mr::cuda_memory_resource> cuda_mr;
  std::unique_ptr<rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>> device_pool;
  /// Host THP resource and its non-growing pool. Both null unless host input storage was requested.
  std::unique_ptr<THPHostMemoryResource> host_mr;
  std::unique_ptr<rmm::mr::pool_memory_resource<THPHostMemoryResource>> host_pool;
  /// Pinned host resource and its pool, backing `ParquetScanOperator` staging buffers. Both null
  /// unless file input was requested.
  std::unique_ptr<rmm::mr::pinned_host_memory_resource> pinned_mr;
  std::unique_ptr<rmm::mr::pool_memory_resource<rmm::mr::pinned_host_memory_resource>> pinned_pool;
  /// Device pool for transient load scratch, compression temporaries, and all query execution.
  rmm::device_async_resource_ref scratch;
  /// Load target for the persistent table buffers, equals `scratch` for device input, the host THP
  /// pool for host input.
  rmm::device_async_resource_ref storage;
  /// Pinned staging pool reference for streaming scans; only set for file input.
  std::optional<rmm::host_device_async_resource_ref> staging;
};

/**
 * @brief Builds the device memory pool and, for host input, the host memory pool.
 *
 * @param[in] input_location Where the loaded input table is stored: device (default) or host.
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
 * @brief Drives one pipeline with `execute_multi_thread` when `num_threads > 1` and
 * `execute_single_thread` otherwise.
 */
inline void execute_pipeline(std::span<dbcompiler::Operator* const> pipeline,
                             SizeType num_threads,
                             rmm::cuda_stream_view stream,
                             rmm::device_async_resource_ref mr)
{
  if (num_threads > 1) {
    dbcompiler::execute_multi_thread(pipeline, num_threads, stream, mr);
  } else {
    dbcompiler::execute_single_thread(pipeline, stream, mr);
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

}  // namespace dbcompiler::queries
