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

#include <dbcompiler/table/table.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cudf {
class table;
}  // namespace cudf

namespace dbcompiler::queries {

struct CmdArguments {
  std::string dataset_path;
};

/**
 * @brief Parses query executable arguments.
 *
 * Prints a short usage line to stderr and returns `std::nullopt` if the argument is missing.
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
 * @brief Returns 90% of the current device's total memory, rounded up to 256 bytes.
 *
 * @return Pool size in bytes.
 */
[[nodiscard]] std::size_t device_memory_pool_size();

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
 * @brief Runs a query multiple times and returns each run's wall-clock duration.
 *
 * `run` must perform one complete execution: construct the operators, drive the pipeline(s), and
 * retrieve the result, and must synchronize the stream before returning so the measured time
 * includes the device work. Build a fresh set of operators inside `run` on every call.
 *
 * @param[in] num_runs Number of timed runs.
 * @param[in] run      Callable invoked once per run.
 *
 * @return One elapsed time in milliseconds per run, in run order.
 */
template <typename Fn>
[[nodiscard]] std::vector<double> time_runs(int num_runs, Fn&& run)
{
  std::vector<double> samples_ms;
  samples_ms.reserve(static_cast<std::size_t>(num_runs > 0 ? num_runs : 0));
  for (int run_idx = 0; run_idx < num_runs; ++run_idx) {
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
