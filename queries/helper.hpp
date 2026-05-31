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
 *
 * @throw LogicError if `table` is null or `column_names` does not match the table width.
 */
void write_table_to_parquet(std::unique_ptr<Table> table,
                            std::string const& path,
                            std::vector<std::string> const& column_names,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr);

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

}  // namespace dbcompiler::queries
