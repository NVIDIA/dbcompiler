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

#include "helper.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler::queries {

std::optional<CmdArguments> parse_cmd_arguments(int argc, char** argv)
{
  char const* program_name = argv != nullptr && argc > 0 && argv[0] != nullptr ? argv[0] : "query";
  if (argv == nullptr || argc != 2 || argv[1] == nullptr || std::string{argv[1]}.empty()) {
    std::cerr << "usage: " << program_name << " <tpch_dataset_path>\n";
    return std::nullopt;
  }
  return CmdArguments{std::string{argv[1]}};
}

std::string tpch_table_path(std::string const& dataset_path, std::string const& table_file_name)
{
  DBCOMPILER_EXPECTS(!dataset_path.empty(), "tpch_table_path: dataset path must not be empty");
  DBCOMPILER_EXPECTS(!table_file_name.empty(),
                     "tpch_table_path: table file name must not be empty");
  if (dataset_path.back() == '/') { return dataset_path + table_file_name; }
  return dataset_path + "/" + table_file_name;
}

std::string make_int64_join_hasher_src(std::string const& function_name,
                                       unsigned int column_idx,
                                       bool resolve_pos_list)
{
  std::string const column = std::to_string(column_idx);
  std::string src          = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int )" +
                             function_name + R"((void const* const* columns,
                                                 unsigned int row_idx) {
)";
  if (resolve_pos_list) {
    src += "  unsigned int const* pos    = column_pos_list(columns, " + column + ");\n";
    src += "  unsigned int const key_row = pos ? pos[row_idx] : row_idx;\n";
  }
  src += "  auto const* keys = static_cast<unsigned long long const*>(column_data(columns, " +
         column + "));\n";
  src += "  return xxhash32(keys[";
  src += resolve_pos_list ? "key_row" : "row_idx";
  src += "], 0u);\n}\n";
  return src;
}

std::size_t device_memory_pool_size()
{
  std::size_t free_bytes  = 0;
  std::size_t total_bytes = 0;
  DBCOMPILER_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));

  constexpr std::size_t pool_memory_alignment = 256;
  std::size_t const pool_size                 = dbcompiler::divide_round_up(total_bytes * 9, 10);
  return dbcompiler::divide_round_up(pool_size, pool_memory_alignment) * pool_memory_alignment;
}

void write_cudf_table_to_parquet(std::unique_ptr<cudf::table> table,
                                 std::string const& path,
                                 std::vector<std::string> const& column_names,
                                 rmm::cuda_stream_view stream)
{
  DBCOMPILER_EXPECTS(table != nullptr, "write_cudf_table_to_parquet: table must not be null");
  DBCOMPILER_EXPECTS(
    column_names.size() == static_cast<std::size_t>(table->num_columns()),
    "write_cudf_table_to_parquet: column_names size must match the table column count");

  cudf::table_view const table_view = table->view();
  cudf::io::table_input_metadata input_metadata{table_view};
  for (std::size_t column_idx = 0; column_idx < column_names.size(); ++column_idx) {
    input_metadata.column_metadata[column_idx].set_name(column_names[column_idx]);
  }

  auto options = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path}, table_view)
                   .metadata(std::move(input_metadata))
                   .build();
  cudf::io::write_parquet(options, stream);
}

void write_table_to_parquet(std::unique_ptr<Table> table,
                            std::string const& path,
                            std::vector<std::string> const& column_names,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr,
                            std::optional<SizeType> limit)
{
  DBCOMPILER_EXPECTS(table != nullptr, "write_table_to_parquet: table must not be null");
  DBCOMPILER_EXPECTS(column_names.size() == static_cast<std::size_t>(table->num_columns()),
                     "write_table_to_parquet: column_names size must match the table column count");

  auto cudf_table = to_cudf(std::move(table), stream, mr);

  // Optional LIMIT: keep the first `limit` rows. The caller is expected to have ordered the table.
  if (limit.has_value()) {
    auto const limit_rows = static_cast<cudf::size_type>(*limit);
    if (limit_rows < cudf_table->num_rows()) {
      cudf::table_view const top = cudf::slice(cudf_table->view(), {0, limit_rows}).front();
      cudf_table                 = std::make_unique<cudf::table>(top, stream, mr);
    }
  }

  write_cudf_table_to_parquet(std::move(cudf_table), path, column_names, stream);
}

void report_run_timings(double jit_ms, std::vector<double> const& exec_ms)
{
  DBCOMPILER_EXPECTS(!exec_ms.empty(), "report_run_timings: exec_ms must not be empty");

  std::cout << "jit_ms=" << jit_ms << "\n";
  std::cout << "exec_ms=";
  for (std::size_t run_idx = 0; run_idx < exec_ms.size(); ++run_idx) {
    std::cout << (run_idx == 0 ? "" : ",") << exec_ms[run_idx];
  }
  std::cout << "\n";
  std::cout << "exec_ms_min=" << *std::min_element(exec_ms.begin(), exec_ms.end()) << "\n";
}

}  // namespace dbcompiler::queries
