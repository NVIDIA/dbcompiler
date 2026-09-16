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

#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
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
  auto const print_usage   = [&]() {
    std::cerr << "usage: " << program_name
              << " <tpch_dataset_path> [--input-location <device|host|file>]"
                 " [--num-threads <N>] [--scan-chunk-rows <N>]\n";
  };
  if (argv == nullptr || argc < 2 || argv[1] == nullptr || std::string{argv[1]}.empty()) {
    print_usage();
    return std::nullopt;
  }

  CmdArguments arguments{std::string{argv[1]}, InputLocation::device};
  for (int arg_idx = 2; arg_idx < argc; ++arg_idx) {
    std::string const arg = argv[arg_idx] != nullptr ? argv[arg_idx] : "";
    if (arg == "--input-location" && arg_idx + 1 < argc && argv[arg_idx + 1] != nullptr) {
      std::string const value = argv[++arg_idx];
      if (value == "device") {
        arguments.input_location = InputLocation::device;
      } else if (value == "host") {
        arguments.input_location = InputLocation::host;
      } else if (value == "file") {
        arguments.input_location = InputLocation::file;
      } else {
        print_usage();
        return std::nullopt;
      }
    } else if (arg == "--num-threads" && arg_idx + 1 < argc && argv[arg_idx + 1] != nullptr) {
      int const value = std::atoi(argv[++arg_idx]);
      if (value < 1) {
        print_usage();
        return std::nullopt;
      }
      arguments.num_threads = static_cast<SizeType>(value);
    } else if (arg == "--scan-chunk-rows" && arg_idx + 1 < argc && argv[arg_idx + 1] != nullptr) {
      long const value = std::atol(argv[++arg_idx]);
      if (value < 1) {
        print_usage();
        return std::nullopt;
      }
      arguments.scan_chunk_rows = static_cast<SizeType>(value);
    } else {
      print_usage();
      return std::nullopt;
    }
  }
  return arguments;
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
                                       std::vector<dbcompiler::ColumnDescriptor> descriptors,
                                       dbcompiler::SizeType column_idx)
{
  return dbcompiler::FragmentBuilder{dbcompiler::FragmentKind::row_hash}
    .set_entry_name(function_name)
    .set_columns(dbcompiler::FragmentSide::primary, std::move(descriptors))
    .add_include("<dbcompiler/nvrtc/row_hasher.cuh>")
    .bind("key", column_idx)
    .set_body("  return xxhash32(static_cast<unsigned long long>(key), 0u);")
    .render_source();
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

MemoryResources make_query_mr(InputLocation input_location)
{
  // Force CUDA context creation before sizing the device pool (cudaMemGetInfo) and before any host
  // registration.
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));

  std::size_t const pool_bytes = device_memory_pool_size();
  std::unique_ptr<rmm::mr::cuda_memory_resource> device_mr;
  std::unique_ptr<rmm::mr::device_memory_resource> device_pool;
  if (input_location == InputLocation::file) {
    device_mr   = std::make_unique<rmm::mr::cuda_memory_resource>();
    device_pool = std::make_unique<rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>>(
      device_mr.get(), pool_bytes, pool_bytes);
  } else {
    device_pool = std::make_unique<CappedCudaAsyncMemoryResource>(pool_bytes);
  }

  rmm::mr::set_current_device_resource_ref(*device_pool);
  rmm::device_async_resource_ref const scratch{*device_pool};

  // Host input storage is opt-in: only build the pool when host is requested.
  // With initial == maximum, the pool reserves its whole arena once.
  std::unique_ptr<THPHostMemoryResource> host_mr;
  std::unique_ptr<rmm::mr::pool_memory_resource<THPHostMemoryResource>> host_pool;
  rmm::device_async_resource_ref storage = scratch;
  if (input_location == InputLocation::host) {
    host_mr                          = std::make_unique<THPHostMemoryResource>();
    std::size_t const host_pool_size = host_memory_pool_size(host_mr->huge_page_size());
    host_pool = std::make_unique<rmm::mr::pool_memory_resource<THPHostMemoryResource>>(
      host_mr.get(), host_pool_size, host_pool_size);
    storage = rmm::device_async_resource_ref{*host_pool};
  }

  // Pinned staging for file scans. The pool grows on demand past the initial 8 GiB. When the
  // I/O cache is enabled its pool is also served as the staging resource, so the process keeps a
  // single pinned host-memory pool.
  constexpr std::size_t pinned_staging_pool_bytes = std::size_t{8} << 30;
  std::unique_ptr<rmm::mr::pinned_host_memory_resource> pinned_mr;
  std::unique_ptr<rmm::mr::pool_memory_resource<rmm::mr::pinned_host_memory_resource>> pinned_pool;
  std::optional<rmm::host_device_async_resource_ref> staging;
  if (input_location == InputLocation::file) {
    if (dbcompiler::io::IOCache* const io_cache = dbcompiler::io::io_cache()) {
      staging.emplace(io_cache->pinned_resource());
    } else {
      pinned_mr = std::make_unique<rmm::mr::pinned_host_memory_resource>();
      pinned_pool =
        std::make_unique<rmm::mr::pool_memory_resource<rmm::mr::pinned_host_memory_resource>>(
          pinned_mr.get(), pinned_staging_pool_bytes);
      staging.emplace(*pinned_pool);
    }
  }

  return MemoryResources{std::move(device_mr),
                         std::move(device_pool),
                         std::move(host_mr),
                         std::move(host_pool),
                         std::move(pinned_mr),
                         std::move(pinned_pool),
                         scratch,
                         storage,
                         staging};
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
