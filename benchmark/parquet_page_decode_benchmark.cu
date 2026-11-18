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
Vanilla Parquet page decode microbenchmark.

Reads the first row groups of a TPC-H lineitem file (one by default), encodes their columns on the
host into the page layouts of the vanilla Parquet profile (see parquet_page_decode.hpp) with the
reference encoders, copies the page bodies to the GPU, and times the GPU page decoders on them:

  - DELTA_BINARY_PACKED for the key and price columns,
  - bit-packed RLE_DICTIONARY codes for the low-cardinality columns,
  - DELTA_LENGTH_BYTE_ARRAY for l_comment, including the conversion to dbcompiler strings.

Snappy is not involved: every page body is decoded from an uncompressed device copy. Each column is
timed for every rows-per-page value given on the command line. The "output" rate counts the decoded
bytes written, and the "in+out" rate adds the encoded bytes read, which together are the least
memory traffic a decoder can cause.

Each row group is cut into pages on its own, as a writer does, so its last page holds the rows left
over. The pages of all row groups are then decoded in one launch. One row group of SF100 lineitem
is small enough that some columns stay in the L2 cache between timed runs, so their times reflect
cache rather than device memory bandwidth. Several row groups avoid that, and show how the decoders
behave when one launch covers many pages. The dictionary codes of all row groups share one
dictionary, which for these low-cardinality columns has the same entries as each row group's own.

Usage: parquet_page_decode_benchmark <lineitem.parquet> [--row-groups N] [rows_per_page ...]
*/

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/parquet_page_decode.hpp>
#include <dbcompiler/io/parquet_page_encode.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using dbcompiler::SizeType;
using dbcompiler::io::ParquetDecodeStatus;
using dbcompiler::io::ParquetPageDescriptor;

constexpr int warmup_iterations = 3;
constexpr int timed_iterations  = 20;
constexpr double mib            = 1024.0 * 1024.0;

struct HostPage {
  std::vector<std::uint8_t> body;
  std::int64_t first_row  = 0;
  std::int32_t num_values = 0;
  std::int64_t first_char = 0;
  std::int64_t num_chars  = 0;
};

/// Page bodies back to back in one device buffer, as in the device copy of a column chunk, with
/// the device descriptors that point at them.
class DevicePages {
 public:
  DevicePages(std::vector<HostPage> const& pages,
              cuda::stream_ref stream,
              rmm::device_async_resource_ref mr)
  {
    std::vector<std::uint8_t> bytes;
    std::vector<std::size_t> body_offsets;
    for (HostPage const& page : pages) {
      body_offsets.push_back(bytes.size());
      bytes.insert(bytes.end(), page.body.begin(), page.body.end());
    }
    encoded_bytes_   = bytes.size();
    bytes_           = std::make_unique<rmm::device_buffer>(bytes.data(), bytes.size(), stream, mr);
    auto const* base = static_cast<std::uint8_t const*>(bytes_->data());
    std::vector<ParquetPageDescriptor> descriptors;
    for (std::size_t page_idx = 0; page_idx < pages.size(); ++page_idx) {
      HostPage const& page = pages[page_idx];
      descriptors.push_back({base + body_offsets[page_idx],
                             static_cast<std::int64_t>(page.body.size()),
                             page.first_row,
                             page.first_char,
                             page.num_chars,
                             page.num_values});
    }
    num_pages_   = static_cast<std::int32_t>(descriptors.size());
    descriptors_ = std::make_unique<rmm::device_buffer>(
      descriptors.data(), descriptors.size() * sizeof(ParquetPageDescriptor), stream, mr);
    stream.sync();
  }

  [[nodiscard]] ParquetPageDescriptor const* data() const
  { return static_cast<ParquetPageDescriptor const*>(descriptors_->data()); }
  [[nodiscard]] std::int32_t size() const { return num_pages_; }
  [[nodiscard]] std::size_t encoded_bytes() const { return encoded_bytes_; }

 private:
  std::unique_ptr<rmm::device_buffer> bytes_;
  std::unique_ptr<rmm::device_buffer> descriptors_;
  std::int32_t num_pages_    = 0;
  std::size_t encoded_bytes_ = 0;
};

std::int64_t profile_block_size(std::int64_t rows_per_page)
{ return dbcompiler::align_up(rows_per_page, 128); }

/// The rows of one page, counted across all row groups.
struct PageRows {
  std::int64_t first_row  = 0;
  std::int64_t num_values = 0;
};

/// Cuts each row group into pages of `rows_per_page` rows, so that a row group's last page holds
/// the rows left over and no page spans two row groups.
std::vector<PageRows> page_rows(std::vector<std::int64_t> const& row_group_rows,
                                std::int64_t rows_per_page)
{
  std::vector<PageRows> pages;
  std::int64_t row_group_begin = 0;
  for (std::int64_t const num_rows : row_group_rows) {
    for (std::int64_t page_begin = 0; page_begin < num_rows; page_begin += rows_per_page) {
      pages.push_back(
        {row_group_begin + page_begin, std::min(rows_per_page, num_rows - page_begin)});
    }
    row_group_begin += num_rows;
  }
  return pages;
}

template <typename Value>
std::vector<HostPage> make_delta_pages(std::vector<Value> const& values,
                                       std::vector<std::int64_t> const& row_group_rows,
                                       std::int64_t rows_per_page)
{
  std::vector<HostPage> pages;
  for (PageRows const rows : page_rows(row_group_rows, rows_per_page)) {
    HostPage page;
    page.body = dbcompiler::io::encode_delta_binary_packed(
      std::span<Value const>{values.data() + rows.first_row,
                             static_cast<std::size_t>(rows.num_values)},
      profile_block_size(rows_per_page));
    page.first_row  = rows.first_row;
    page.num_values = static_cast<std::int32_t>(rows.num_values);
    pages.push_back(std::move(page));
  }
  return pages;
}

std::vector<HostPage> make_code_pages(std::vector<std::uint32_t> const& codes,
                                      std::vector<std::int64_t> const& row_group_rows,
                                      std::int64_t rows_per_page,
                                      int bit_width)
{
  std::vector<HostPage> pages;
  for (PageRows const rows : page_rows(row_group_rows, rows_per_page)) {
    HostPage page;
    page.body = dbcompiler::io::encode_bitpacked_dictionary_codes(
      std::span<std::uint32_t const>{codes.data() + rows.first_row,
                                     static_cast<std::size_t>(rows.num_values)},
      bit_width);
    page.first_row  = rows.first_row;
    page.num_values = static_cast<std::int32_t>(rows.num_values);
    pages.push_back(std::move(page));
  }
  return pages;
}

std::vector<HostPage> make_delta_length_pages(std::vector<std::string_view> const& strings,
                                              std::vector<std::int64_t> const& row_group_rows,
                                              std::int64_t rows_per_page)
{
  std::vector<HostPage> pages;
  std::int64_t first_char = 0;
  for (PageRows const rows : page_rows(row_group_rows, rows_per_page)) {
    std::span<std::string_view const> const page_strings{strings.data() + rows.first_row,
                                                         static_cast<std::size_t>(rows.num_values)};
    HostPage page;
    page.body = dbcompiler::io::encode_delta_length_byte_array(page_strings,
                                                               profile_block_size(rows_per_page));
    page.first_row  = rows.first_row;
    page.num_values = static_cast<std::int32_t>(rows.num_values);
    page.first_char = first_char;
    for (std::string_view const string : page_strings) {
      page.num_chars += static_cast<std::int64_t>(string.size());
    }
    first_char += page.num_chars;
    pages.push_back(std::move(page));
  }
  return pages;
}

/// Mean milliseconds per call of `run`, timed with events on `stream`.
double time_on_stream(std::function<void()> const& run, cuda::stream_ref stream)
{
  for (int iteration = 0; iteration < warmup_iterations; ++iteration) {
    run();
  }
  cudaEvent_t start;
  cudaEvent_t stop;
  DBCOMPILER_CUDA_TRY(cudaEventCreate(&start));
  DBCOMPILER_CUDA_TRY(cudaEventCreate(&stop));
  DBCOMPILER_CUDA_TRY(cudaEventRecord(start, stream.get()));
  for (int iteration = 0; iteration < timed_iterations; ++iteration) {
    run();
  }
  DBCOMPILER_CUDA_TRY(cudaEventRecord(stop, stream.get()));
  DBCOMPILER_CUDA_TRY(cudaEventSynchronize(stop));
  float elapsed_ms = 0;
  DBCOMPILER_CUDA_TRY(cudaEventElapsedTime(&elapsed_ms, start, stop));
  DBCOMPILER_CUDA_TRY(cudaEventDestroy(start));
  DBCOMPILER_CUDA_TRY(cudaEventDestroy(stop));
  return elapsed_ms / timed_iterations;
}

/// Mean wall milliseconds per call of `run`, for calls that wait for the device themselves.
double time_with_host_waits(std::function<void()> const& run, cuda::stream_ref stream)
{
  for (int iteration = 0; iteration < warmup_iterations; ++iteration) {
    run();
  }
  stream.sync();
  auto const start = std::chrono::steady_clock::now();
  for (int iteration = 0; iteration < timed_iterations; ++iteration) {
    run();
  }
  stream.sync();
  std::chrono::duration<double, std::milli> const elapsed =
    std::chrono::steady_clock::now() - start;
  return elapsed.count() / timed_iterations;
}

void print_header(char const* title)
{
  std::printf("\n%s\n", title);
  std::printf("%-18s %9s %7s %10s %9s %9s %10s %10s\n",
              "column",
              "rows/page",
              "pages",
              "encoded",
              "bits/val",
              "decode",
              "output",
              "in+out");
  std::printf(
    "%-18s %9s %7s %10s %9s %9s %10s %10s\n", "", "", "", "MiB", "", "ms", "GB/s", "GB/s");
}

void print_row(std::string const& column,
               std::int64_t rows_per_page,
               DevicePages const& pages,
               std::int64_t num_rows,
               std::size_t output_bytes,
               double decode_ms)
{
  double const encoded = static_cast<double>(pages.encoded_bytes());
  std::printf("%-18s %9lld %7d %10.1f %9.2f %9.3f %10.1f %10.1f\n",
              column.c_str(),
              static_cast<long long>(rows_per_page),
              pages.size(),
              encoded / mib,
              8.0 * encoded / static_cast<double>(num_rows),
              decode_ms,
              static_cast<double>(output_bytes) / decode_ms / 1e6,
              (encoded + static_cast<double>(output_bytes)) / decode_ms / 1e6);
}

template <typename Value>
std::vector<Value> copy_fixed_width(cudf::column_view const& column, cuda::stream_ref stream)
{
  std::vector<Value> host(column.size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                      column.head<Value>() + column.offset(),
                                      host.size() * sizeof(Value),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();
  return host;
}

std::vector<std::int64_t> copy_int64_or_decimal(cudf::column_view const& column,
                                                cuda::stream_ref stream)
{
  if (column.type().id() == cudf::type_id::DECIMAL128) {
    // Prices fit in 64 bits, the low word of each little-endian 128-bit value.
    std::vector<std::int64_t> words(2 * static_cast<std::size_t>(column.size()));
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(words.data(),
                                        column.head<std::int64_t>() + 2 * column.offset(),
                                        words.size() * sizeof(std::int64_t),
                                        cudaMemcpyDeviceToHost,
                                        stream.get()));
    stream.sync();
    std::vector<std::int64_t> values(column.size());
    for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
      values[row_idx] = words[2 * row_idx];
    }
    return values;
  }
  return copy_fixed_width<std::int64_t>(column, stream);
}

/// Host copy of a strings column: all characters back to back, and one view per row into them.
struct HostStrings {
  std::vector<char> chars;
  std::vector<std::string_view> views;
};

HostStrings copy_strings(cudf::column_view const& column, cuda::stream_ref stream)
{
  cudf::strings_column_view const strings{column};
  cudf::column_view const offsets_view = strings.offsets();
  std::size_t const num_rows           = static_cast<std::size_t>(column.size());
  std::vector<std::int64_t> offsets(num_rows + 1);
  if (offsets_view.type().id() == cudf::type_id::INT64) {
    offsets = copy_fixed_width<std::int64_t>(offsets_view, stream);
  } else {
    std::vector<std::int32_t> const offsets32 =
      copy_fixed_width<std::int32_t>(offsets_view, stream);
    std::copy(offsets32.begin(), offsets32.end(), offsets.begin());
  }
  HostStrings host;
  host.chars.resize(offsets.back() - offsets.front());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host.chars.data(),
                                      strings.chars_begin(stream) + offsets.front(),
                                      host.chars.size(),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();
  for (std::size_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    host.views.emplace_back(host.chars.data() + offsets[row_idx] - offsets.front(),
                            offsets[row_idx + 1] - offsets[row_idx]);
  }
  return host;
}

/// Mean wall milliseconds of converting `strings` to a dbcompiler string column, from offsets and
/// characters already on the device.
template <typename OffsetType>
double time_string_conversion(HostStrings const& strings,
                              cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr)
{
  std::size_t const num_rows = strings.views.size();
  std::vector<OffsetType> offsets(num_rows + 1, 0);
  for (std::size_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    offsets[row_idx + 1] =
      offsets[row_idx] + static_cast<OffsetType>(strings.views[row_idx].size());
  }
  rmm::device_buffer const device_offsets(
    offsets.data(), offsets.size() * sizeof(OffsetType), stream, mr);
  rmm::device_buffer const device_chars(strings.chars.data(), strings.chars.size(), stream, mr);
  return time_with_host_waits(
    [&] {
      dbcompiler::ColumnContents const contents =
        dbcompiler::convert_offsets_to_string_column<OffsetType>(
          static_cast<OffsetType const*>(device_offsets.data()),
          static_cast<char const*>(device_chars.data()),
          static_cast<SizeType>(num_rows),
          stream,
          mr);
    },
    stream);
}

/// Dictionary codes in first-appearance order, with the bit width the profile would write.
struct DictionaryCodes {
  std::vector<std::uint32_t> codes;
  std::int32_t dictionary_size = 0;
  int bit_width                = 0;
};

template <typename Key>
DictionaryCodes dictionary_encode(std::vector<Key> const& values)
{
  std::unordered_map<Key, std::uint32_t> code_of;
  DictionaryCodes result;
  result.codes.reserve(values.size());
  for (Key const& value : values) {
    auto const [entry, inserted] =
      code_of.try_emplace(value, static_cast<std::uint32_t>(code_of.size()));
    result.codes.push_back(entry->second);
  }
  result.dictionary_size = static_cast<std::int32_t>(code_of.size());
  result.bit_width =
    static_cast<int>(std::bit_width(static_cast<std::uint32_t>(code_of.size() - 1)));
  return result;
}

}  // namespace

int main(int argc, char** argv)
{
  std::string path;
  int num_row_groups = 1;
  std::vector<std::int64_t> rows_per_page_sweep;
  bool is_usage_valid = true;
  for (int arg_idx = 1; arg_idx < argc; ++arg_idx) {
    std::string_view const arg = argv[arg_idx];
    if (arg == "--row-groups") {
      is_usage_valid = is_usage_valid && arg_idx + 1 < argc;
      num_row_groups = is_usage_valid ? std::atoi(argv[++arg_idx]) : 0;
    } else if (path.empty()) {
      path = arg;
    } else {
      rows_per_page_sweep.push_back(std::atoll(argv[arg_idx]));
    }
  }
  is_usage_valid = is_usage_valid && !path.empty() && num_row_groups >= 1 &&
                   std::all_of(rows_per_page_sweep.begin(),
                               rows_per_page_sweep.end(),
                               [](std::int64_t rows_per_page) { return rows_per_page > 0; });
  if (!is_usage_valid) {
    std::fprintf(
      stderr, "usage: %s <lineitem.parquet> [--row-groups N] [rows_per_page ...]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (rows_per_page_sweep.empty()) { rows_per_page_sweep = {8192, 16384, 32768, 65536}; }

  cudf::io::parquet_metadata const metadata =
    cudf::io::read_parquet_metadata(cudf::io::source_info{path});
  if (num_row_groups > metadata.num_rowgroups()) {
    std::fprintf(stderr,
                 "%s has %d row groups, fewer than the %d requested\n",
                 path.c_str(),
                 metadata.num_rowgroups(),
                 num_row_groups);
    return EXIT_FAILURE;
  }
  std::vector<cudf::size_type> row_group_indices;
  std::vector<std::int64_t> row_group_rows;
  for (int row_group_idx = 0; row_group_idx < num_row_groups; ++row_group_idx) {
    row_group_indices.push_back(row_group_idx);
    row_group_rows.push_back(metadata.rowgroup_metadata()[row_group_idx].at("num_rows"));
  }

  cuda::stream_ref const stream{cudaStream_t{nullptr}};
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  // A pool, as queries use, so that the timings do not include cudaMalloc and cudaFree. cuDF reads
  // the input through the current device resource, so the pool serves it too.
  dbcompiler::CudaAsyncMemoryResource pool{dbcompiler::percent_of_total_device_memory(50)};
  rmm::device_async_resource_ref const mr{pool};
  rmm::mr::set_current_device_resource(pool);

  std::vector<std::string> const column_names = {"l_orderkey",
                                                 "l_partkey",
                                                 "l_suppkey",
                                                 "l_linenumber",
                                                 "l_quantity",
                                                 "l_extendedprice",
                                                 "l_discount",
                                                 "l_returnflag",
                                                 "l_shipdate",
                                                 "l_shipinstruct",
                                                 "l_shipmode",
                                                 "l_comment"};
  auto options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{path})
                   .column_names(column_names)
                   .row_groups({row_group_indices})
                   .build();
  std::unique_ptr<cudf::table> const table = cudf::io::read_parquet(options).tbl;
  auto column                              = [&](std::string const& name) {
    std::size_t const column_idx =
      std::find(column_names.begin(), column_names.end(), name) - column_names.begin();
    return table->view().column(static_cast<cudf::size_type>(column_idx));
  };
  std::int64_t const num_rows = table->num_rows();
  DBCOMPILER_EXPECTS(
    num_rows == std::accumulate(row_group_rows.begin(), row_group_rows.end(), std::int64_t{0}),
    "row group sizes in the footer do not add up to the rows read");

  int device_idx = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device_idx));
  cudaDeviceProp properties{};
  DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&properties, device_idx));
  std::printf("%s, first %d of %d row groups of %s: %lld rows\n",
              properties.name,
              num_row_groups,
              metadata.num_rowgroups(),
              path.c_str(),
              static_cast<long long>(num_rows));

  // --- DELTA_BINARY_PACKED ---
  print_header("DELTA_BINARY_PACKED (int64)");
  for (std::string const name : {"l_orderkey", "l_partkey", "l_suppkey", "l_extendedprice"}) {
    std::vector<std::int64_t> const values = copy_int64_or_decimal(column(name), stream);
    std::size_t const output_bytes         = values.size() * sizeof(std::int64_t);
    rmm::device_buffer output(output_bytes, stream, mr);
    for (std::int64_t const rows_per_page : rows_per_page_sweep) {
      DevicePages const pages(make_delta_pages(values, row_group_rows, rows_per_page), stream, mr);
      ParquetDecodeStatus status(stream, mr);
      double const decode_ms = time_on_stream(
        [&] {
          dbcompiler::io::decode_delta_binary_packed_pages(
            pages.data(), pages.size(), static_cast<std::int64_t*>(output.data()), status, stream);
        },
        stream);
      status.throw_if_failed(stream);
      print_row(name, rows_per_page, pages, num_rows, output_bytes, decode_ms);
    }
  }

  // --- RLE_DICTIONARY codes ---
  print_header("RLE_DICTIONARY codes (one bit-packed run per page)");
  std::vector<std::pair<std::string, DictionaryCodes>> code_columns;
  code_columns.emplace_back(
    "l_linenumber",
    dictionary_encode(copy_fixed_width<std::int32_t>(column("l_linenumber"), stream)));
  code_columns.emplace_back("l_quantity",
                            dictionary_encode(copy_int64_or_decimal(column("l_quantity"), stream)));
  code_columns.emplace_back("l_discount",
                            dictionary_encode(copy_int64_or_decimal(column("l_discount"), stream)));
  code_columns.emplace_back(
    "l_shipdate", dictionary_encode(copy_fixed_width<std::int32_t>(column("l_shipdate"), stream)));
  for (std::string const name : {"l_returnflag", "l_shipinstruct", "l_shipmode"}) {
    HostStrings const strings = copy_strings(column(name), stream);
    code_columns.emplace_back(name, dictionary_encode(strings.views));
  }
  {
    std::size_t const output_bytes = num_rows * sizeof(SizeType);
    rmm::device_buffer output(output_bytes, stream, mr);
    for (auto const& [name, encoded] : code_columns) {
      for (std::int64_t const rows_per_page : rows_per_page_sweep) {
        DevicePages const pages(
          make_code_pages(encoded.codes, row_group_rows, rows_per_page, encoded.bit_width),
          stream,
          mr);
        ParquetDecodeStatus status(stream, mr);
        double const decode_ms = time_on_stream(
          [&] {
            dbcompiler::io::decode_dictionary_code_pages(pages.data(),
                                                         pages.size(),
                                                         static_cast<std::int32_t>(rows_per_page),
                                                         encoded.dictionary_size,
                                                         static_cast<SizeType*>(output.data()),
                                                         status,
                                                         stream);
          },
          stream);
        status.throw_if_failed(stream);
        print_row(name, rows_per_page, pages, num_rows, output_bytes, decode_ms);
      }
    }
  }

  // --- DELTA_LENGTH_BYTE_ARRAY ---
  print_header(
    "DELTA_LENGTH_BYTE_ARRAY l_comment (decode = page kernel + conversion to dbcompiler strings)");
  {
    HostStrings const comments   = copy_strings(column("l_comment"), stream);
    std::int64_t const num_chars = static_cast<std::int64_t>(comments.chars.size());
    // The output of the page kernel is the offsets and characters, before the conversion. The
    // offsets take 32 bits when the characters allow it, and 64 bits otherwise.
    bool const has_large_offsets = num_chars > std::numeric_limits<std::int32_t>::max();
    std::size_t const offset_bytes =
      has_large_offsets ? sizeof(std::int64_t) : sizeof(std::int32_t);
    std::size_t const kernel_output_bytes = (num_rows + 1) * offset_bytes + num_chars;
    for (std::int64_t const rows_per_page : rows_per_page_sweep) {
      DevicePages const pages(
        make_delta_length_pages(comments.views, row_group_rows, rows_per_page), stream, mr);
      ParquetDecodeStatus status(stream, mr);
      double const decode_ms = time_with_host_waits(
        [&] {
          dbcompiler::ColumnContents const contents =
            dbcompiler::io::decode_delta_length_byte_array_column(pages.data(),
                                                                  pages.size(),
                                                                  static_cast<SizeType>(num_rows),
                                                                  num_chars,
                                                                  status,
                                                                  stream,
                                                                  mr);
        },
        stream);
      print_row("l_comment", rows_per_page, pages, num_rows, kernel_output_bytes, decode_ms);
    }
    double const convert_ms = has_large_offsets
                                ? time_string_conversion<std::int64_t>(comments, stream, mr)
                                : time_string_conversion<std::int32_t>(comments, stream, mr);
    std::printf("%-18s conversion alone: %.3f ms\n", "l_comment", convert_ms);
  }

  return EXIT_SUCCESS;
}
