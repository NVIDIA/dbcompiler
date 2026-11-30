/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/detail/thrift_compact.hpp>
#include <dbcompiler/io/parquet_page_encode.hpp>
#include <dbcompiler/io/vanilla_parquet.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <parquet_types.h>  // generated from thrift/parquet.thrift into the build directory
#include <snappy.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace dbcompiler::io {

namespace {

using Bytes = std::vector<std::uint8_t>;

template <typename Value>
constexpr bool is_string_value = std::is_same_v<Value, std::string_view>;

/// The cardinality test allows a dictionary when at most one row in this many is distinct.
constexpr std::int64_t rows_per_distinct_value = 10;

// Runs `task(task_idx)` for every index below `num_tasks`, on up to one thread per host core. The
// first exception a task throws stops the remaining tasks and is rethrown once all threads finish.
template <typename Task>
void parallel_for(std::int64_t num_tasks, Task const& task)
{
  std::int64_t const num_threads =
    std::min<std::int64_t>(num_tasks, std::max(1u, std::thread::hardware_concurrency()));
  std::atomic<std::int64_t> next_task_idx{0};
  std::exception_ptr first_error;
  std::mutex error_mutex;
  auto const run_tasks = [&] {
    for (std::int64_t task_idx = next_task_idx++; task_idx < num_tasks;
         task_idx              = next_task_idx++) {
      try {
        task(task_idx);
      } catch (...) {
        std::lock_guard const lock(error_mutex);
        if (!first_error) { first_error = std::current_exception(); }
        next_task_idx = num_tasks;
      }
    }
  };
  {
    std::vector<std::jthread> helpers;
    for (std::int64_t thread_idx = 1; thread_idx < num_threads; ++thread_idx) {
      helpers.emplace_back(run_tasks);
    }
    run_tasks();
  }
  if (first_error) { std::rethrow_exception(first_error); }
}

// Pages are described by their boundaries: the first row of every page, followed by the row count
// of the chunk, so page `page_idx` holds rows `boundaries[page_idx]` up to
// `boundaries[page_idx + 1]`.
using PageBoundaries = std::vector<std::int64_t>;

// Boundaries of pages that each hold `rows_per_page` rows except the last.
PageBoundaries fixed_page_boundaries(std::int64_t num_rows, std::int64_t rows_per_page)
{
  PageBoundaries boundaries;
  for (std::int64_t first_row = 0; first_row < num_rows; first_row += rows_per_page) {
    boundaries.push_back(first_row);
  }
  boundaries.push_back(num_rows);
  return boundaries;
}

// Boundaries of string pages filled in row order. A page ends when it holds `rows_per_page` rows or
// when its next string would take its characters past `max_page_bytes`. A string longer than the
// limit therefore gets a page of its own, which is the only way a page can exceed the limit.
PageBoundaries string_page_boundaries(std::span<std::string_view const> strings,
                                      VanillaParquetOptions const& options)
{
  auto const num_rows = static_cast<std::int64_t>(strings.size());
  PageBoundaries boundaries{0};
  std::int64_t page_chars = 0;
  for (std::int64_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    auto const length            = static_cast<std::int64_t>(strings[row_idx].size());
    std::int64_t const page_rows = row_idx - boundaries.back();
    if (page_rows == options.rows_per_page ||
        (page_rows > 0 && page_chars + length > options.max_page_bytes)) {
      boundaries.push_back(row_idx);
      page_chars = 0;
    }
    page_chars += length;
  }
  boundaries.push_back(num_rows);
  return boundaries;
}

std::int64_t num_pages(PageBoundaries const& boundaries)
{ return static_cast<std::int64_t>(boundaries.size()) - 1; }

template <typename Value>
std::span<Value const> page_values(std::span<Value const> values,
                                   PageBoundaries const& boundaries,
                                   std::int64_t page_idx)
{
  auto const first_row = static_cast<std::size_t>(boundaries[page_idx]);
  auto const end_row   = static_cast<std::size_t>(boundaries[page_idx + 1]);
  return values.subspan(first_row, end_row - first_row);
}

std::int64_t count_chars(std::span<std::string_view const> strings)
{
  std::int64_t num_chars = 0;
  for (std::string_view const string : strings) {
    num_chars += static_cast<std::int64_t>(string.size());
  }
  return num_chars;
}

// Wraps encoded values as a raw page. The character count only applies to strings.
template <typename Value>
VanillaParquetPage make_page(Bytes encoded, std::span<Value const> values)
{
  VanillaParquetPage page;
  page.encoded_bytes = static_cast<std::int64_t>(encoded.size());
  page.body          = std::move(encoded);
  page.num_values    = static_cast<std::int32_t>(values.size());
  if constexpr (is_string_value<Value>) { page.num_chars = count_chars(values); }
  return page;
}

// One delta block covers every difference of a page. The block size must be a multiple of 128, so
// a full page of 32,768 values, with 32,767 differences, gets a block of 32,768.
std::int64_t delta_block_size(std::size_t num_values)
{ return align_up(std::max<std::int64_t>(static_cast<std::int64_t>(num_values) - 1, 1), 128); }

template <typename Value>
Bytes encode_value_page(std::span<Value const> values)
{
  if constexpr (is_string_value<Value>) {
    return encode_delta_length_byte_array(values, delta_block_size(values.size()));
  } else {
    return encode_delta_binary_packed(values, delta_block_size(values.size()));
  }
}

template <typename Value>
Bytes encode_dictionary_page(std::span<Value const> dictionary)
{
  if constexpr (is_string_value<Value>) {
    return encode_plain_byte_array(dictionary);
  } else {
    return encode_plain_integers(dictionary);
  }
}

template <typename Value>
std::string plain_statistic(Value value)
{
  if constexpr (is_string_value<Value>) {
    return std::string{value};
  } else {
    std::string bytes(sizeof(Value), '\0');
    std::memcpy(bytes.data(), &value, sizeof(Value));
    return bytes;
  }
}

std::int64_t total_encoded_bytes(VanillaParquetChunk const& chunk)
{
  std::int64_t total = chunk.dictionary_page.has_value() ? chunk.dictionary_page->encoded_bytes : 0;
  for (VanillaParquetPage const& page : chunk.data_pages) {
    total += page.encoded_bytes;
  }
  return total;
}

// Encodes a chunk without a dictionary and records its value range.
template <typename Value>
VanillaParquetChunk encode_without_dictionary(std::span<Value const> values,
                                              VanillaParquetOptions const& options)
{
  VanillaParquetChunk chunk;
  chunk.encoding = is_string_value<Value> ? VanillaChunkEncoding::delta_length_byte_array
                                          : VanillaChunkEncoding::delta_binary_packed;
  PageBoundaries boundaries;
  if constexpr (is_string_value<Value>) {
    boundaries = string_page_boundaries(values, options);
  } else {
    boundaries =
      fixed_page_boundaries(static_cast<std::int64_t>(values.size()), options.rows_per_page);
  }
  chunk.data_pages.resize(static_cast<std::size_t>(num_pages(boundaries)));
  std::vector<std::pair<Value, Value>> page_ranges(chunk.data_pages.size());
  parallel_for(num_pages(boundaries), [&](std::int64_t page_idx) {
    std::span<Value const> const page = page_values(values, boundaries, page_idx);
    chunk.data_pages[page_idx]        = make_page(encode_value_page(page), page);
    auto const [min_it, max_it]       = std::minmax_element(page.begin(), page.end());
    page_ranges[page_idx]             = {*min_it, *max_it};
  });

  Value min_value = page_ranges.front().first;
  Value max_value = page_ranges.front().second;
  for (auto const& [page_min, page_max] : page_ranges) {
    min_value = std::min(min_value, page_min);
    max_value = std::max(max_value, page_max);
  }
  chunk.min_value = plain_statistic(min_value);
  chunk.max_value = plain_statistic(max_value);
  return chunk;
}

// Encodes a chunk as a dictionary page and code pages. Every page of codes is checked against the
// values it stands for, so a dictionary that does not reproduce the column fails the conversion
// instead of producing a wrong file.
template <typename Value>
VanillaParquetChunk encode_with_dictionary(std::span<Value const> values,
                                           DictionaryCandidate<Value> const& dictionary,
                                           VanillaParquetOptions const& options)
{
  DBCOMPILER_EXPECTS(dictionary.codes.size() == values.size(),
                     "a dictionary candidate needs one code per row");
  std::size_t const dictionary_size = dictionary.values.size();
  // Codes of a one-entry dictionary take zero bits, which pyarrow, DuckDB and cuDF all accept.
  int const bit_width =
    static_cast<int>(std::bit_width(std::max<std::size_t>(dictionary_size, 1) - 1));

  PageBoundaries const boundaries =
    fixed_page_boundaries(static_cast<std::int64_t>(values.size()), options.rows_per_page);
  std::vector<VanillaParquetPage> code_pages(static_cast<std::size_t>(num_pages(boundaries)));
  parallel_for(num_pages(boundaries), [&](std::int64_t page_idx) {
    std::span<Value const> const page = page_values(values, boundaries, page_idx);
    std::span<std::uint32_t const> const codes =
      page_values(dictionary.codes, boundaries, page_idx);
    for (std::size_t row_idx = 0; row_idx < page.size(); ++row_idx) {
      DBCOMPILER_EXPECTS(
        codes[row_idx] < dictionary_size && dictionary.values[codes[row_idx]] == page[row_idx],
        "dictionary codes do not reproduce the column values");
    }
    code_pages[page_idx] = make_page(encode_bitpacked_dictionary_codes(codes, bit_width), page);
  });

  VanillaParquetChunk chunk;
  chunk.encoding        = VanillaChunkEncoding::dictionary;
  chunk.data_pages      = std::move(code_pages);
  chunk.dictionary_page = make_page(encode_dictionary_page(dictionary.values), dictionary.values);
  return chunk;
}

Bytes snappy_compress(std::span<std::uint8_t const> input)
{
  Bytes output(snappy::MaxCompressedLength(input.size()));
  std::size_t output_bytes = 0;
  snappy::RawCompress(reinterpret_cast<char const*>(input.data()),
                      input.size(),
                      reinterpret_cast<char*>(output.data()),
                      &output_bytes);
  output.resize(output_bytes);
  return output;
}

bool snappy_pays(std::int64_t encoded_bytes, std::int64_t compressed_bytes, double min_ratio)
{ return static_cast<double>(encoded_bytes) > min_ratio * static_cast<double>(compressed_bytes); }

// Compresses every page with Snappy and keeps the compressed bodies when the ratio rule says so.
void apply_snappy(VanillaParquetChunk& chunk, double min_ratio)
{
  // The dictionary page, when there is one, comes first.
  std::vector<VanillaParquetPage*> pages;
  if (chunk.dictionary_page.has_value()) { pages.push_back(&*chunk.dictionary_page); }
  for (VanillaParquetPage& page : chunk.data_pages) {
    pages.push_back(&page);
  }
  std::vector<Bytes> compressed(pages.size());
  parallel_for(static_cast<std::int64_t>(pages.size()), [&](std::int64_t page_idx) {
    compressed[page_idx] = snappy_compress(pages[page_idx]->body);
  });

  // A dictionary page has no per-page flag, so in a Snappy chunk it is compressed even when that
  // does not pay.
  std::vector<bool> stores_compressed(pages.size());
  std::int64_t encoded_bytes = 0;
  std::int64_t stored_bytes  = 0;
  for (std::size_t page_idx = 0; page_idx < pages.size(); ++page_idx) {
    std::int64_t const page_encoded_bytes = pages[page_idx]->encoded_bytes;
    std::int64_t const page_compressed_bytes =
      static_cast<std::int64_t>(compressed[page_idx].size());
    bool const is_dictionary_page = chunk.dictionary_page.has_value() && page_idx == 0;
    stores_compressed[page_idx] =
      is_dictionary_page || snappy_pays(page_encoded_bytes, page_compressed_bytes, min_ratio);
    encoded_bytes += page_encoded_bytes;
    stored_bytes += stores_compressed[page_idx] ? page_compressed_bytes : page_encoded_bytes;
  }
  if (!snappy_pays(encoded_bytes, stored_bytes, min_ratio)) { return; }

  chunk.is_snappy = true;
  for (std::size_t page_idx = 0; page_idx < pages.size(); ++page_idx) {
    if (stores_compressed[page_idx]) {
      pages[page_idx]->body          = std::move(compressed[page_idx]);
      pages[page_idx]->is_compressed = true;
    }
  }
}

}  // namespace

bool passes_dictionary_cardinality_test(std::int64_t cardinality, std::int64_t num_rows)
{ return num_rows > 0 && cardinality * rows_per_distinct_value <= num_rows; }

template <typename Value>
VanillaParquetChunk encode_vanilla_parquet_chunk(
  std::span<Value const> values,
  std::optional<DictionaryCandidate<Value>> const& dictionary,
  VanillaParquetOptions const& options)
{
  DBCOMPILER_EXPECTS(!values.empty(), "a vanilla Parquet column chunk needs at least one value");
  DBCOMPILER_EXPECTS(options.rows_per_page > 0 &&
                       options.rows_per_page <= std::numeric_limits<std::int32_t>::max() &&
                       std::has_single_bit(static_cast<std::uint64_t>(options.rows_per_page)),
                     "rows per page must be a power of two that fits in 32 bits");
  DBCOMPILER_EXPECTS(options.max_page_bytes > 0, "the page size limit must be positive");
  DBCOMPILER_EXPECTS(options.min_snappy_ratio >= 1.0, "the Snappy ratio threshold must be >= 1");

  VanillaParquetChunk chunk   = encode_without_dictionary(values, options);
  std::int64_t const num_rows = static_cast<std::int64_t>(values.size());
  if (dictionary.has_value() && passes_dictionary_cardinality_test(
                                  static_cast<std::int64_t>(dictionary->values.size()), num_rows)) {
    VanillaParquetChunk dictionary_chunk = encode_with_dictionary(values, *dictionary, options);
    if (total_encoded_bytes(dictionary_chunk) < total_encoded_bytes(chunk)) {
      dictionary_chunk.min_value = std::move(chunk.min_value);
      dictionary_chunk.max_value = std::move(chunk.max_value);
      chunk                      = std::move(dictionary_chunk);
    }
  }
  apply_snappy(chunk, options.min_snappy_ratio);
  return chunk;
}

template VanillaParquetChunk encode_vanilla_parquet_chunk<std::int32_t>(
  std::span<std::int32_t const>,
  std::optional<DictionaryCandidate<std::int32_t>> const&,
  VanillaParquetOptions const&);
template VanillaParquetChunk encode_vanilla_parquet_chunk<std::int64_t>(
  std::span<std::int64_t const>,
  std::optional<DictionaryCandidate<std::int64_t>> const&,
  VanillaParquetOptions const&);
template VanillaParquetChunk encode_vanilla_parquet_chunk<std::string_view>(
  std::span<std::string_view const>,
  std::optional<DictionaryCandidate<std::string_view>> const&,
  VanillaParquetOptions const&);

VanillaParquetChunkLayout parse_vanilla_parquet_chunk_layout(std::uint8_t const* column_chunk,
                                                             std::size_t column_chunk_size)
{
  VanillaParquetChunkLayout layout;
  std::optional<parquet_format::Encoding::type> data_page_encoding;
  std::size_t position = 0;
  while (position < column_chunk_size) {
    parquet_format::PageHeader header;
    std::uint32_t const header_bytes =
      detail::deserialize_compact(header, column_chunk + position, column_chunk_size - position);
    DBCOMPILER_EXPECTS(header.compressed_page_size >= 0 && header.uncompressed_page_size >= 0,
                       "parse_vanilla_parquet_chunk_layout: negative page size");
    VanillaParquetPageLayout page;
    page.body_offset           = static_cast<std::int64_t>(position + header_bytes);
    page.stored_bytes          = header.compressed_page_size;
    page.encoded_bytes         = header.uncompressed_page_size;
    std::size_t const body_end = static_cast<std::size_t>(page.body_offset + page.stored_bytes);
    DBCOMPILER_EXPECTS(
      body_end <= column_chunk_size,
      "parse_vanilla_parquet_chunk_layout: page body extends past the column chunk");

    if (header.type == parquet_format::PageType::DICTIONARY_PAGE) {
      DBCOMPILER_EXPECTS(
        header.__isset.dictionary_page_header && !layout.dictionary_page.has_value() &&
          layout.data_pages.empty(),
        "parse_vanilla_parquet_chunk_layout: a dictionary page must come once, before the data "
        "pages");
      parquet_format::DictionaryPageHeader const& dictionary_header = header.dictionary_page_header;
      DBCOMPILER_EXPECTS(dictionary_header.encoding == parquet_format::Encoding::PLAIN,
                         "parse_vanilla_parquet_chunk_layout: dictionary pages must be PLAIN",
                         NotImplementedError);
      DBCOMPILER_EXPECTS(dictionary_header.num_values > 0,
                         "parse_vanilla_parquet_chunk_layout: dictionary page has no entries");
      page.num_values       = dictionary_header.num_values;
      page.uses_chunk_codec = true;
      layout.dictionary_page.emplace(page);
    } else if (header.type == parquet_format::PageType::DATA_PAGE_V2) {
      DBCOMPILER_EXPECTS(header.__isset.data_page_header_v2,
                         "parse_vanilla_parquet_chunk_layout: DATA_PAGE_V2 has no page header");
      parquet_format::DataPageHeaderV2 const& data_header = header.data_page_header_v2;
      DBCOMPILER_EXPECTS(
        data_header.num_nulls == 0 && data_header.definition_levels_byte_length == 0 &&
          data_header.repetition_levels_byte_length == 0,
        "parse_vanilla_parquet_chunk_layout: pages with nulls or level sections are not supported",
        NotImplementedError);
      DBCOMPILER_EXPECTS(
        data_header.num_values > 0 && data_header.num_rows == data_header.num_values,
        "parse_vanilla_parquet_chunk_layout: a data page must hold one value for "
        "each of its rows");
      DBCOMPILER_EXPECTS(
        !data_page_encoding.has_value() || *data_page_encoding == data_header.encoding,
        "parse_vanilla_parquet_chunk_layout: the data pages of a chunk must share one encoding",
        NotImplementedError);
      data_page_encoding    = data_header.encoding;
      page.num_values       = data_header.num_values;
      page.uses_chunk_codec = data_header.is_compressed;
      layout.num_rows += data_header.num_values;
      layout.data_pages.push_back(page);
    } else {
      throw NotImplementedError{
        "parse_vanilla_parquet_chunk_layout: only DICTIONARY_PAGE and DATA_PAGE_V2 pages are "
        "supported"};
    }
    DBCOMPILER_EXPECTS(page.uses_chunk_codec || page.stored_bytes == page.encoded_bytes,
                       "parse_vanilla_parquet_chunk_layout: a page stored raw has different stored "
                       "and encoded sizes");
    position = body_end;
  }

  DBCOMPILER_EXPECTS(data_page_encoding.has_value(),
                     "parse_vanilla_parquet_chunk_layout: column chunk has no data pages");
  switch (*data_page_encoding) {
    case parquet_format::Encoding::RLE_DICTIONARY:
      layout.encoding = VanillaChunkEncoding::dictionary;
      break;
    case parquet_format::Encoding::DELTA_BINARY_PACKED:
      layout.encoding = VanillaChunkEncoding::delta_binary_packed;
      break;
    case parquet_format::Encoding::DELTA_LENGTH_BYTE_ARRAY:
      layout.encoding = VanillaChunkEncoding::delta_length_byte_array;
      break;
    default:
      throw NotImplementedError{
        "parse_vanilla_parquet_chunk_layout: data page encoding is outside the profile"};
  }
  DBCOMPILER_EXPECTS(
    layout.dictionary_page.has_value() == (layout.encoding == VanillaChunkEncoding::dictionary),
    "parse_vanilla_parquet_chunk_layout: a dictionary page needs RLE_DICTIONARY data pages, and "
    "RLE_DICTIONARY data pages need a dictionary page");
  return layout;
}

}  // namespace dbcompiler::io
