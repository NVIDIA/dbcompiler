/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Tests for vanilla Parquet: the writer and the Parquet scan that reads its files.
//
// The first group drives the column chunk encoder in vanilla_parquet.hpp: its choice between a
// dictionary and delta packing, its Snappy decisions per chunk and per page, its page row counts,
// and page bodies that the GPU page decoders turn back into the input values.
//
// The second group converts a small table with `parquet_writer --format=vanilla`, reads the file
// back with cuDF, walks the footer, the offset index and every page header with thrift, and, when
// the Python environment has pyarrow and DuckDB, runs scripts/check_vanilla_parquet.py on it. It
// then registers the file in a catalog and checks that `ParquetScanOperator` reproduces the table,
// with and without the I/O cache, and that registration rejects files outside the profile.

#include "parquet_types.h"  // generated from thrift/parquet.thrift into the build directory
#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/io/detail/thrift_compact.hpp>
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/io/parquet_metadata.hpp>
#include <dbcompiler/io/parquet_page_decode.hpp>
#include <dbcompiler/io/vanilla_parquet.hpp>
#include <dbcompiler/operator/parquet_scan.hpp>
#include <dbcompiler/runtime/scan_work_queue.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime.h>

#include <gtest/gtest.h>
#include <snappy.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::ColumnContents;
using dbcompiler::DataType;
using dbcompiler::LogicError;
using dbcompiler::NotImplementedError;
using dbcompiler::SizeType;
using dbcompiler::io::DictionaryCandidate;
using dbcompiler::io::ParquetDecodeStatus;
using dbcompiler::io::ParquetPageDescriptor;
using dbcompiler::io::VanillaChunkEncoding;
using dbcompiler::io::VanillaParquetChunk;
using dbcompiler::io::VanillaParquetOptions;
using dbcompiler::io::VanillaParquetPage;

constexpr std::int64_t default_rows_per_page = VanillaParquetOptions{}.rows_per_page;

// -------------------------------------------------------------------------------------------------
// Chunk encoder
// -------------------------------------------------------------------------------------------------

/// The encoded values of a page, with Snappy undone.
std::vector<std::uint8_t> encoded_values(VanillaParquetPage const& page)
{
  if (!page.is_compressed) { return page.body; }
  auto const* compressed         = reinterpret_cast<char const*>(page.body.data());
  std::size_t uncompressed_bytes = 0;
  DBCOMPILER_EXPECTS(
    snappy::GetUncompressedLength(compressed, page.body.size(), &uncompressed_bytes) &&
      uncompressed_bytes == static_cast<std::size_t>(page.encoded_bytes),
    "a compressed page does not decompress to its encoded size");
  std::vector<std::uint8_t> values(uncompressed_bytes);
  DBCOMPILER_EXPECTS(
    snappy::RawUncompress(compressed, page.body.size(), reinterpret_cast<char*>(values.data())),
    "a compressed page is not a valid Snappy stream");
  return values;
}

/// Decompressed pages of one chunk on the device, back to back, with their descriptors.
class DevicePages {
 public:
  DevicePages(std::vector<VanillaParquetPage> const& pages,
              cuda::stream_ref stream,
              rmm::device_async_resource_ref mr)
  {
    std::vector<std::uint8_t> bytes;
    std::vector<std::size_t> body_offsets;
    for (VanillaParquetPage const& page : pages) {
      std::vector<std::uint8_t> const values = encoded_values(page);
      body_offsets.push_back(bytes.size());
      bytes.insert(bytes.end(), values.begin(), values.end());
    }
    bytes_ = std::make_unique<rmm::device_buffer>(bytes.data(), bytes.size(), stream, mr);

    auto const* base = static_cast<std::uint8_t const*>(bytes_->data());
    std::vector<ParquetPageDescriptor> descriptors;
    std::int64_t first_char = 0;
    for (std::size_t page_idx = 0; page_idx < pages.size(); ++page_idx) {
      VanillaParquetPage const& page = pages[page_idx];
      descriptors.push_back({base + body_offsets[page_idx],
                             page.encoded_bytes,
                             num_rows_,
                             first_char,
                             page.num_chars,
                             page.num_values});
      first_char += page.num_chars;
      num_rows_ += page.num_values;
      max_page_values_ = std::max(max_page_values_, page.num_values);
    }
    num_chars_   = first_char;
    num_pages_   = static_cast<std::int32_t>(descriptors.size());
    descriptors_ = std::make_unique<rmm::device_buffer>(
      descriptors.data(), descriptors.size() * sizeof(ParquetPageDescriptor), stream, mr);
    stream.sync();
  }

  [[nodiscard]] ParquetPageDescriptor const* data() const
  { return static_cast<ParquetPageDescriptor const*>(descriptors_->data()); }
  [[nodiscard]] std::int32_t size() const { return num_pages_; }
  [[nodiscard]] std::int64_t num_rows() const { return num_rows_; }
  [[nodiscard]] std::int64_t num_chars() const { return num_chars_; }
  [[nodiscard]] std::int32_t max_page_values() const { return max_page_values_; }

 private:
  std::unique_ptr<rmm::device_buffer> bytes_;
  std::unique_ptr<rmm::device_buffer> descriptors_;
  std::int32_t num_pages_       = 0;
  std::int64_t num_rows_        = 0;
  std::int64_t num_chars_       = 0;
  std::int32_t max_page_values_ = 0;
};

/// A dictionary built on the host, for handing to the encoder as a candidate.
template <typename Value>
struct HostDictionary {
  std::vector<Value> values;
  std::vector<std::uint32_t> codes;

  [[nodiscard]] DictionaryCandidate<Value> candidate() const { return {values, codes}; }
};

template <typename Value>
HostDictionary<Value> build_dictionary(std::vector<Value> const& values)
{
  HostDictionary<Value> dictionary;
  std::map<Value, std::uint32_t> code_of;
  for (Value const& value : values) {
    auto const [position, is_new] =
      code_of.emplace(value, static_cast<std::uint32_t>(dictionary.values.size()));
    if (is_new) { dictionary.values.push_back(value); }
    dictionary.codes.push_back(position->second);
  }
  return dictionary;
}

std::vector<std::string_view> views_of(std::vector<std::string> const& strings)
{ return {strings.begin(), strings.end()}; }

std::string random_letters(std::mt19937_64& rng, std::size_t length)
{
  std::string letters(length, ' ');
  for (char& letter : letters) {
    letter = static_cast<char>('a' + rng() % 26);
  }
  return letters;
}

class VanillaParquetEncoderTest : public dbcompiler::test::TestWithRmm {
 protected:
  /// Decodes a chunk with the GPU page decoders. `Value` is `int32_t`, `int64_t` or `std::string`.
  template <typename Value>
  std::vector<Value> decode(VanillaParquetChunk const& chunk)
  {
    DevicePages const pages(chunk.data_pages, stream(), mr());
    if (chunk.encoding == VanillaChunkEncoding::dictionary) {
      std::vector<Value> const dictionary = decode_dictionary_page<Value>(*chunk.dictionary_page);
      std::vector<SizeType> const codes   = decode_codes(pages, *chunk.dictionary_page);
      std::vector<Value> values;
      for (SizeType const code : codes) {
        values.push_back(dictionary.at(code));
      }
      return values;
    }
    if constexpr (std::is_same_v<Value, std::string>) {
      ParquetDecodeStatus status(stream(), mr());
      return read_strings(dbcompiler::io::decode_delta_length_byte_array_column(
                            pages.data(),
                            pages.size(),
                            static_cast<SizeType>(pages.num_rows()),
                            pages.num_chars(),
                            status,
                            stream(),
                            mr()),
                          pages.num_rows());
    } else {
      rmm::device_buffer output(pages.num_rows() * sizeof(Value), stream(), mr());
      ParquetDecodeStatus status(stream(), mr());
      dbcompiler::io::decode_delta_binary_packed_pages(
        pages.data(), pages.size(), static_cast<Value*>(output.data()), status, stream());
      status.throw_if_failed(stream());
      return copy_to_host<Value>(output);
    }
  }

 private:
  template <typename Value>
  std::vector<Value> copy_to_host(rmm::device_buffer const& buffer)
  {
    std::vector<Value> host(buffer.size() / sizeof(Value));
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      host.data(), buffer.data(), buffer.size(), cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
    return host;
  }

  std::vector<std::string> read_strings(ColumnContents contents, std::int64_t num_rows)
  {
    Column const column(std::move(contents));
    return dbcompiler::test::read_strings(&column, static_cast<SizeType>(num_rows), stream(), mr());
  }

  // A numeric dictionary page needs no decoder: its PLAIN values are the host's own layout.
  template <typename Value>
  std::vector<Value> decode_dictionary_page(VanillaParquetPage const& page)
  {
    if constexpr (std::is_same_v<Value, std::string>) {
      DevicePages const pages({page}, stream(), mr());
      ParquetDecodeStatus status(stream(), mr());
      return read_strings(
        dbcompiler::io::decode_plain_byte_array_column(
          pages.data(), pages.size(), page.num_values, pages.num_chars(), status, stream(), mr()),
        page.num_values);
    } else {
      std::vector<std::uint8_t> const bytes = encoded_values(page);
      std::vector<Value> values(bytes.size() / sizeof(Value));
      std::memcpy(values.data(), bytes.data(), bytes.size());
      return values;
    }
  }

  std::vector<SizeType> decode_codes(DevicePages const& pages,
                                     VanillaParquetPage const& dictionary_page)
  {
    rmm::device_buffer output(pages.num_rows() * sizeof(SizeType), stream(), mr());
    ParquetDecodeStatus status(stream(), mr());
    dbcompiler::io::decode_dictionary_code_pages(pages.data(),
                                                 pages.size(),
                                                 pages.max_page_values(),
                                                 dictionary_page.num_values,
                                                 static_cast<SizeType*>(output.data()),
                                                 status,
                                                 stream());
    status.throw_if_failed(stream());
    return copy_to_host<SizeType>(output);
  }
};

/// Row count that ends the last page after 1,000 values.
constexpr std::int64_t rows_with_short_last_page = 2 * default_rows_per_page + 1000;

std::vector<std::int32_t> page_value_counts(VanillaParquetChunk const& chunk)
{
  std::vector<std::int32_t> counts;
  for (VanillaParquetPage const& page : chunk.data_pages) {
    counts.push_back(page.num_values);
  }
  return counts;
}

std::vector<bool> page_compression_flags(VanillaParquetChunk const& chunk)
{
  std::vector<bool> flags;
  for (VanillaParquetPage const& page : chunk.data_pages) {
    flags.push_back(page.is_compressed);
  }
  return flags;
}

TEST(VanillaParquetCardinalityTest, AllowsAtMostOneDistinctValueInTenRows)
{
  EXPECT_TRUE(dbcompiler::io::passes_dictionary_cardinality_test(10, 100));
  EXPECT_FALSE(dbcompiler::io::passes_dictionary_cardinality_test(11, 100));
  EXPECT_TRUE(dbcompiler::io::passes_dictionary_cardinality_test(1, 10));
  EXPECT_FALSE(dbcompiler::io::passes_dictionary_cardinality_test(1, 9));
  EXPECT_FALSE(dbcompiler::io::passes_dictionary_cardinality_test(0, 0));
}

TEST_F(VanillaParquetEncoderTest, RandomIntegersUseRawDeltaPages)
{
  std::mt19937_64 rng(1);
  std::vector<std::int64_t> values(rows_with_short_last_page);
  for (std::int64_t& value : values) {
    value = static_cast<std::int64_t>(rng());
  }
  VanillaParquetChunk const chunk =
    dbcompiler::io::encode_vanilla_parquet_chunk<std::int64_t>(values, std::nullopt, {});

  EXPECT_EQ(chunk.encoding, VanillaChunkEncoding::delta_binary_packed);
  EXPECT_FALSE(chunk.is_snappy);
  EXPECT_FALSE(chunk.dictionary_page.has_value());
  EXPECT_EQ(page_value_counts(chunk),
            (std::vector<std::int32_t>{static_cast<std::int32_t>(default_rows_per_page),
                                       static_cast<std::int32_t>(default_rows_per_page),
                                       1000}));
  EXPECT_EQ(page_compression_flags(chunk), (std::vector<bool>{false, false, false}));
  for (VanillaParquetPage const& page : chunk.data_pages) {
    EXPECT_EQ(static_cast<std::int64_t>(page.body.size()), page.encoded_bytes);
  }
  // The GPU decoder only accepts one delta block per page, so a round trip also pins the geometry.
  EXPECT_EQ(decode<std::int64_t>(chunk), values);

  auto const [min_it, max_it] = std::minmax_element(values.begin(), values.end());
  std::string expected_min(sizeof(std::int64_t), '\0');
  std::string expected_max(sizeof(std::int64_t), '\0');
  std::memcpy(expected_min.data(), &*min_it, sizeof(std::int64_t));
  std::memcpy(expected_max.data(), &*max_it, sizeof(std::int64_t));
  EXPECT_EQ(chunk.min_value, expected_min);
  EXPECT_EQ(chunk.max_value, expected_max);
}

TEST_F(VanillaParquetEncoderTest, SortedIntegersUseSnappyPages)
{
  // Equal steps pack into zero-width mini-blocks, which leaves page bodies of zero width bytes.
  std::vector<std::int32_t> values(rows_with_short_last_page);
  for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
    values[row_idx] = static_cast<std::int32_t>(row_idx * 3) - 5000;
  }
  VanillaParquetChunk const chunk =
    dbcompiler::io::encode_vanilla_parquet_chunk<std::int32_t>(values, std::nullopt, {});

  EXPECT_EQ(chunk.encoding, VanillaChunkEncoding::delta_binary_packed);
  EXPECT_TRUE(chunk.is_snappy);
  EXPECT_EQ(page_compression_flags(chunk), (std::vector<bool>{true, true, true}));
  EXPECT_EQ(decode<std::int32_t>(chunk), values);
}

TEST_F(VanillaParquetEncoderTest, LowCardinalityIntegersUseTheDictionary)
{
  std::mt19937_64 rng(2);
  std::vector<std::int32_t> values(rows_with_short_last_page);
  for (std::int32_t& value : values) {
    value = 1 + static_cast<std::int32_t>(rng() % 50);
  }
  HostDictionary<std::int32_t> const dictionary = build_dictionary(values);
  VanillaParquetChunk const chunk               = dbcompiler::io::encode_vanilla_parquet_chunk(
    std::span<std::int32_t const>{values}, std::optional{dictionary.candidate()}, {});

  EXPECT_EQ(chunk.encoding, VanillaChunkEncoding::dictionary);
  ASSERT_TRUE(chunk.dictionary_page.has_value());
  EXPECT_EQ(chunk.dictionary_page->num_values, 50);
  EXPECT_EQ(chunk.dictionary_page->encoded_bytes, 50 * 4);
  EXPECT_EQ(page_value_counts(chunk).size(), 3u);
  // Every page starts with the chunk-wide code width: 6 bits for 50 entries.
  for (VanillaParquetPage const& page : chunk.data_pages) {
    EXPECT_EQ(encoded_values(page).front(), 6);
  }
  EXPECT_EQ(decode<std::int32_t>(chunk), values);
}

TEST_F(VanillaParquetEncoderTest, OneValueDictionaryUsesZeroWidthCodes)
{
  std::vector<std::string> const strings(rows_with_short_last_page, "MAIL");
  std::vector<std::string_view> const views         = views_of(strings);
  HostDictionary<std::string_view> const dictionary = build_dictionary(views);
  VanillaParquetChunk const chunk                   = dbcompiler::io::encode_vanilla_parquet_chunk(
    std::span<std::string_view const>{views}, std::optional{dictionary.candidate()}, {});

  EXPECT_EQ(chunk.encoding, VanillaChunkEncoding::dictionary);
  for (VanillaParquetPage const& page : chunk.data_pages) {
    // The width byte and the run header, with no packed codes after them.
    std::vector<std::uint8_t> const body = encoded_values(page);
    ASSERT_FALSE(body.empty());
    EXPECT_EQ(body.front(), 0);
    EXPECT_LE(body.size(), 4u);
  }
  EXPECT_EQ(decode<std::string>(chunk), strings);
}

TEST_F(VanillaParquetEncoderTest, DictionaryMustBeSmallerThanDeltaPacking)
{
  // 8,192 distinct values, each in ten rows, pass the cardinality test. Their 64 KiB dictionary
  // plus 13-bit codes is larger than packing the 14-bit differences directly.
  constexpr std::int64_t num_distinct = 8192;
  std::vector<std::int64_t> values;
  for (std::int64_t copy_idx = 0; copy_idx < 10; ++copy_idx) {
    for (std::int64_t value = 0; value < num_distinct; ++value) {
      values.push_back(value);
    }
  }
  std::shuffle(values.begin(), values.end(), std::mt19937_64(3));
  HostDictionary<std::int64_t> const dictionary = build_dictionary(values);
  ASSERT_TRUE(dbcompiler::io::passes_dictionary_cardinality_test(
    static_cast<std::int64_t>(dictionary.values.size()), static_cast<std::int64_t>(values.size())));
  VanillaParquetChunk const chunk = dbcompiler::io::encode_vanilla_parquet_chunk(
    std::span<std::int64_t const>{values}, std::optional{dictionary.candidate()}, {});

  EXPECT_EQ(chunk.encoding, VanillaChunkEncoding::delta_binary_packed);
  EXPECT_FALSE(chunk.dictionary_page.has_value());
  EXPECT_EQ(decode<std::int64_t>(chunk), values);
}

TEST_F(VanillaParquetEncoderTest, CardinalityTestOverridesASmallerDictionary)
{
  // Long repeated strings make the dictionary form ten times smaller either way, so only the
  // cardinality test decides.
  std::mt19937_64 rng(4);
  auto const encode = [&](std::size_t num_distinct) {
    std::vector<std::string> distinct;
    for (std::size_t value_idx = 0; value_idx < num_distinct; ++value_idx) {
      distinct.push_back(random_letters(rng, 200));
    }
    std::vector<std::string> strings;
    for (std::size_t row_idx = 0; row_idx < 1000; ++row_idx) {
      strings.push_back(distinct[row_idx % num_distinct]);
    }
    std::vector<std::string_view> const views         = views_of(strings);
    HostDictionary<std::string_view> const dictionary = build_dictionary(views);
    VanillaParquetChunk const chunk = dbcompiler::io::encode_vanilla_parquet_chunk(
      std::span<std::string_view const>{views}, std::optional{dictionary.candidate()}, {});
    EXPECT_EQ(decode<std::string>(chunk), strings);
    return chunk.encoding;
  };
  EXPECT_EQ(encode(101), VanillaChunkEncoding::delta_length_byte_array);
  EXPECT_EQ(encode(100), VanillaChunkEncoding::dictionary);
}

TEST_F(VanillaParquetEncoderTest, SnappyIsDecidedForEachPage)
{
  // Three pages of one repeated string compress well. The fourth page of random bytes does not and
  // stays raw inside the Snappy chunk.
  constexpr std::int64_t rows_per_page = 1024;
  std::mt19937_64 rng(5);
  std::vector<std::string> strings;
  for (std::int64_t row_idx = 0; row_idx < 4 * rows_per_page; ++row_idx) {
    if (row_idx < 3 * rows_per_page) {
      strings.push_back("the same text in every row of the first pages");
    } else {
      std::string random(48, '\0');
      for (char& byte : random) {
        byte = static_cast<char>(rng());
      }
      strings.push_back(random);
    }
  }
  VanillaParquetOptions options;
  options.rows_per_page                     = rows_per_page;
  std::vector<std::string_view> const views = views_of(strings);
  VanillaParquetChunk const chunk =
    dbcompiler::io::encode_vanilla_parquet_chunk<std::string_view>(views, std::nullopt, options);

  EXPECT_EQ(chunk.encoding, VanillaChunkEncoding::delta_length_byte_array);
  EXPECT_TRUE(chunk.is_snappy);
  EXPECT_EQ(page_compression_flags(chunk), (std::vector<bool>{true, true, true, false}));
  EXPECT_EQ(decode<std::string>(chunk), strings);
}

TEST_F(VanillaParquetEncoderTest, ChunkStaysRawWhenSnappyDoesNotPayOverall)
{
  // One compressible page in eight shrinks the chunk by less than the threshold, so even that page
  // is stored raw.
  constexpr std::int64_t rows_per_page = 1024;
  std::mt19937_64 rng(6);
  std::vector<std::int64_t> values;
  for (std::int64_t row_idx = 0; row_idx < 8 * rows_per_page; ++row_idx) {
    values.push_back(row_idx < rows_per_page ? 7 * row_idx : static_cast<std::int64_t>(rng()));
  }
  VanillaParquetOptions options;
  options.rows_per_page = rows_per_page;
  VanillaParquetChunk const chunk =
    dbcompiler::io::encode_vanilla_parquet_chunk<std::int64_t>(values, std::nullopt, options);

  EXPECT_FALSE(chunk.is_snappy);
  EXPECT_EQ(page_compression_flags(chunk), std::vector<bool>(8, false));
  EXPECT_EQ(decode<std::int64_t>(chunk), values);
}

TEST_F(VanillaParquetEncoderTest, StringPagesEndAtTheByteLimit)
{
  // 100-character strings fill 1 MiB in 10,485 rows, so each page ends there instead of at 32,768
  // rows.
  std::mt19937_64 rng(7);
  std::vector<std::string> distinct;
  for (int value_idx = 0; value_idx < 100; ++value_idx) {
    distinct.push_back(random_letters(rng, 100));
  }
  std::vector<std::string> strings;
  for (std::size_t row_idx = 0; row_idx < 40000; ++row_idx) {
    strings.push_back(distinct[rng() % distinct.size()]);
  }
  std::vector<std::string_view> const views = views_of(strings);
  VanillaParquetChunk const chunk =
    dbcompiler::io::encode_vanilla_parquet_chunk<std::string_view>(views, std::nullopt, {});

  EXPECT_EQ(chunk.encoding, VanillaChunkEncoding::delta_length_byte_array);
  EXPECT_EQ(page_value_counts(chunk), (std::vector<std::int32_t>{10485, 10485, 10485, 8545}));
  for (VanillaParquetPage const& page : chunk.data_pages) {
    EXPECT_EQ(page.num_chars, 100 * std::int64_t{page.num_values});
  }
  EXPECT_EQ(decode<std::string>(chunk), strings);

  // Code pages stay small, so a dictionary chunk keeps the full page size.
  HostDictionary<std::string_view> const dictionary = build_dictionary(views);
  VanillaParquetChunk const dictionary_chunk        = dbcompiler::io::encode_vanilla_parquet_chunk(
    std::span<std::string_view const>{views}, std::optional{dictionary.candidate()}, {});
  EXPECT_EQ(dictionary_chunk.encoding, VanillaChunkEncoding::dictionary);
  EXPECT_EQ(page_value_counts(dictionary_chunk), (std::vector<std::int32_t>{32768, 7232}));
  EXPECT_EQ(decode<std::string>(dictionary_chunk), strings);
}

TEST_F(VanillaParquetEncoderTest, AStringLongerThanTheLimitGetsAPageOfItsOwn)
{
  // Four-character strings fill a 256-byte page in 64 rows. A 257-byte string at row 1,000 ends
  // the page before it early, takes a page of its own, and leaves every other page full.
  std::vector<std::string> strings;
  for (int row_idx = 0; row_idx < 4096; ++row_idx) {
    strings.push_back(std::to_string(1000 + row_idx));
  }
  strings[1000] = std::string(257, 'y');
  VanillaParquetOptions options;
  options.max_page_bytes                    = 256;
  std::vector<std::string_view> const views = views_of(strings);
  VanillaParquetChunk const chunk =
    dbcompiler::io::encode_vanilla_parquet_chunk<std::string_view>(views, std::nullopt, options);

  std::vector<std::int32_t> expected_counts(15, 64);
  expected_counts.insert(expected_counts.end(), {40, 1});
  expected_counts.insert(expected_counts.end(), 48, 64);
  expected_counts.push_back(23);
  EXPECT_EQ(page_value_counts(chunk), expected_counts);
  for (VanillaParquetPage const& page : chunk.data_pages) {
    EXPECT_TRUE(page.num_chars <= options.max_page_bytes || page.num_values == 1);
  }
  EXPECT_EQ(decode<std::string>(chunk), strings);
}

TEST_F(VanillaParquetEncoderTest, StringStatisticsCompareBytesAsUnsigned)
{
  // Parquet orders strings by unsigned bytes, so the two-byte UTF-8 letter sorts after 'z'.
  std::vector<std::string> const strings    = {"zebra",
                                               "\xC3\xA9"
                                               "clair",
                                               "",
                                               "apple"};
  std::vector<std::string_view> const views = views_of(strings);
  VanillaParquetChunk const chunk =
    dbcompiler::io::encode_vanilla_parquet_chunk<std::string_view>(views, std::nullopt, {});
  EXPECT_EQ(chunk.min_value, "");
  EXPECT_EQ(chunk.max_value,
            "\xC3\xA9"
            "clair");
  EXPECT_EQ(decode<std::string>(chunk), strings);
}

TEST_F(VanillaParquetEncoderTest, RejectsADictionaryThatDoesNotReproduceTheValues)
{
  std::vector<std::int32_t> values(1000, 4);
  values[500]                             = 5;
  HostDictionary<std::int32_t> dictionary = build_dictionary(values);
  dictionary.codes[500]                   = 0;
  EXPECT_THROW(static_cast<void>(dbcompiler::io::encode_vanilla_parquet_chunk(
                 std::span<std::int32_t const>{values}, std::optional{dictionary.candidate()}, {})),
               LogicError);
}

TEST_F(VanillaParquetEncoderTest, RejectsInvalidInput)
{
  std::vector<std::int32_t> const values(100, 1);
  VanillaParquetOptions options;
  options.rows_per_page = 1000;
  EXPECT_THROW(static_cast<void>(dbcompiler::io::encode_vanilla_parquet_chunk<std::int32_t>(
                 values, std::nullopt, options)),
               LogicError);
  EXPECT_THROW(static_cast<void>(dbcompiler::io::encode_vanilla_parquet_chunk<std::int32_t>(
                 std::span<std::int32_t const>{}, std::nullopt, {})),
               LogicError);
}

// -------------------------------------------------------------------------------------------------
// parquet_writer --format=vanilla
// -------------------------------------------------------------------------------------------------

constexpr std::int64_t rows_per_row_group = 2 * default_rows_per_page + 4464;
constexpr int num_row_groups              = 2;

/// Columns of the converted table, chosen so each one lands on a known encoding or codec.
struct SourceTable {
  std::vector<std::int64_t> sorted_key;  // equal steps: delta pages that Snappy shrinks
  std::vector<std::int32_t> random_key;  // random: raw delta pages
  std::vector<std::int64_t> price;       // DECIMAL(15,2), random: raw delta pages
  std::vector<std::int32_t> ship_date;   // DATE with 1,000 distinct days: dictionary
  std::vector<std::int64_t> quantity;    // 50 distinct values: dictionary
  std::vector<std::string> ship_mode;    // 7 distinct strings including "": dictionary
  std::vector<std::string> comment;      // random words that fill 1 MiB before 32,768 rows
  std::vector<std::string> mixed;        // first page of a row group compresses, the rest do not
  // Runs of 64 rows share a value, so the dictionary codes compress and the chunk declares Snappy,
  // which compresses its dictionary page as well.
  std::vector<std::int64_t> group_key;  // 50 random 64-bit values: Snappy dictionary
  std::vector<std::string> group_name;  // 7 names: Snappy dictionary
};

SourceTable make_source_table()
{
  std::mt19937_64 rng(20261031);
  std::vector<std::string> const ship_modes = {
    "DELIVER IN PERSON", "COLLECT COD", "NONE", "TAKE BACK RETURN", "", "AIR", "REG AIR"};
  std::vector<std::string> const words = {"carefully",
                                          "final",
                                          "deposits",
                                          "sleep",
                                          "furiously",
                                          "regular",
                                          "accounts",
                                          "ironic",
                                          "pending",
                                          "packages",
                                          "haggle",
                                          "blithely"};
  std::vector<std::int64_t> group_keys(50);
  for (std::int64_t& key : group_keys) {
    key = static_cast<std::int64_t>(rng());
  }
  std::vector<std::string> const group_names = {
    "Brand#11", "Brand#23", "Brand#35", "Brand#42", "Brand#54", "Manufacturer#3", "Supplier#7"};
  SourceTable table;
  std::int64_t const num_rows = rows_per_row_group * num_row_groups;
  for (std::int64_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    table.sorted_key.push_back(3 * row_idx + 1);
    table.random_key.push_back(static_cast<std::int32_t>(rng()));
    table.price.push_back(90000 + static_cast<std::int64_t>(rng() % 10000000));
    table.ship_date.push_back(8035 + static_cast<std::int32_t>(rng() % 1000));
    table.quantity.push_back(1 + static_cast<std::int64_t>(rng() % 50));
    table.ship_mode.push_back(ship_modes[rng() % ship_modes.size()]);
    std::string comment;
    std::size_t const comment_length = 30 + rng() % 30;
    while (comment.size() < comment_length) {
      comment += words[rng() % words.size()];
      comment += ' ';
    }
    table.comment.push_back(comment);
    bool const is_first_page = row_idx % rows_per_row_group < default_rows_per_page;
    table.mixed.push_back(is_first_page ? "constant text, constant text" : random_letters(rng, 28));
    std::size_t const group_idx = static_cast<std::size_t>(row_idx / 64);
    table.group_key.push_back(group_keys[group_idx * 31 % group_keys.size()]);
    table.group_name.push_back(group_names[group_idx * 5 % group_names.size()]);
  }
  return table;
}

template <typename Value>
std::unique_ptr<cudf::column> make_cudf_column(cudf::data_type type,
                                               std::vector<Value> const& values,
                                               cuda::stream_ref stream)
{
  std::unique_ptr<cudf::column> column = cudf::make_fixed_width_column(
    type, static_cast<cudf::size_type>(values.size()), cudf::mask_state::UNALLOCATED, stream);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().head(),
                                      values.data(),
                                      values.size() * sizeof(Value),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
  stream.sync();
  return column;
}

std::unique_ptr<cudf::column> make_cudf_column(std::vector<std::string> const& strings,
                                               cuda::stream_ref stream)
{
  std::vector<std::int32_t> offsets{0};
  std::vector<char> chars;
  for (std::string const& string : strings) {
    chars.insert(chars.end(), string.begin(), string.end());
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto const num_rows = static_cast<cudf::size_type>(strings.size());
  auto offsets_column = std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::INT32},
    num_rows + 1,
    rmm::device_buffer(offsets.data(), offsets.size() * sizeof(std::int32_t), stream),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
    0);
  std::unique_ptr<cudf::column> column =
    cudf::make_strings_column(num_rows,
                              std::move(offsets_column),
                              rmm::device_buffer(chars.data(), chars.size(), stream),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream));
  stream.sync();
  return column;
}

/// Raw bytes of a fixed-width cuDF column.
std::vector<std::uint8_t> host_bytes(cudf::column_view const& column, cuda::stream_ref stream)
{
  std::size_t const element_bytes = cudf::size_of(column.type());
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(column.size()) * element_bytes);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(bytes.data(),
                                      column.head<std::uint8_t>() + column.offset() * element_bytes,
                                      bytes.size(),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();
  return bytes;
}

std::vector<std::string> host_strings(cudf::column_view const& column, cuda::stream_ref stream)
{
  cudf::strings_column_view const strings{column};
  cudf::column_view const offsets_view = strings.offsets();
  std::size_t const num_offsets        = static_cast<std::size_t>(column.size()) + 1;
  std::vector<std::int64_t> offsets(num_offsets);
  if (offsets_view.type().id() == cudf::type_id::INT64) {
    std::vector<std::uint8_t> const bytes = host_bytes(offsets_view, stream);
    std::memcpy(offsets.data(),
                bytes.data() + column.offset() * sizeof(std::int64_t),
                num_offsets * sizeof(std::int64_t));
  } else {
    std::vector<std::uint8_t> const bytes = host_bytes(offsets_view, stream);
    std::vector<std::int32_t> offsets32(num_offsets);
    std::memcpy(offsets32.data(),
                bytes.data() + column.offset() * sizeof(std::int32_t),
                num_offsets * sizeof(std::int32_t));
    std::copy(offsets32.begin(), offsets32.end(), offsets.begin());
  }
  std::vector<char> chars(static_cast<std::size_t>(offsets.back() - offsets.front()));
  if (!chars.empty()) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(chars.data(),
                                        strings.chars_begin(stream) + offsets.front(),
                                        chars.size(),
                                        cudaMemcpyDeviceToHost,
                                        stream.get()));
    stream.sync();
  }
  std::vector<std::string> values;
  for (std::size_t row_idx = 0; row_idx + 1 < num_offsets; ++row_idx) {
    values.emplace_back(chars.data() + (offsets[row_idx] - offsets.front()),
                        static_cast<std::size_t>(offsets[row_idx + 1] - offsets[row_idx]));
  }
  return values;
}

/// Reads one thrift struct at `offset` of a file held in memory and returns its serialized size.
template <typename ThriftStruct>
std::uint32_t read_thrift(std::vector<std::uint8_t> const& file,
                          std::int64_t offset,
                          ThriftStruct& value)
{
  return dbcompiler::io::detail::deserialize_compact(
    value, file.data() + offset, file.size() - static_cast<std::size_t>(offset));
}

std::vector<std::string> const column_names = {"sorted_key",
                                               "random_key",
                                               "price",
                                               "ship_date",
                                               "quantity",
                                               "ship_mode",
                                               "comment",
                                               "mixed",
                                               "group_key",
                                               "group_name"};
/// Field IDs of the source columns. The `mixed` column has none, so the writer must not add one.
std::vector<std::optional<std::int32_t>> const field_ids = {
  11, 12, 13, 14, 15, 16, 17, std::nullopt, 18, 19};

void write_source_file(SourceTable const& source, std::string const& path, cuda::stream_ref stream)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(
    make_cudf_column(cudf::data_type{cudf::type_id::INT64}, source.sorted_key, stream));
  columns.push_back(
    make_cudf_column(cudf::data_type{cudf::type_id::INT32}, source.random_key, stream));
  columns.push_back(
    make_cudf_column(cudf::data_type{cudf::type_id::DECIMAL64, -2}, source.price, stream));
  columns.push_back(
    make_cudf_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, source.ship_date, stream));
  columns.push_back(
    make_cudf_column(cudf::data_type{cudf::type_id::INT64}, source.quantity, stream));
  columns.push_back(make_cudf_column(source.ship_mode, stream));
  columns.push_back(make_cudf_column(source.comment, stream));
  columns.push_back(make_cudf_column(source.mixed, stream));
  columns.push_back(
    make_cudf_column(cudf::data_type{cudf::type_id::INT64}, source.group_key, stream));
  columns.push_back(make_cudf_column(source.group_name, stream));
  cudf::table const table{std::move(columns)};

  cudf::io::table_input_metadata metadata{table.view()};
  for (std::size_t col_idx = 0; col_idx < column_names.size(); ++col_idx) {
    metadata.column_metadata[col_idx].set_name(column_names[col_idx]).set_nullability(false);
    if (field_ids[col_idx].has_value()) {
      metadata.column_metadata[col_idx].set_parquet_field_id(*field_ids[col_idx]);
    }
  }
  metadata.column_metadata[2].set_decimal_precision(15);
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path}, table.view())
      .metadata(std::move(metadata))
      .row_group_size_rows(rows_per_row_group)
      .row_group_size_bytes(std::size_t{1} << 30)
      .build(),
    stream);
}

/// Runs `parquet_writer --format=vanilla` and returns its exit status.
int convert_to_vanilla_parquet(std::string const& input_path, std::string const& output_path)
{
  std::string const command = std::string{'"'} + DBCOMPILER_PARQUET_WRITER_PATH +
                              "\" --format=vanilla \"" + input_path + "\" \"" + output_path +
                              "\" > /dev/null";
  return std::system(command.c_str());
}

/// Converts one table for all tests of the suite, since each writer run reserves a device pool.
class VanillaParquetFileTest : public dbcompiler::test::TestWithRmm {
 protected:
  static void SetUpTestSuite()
  {
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
    temp_dir_ = std::filesystem::temp_directory_path() /
                ("vanilla_parquet_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(temp_dir_);
    source_ = new SourceTable(make_source_table());
    write_source_file(*source_, source_path(), cuda::stream_ref{cudaStream_t{nullptr}});
    is_converted_ = convert_to_vanilla_parquet(source_path(), converted_path()) == 0;
  }

  static void TearDownTestSuite()
  {
    delete source_;
    source_ = nullptr;
    std::error_code error;
    std::filesystem::remove_all(temp_dir_, error);
  }

  void SetUp() override { ASSERT_TRUE(is_converted_) << "parquet_writer failed"; }

  [[nodiscard]] static std::string path(std::string const& filename)
  { return (temp_dir_ / filename).string(); }
  [[nodiscard]] static std::string source_path() { return path("source.parquet"); }
  [[nodiscard]] static std::string converted_path() { return path("converted.parquet"); }

  static inline std::filesystem::path temp_dir_;
  static inline SourceTable const* source_ = nullptr;
  static inline bool is_converted_         = false;
};

TEST_F(VanillaParquetFileTest, CudfReproducesTheSourceFile)
{
  auto const read = [&](std::string const& path) {
    return cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{path}).build(), stream());
  };
  cudf::io::table_with_metadata const expected = read(source_path());
  cudf::io::table_with_metadata const actual   = read(converted_path());
  ASSERT_EQ(actual.tbl->num_columns(), expected.tbl->num_columns());
  ASSERT_EQ(actual.tbl->num_rows(), expected.tbl->num_rows());
  for (int col_idx = 0; col_idx < expected.tbl->num_columns(); ++col_idx) {
    SCOPED_TRACE(column_names[col_idx]);
    cudf::column_view const expected_column = expected.tbl->view().column(col_idx);
    cudf::column_view const actual_column   = actual.tbl->view().column(col_idx);
    EXPECT_EQ(actual.metadata.schema_info[col_idx].name, column_names[col_idx]);
    ASSERT_EQ(actual_column.type(), expected_column.type());
    if (expected_column.type().id() == cudf::type_id::STRING) {
      EXPECT_EQ(host_strings(actual_column, stream()), host_strings(expected_column, stream()));
    } else {
      EXPECT_EQ(host_bytes(actual_column, stream()), host_bytes(expected_column, stream()));
    }
  }
}

TEST_F(VanillaParquetFileTest, SchemaKeepsTheSourceNamesAndFieldIds)
{
  parquet_format::FileMetaData const footer = dbcompiler::io::read_parquet_footer(converted_path());
  ASSERT_EQ(footer.schema.size(), column_names.size() + 1);
  for (std::size_t col_idx = 0; col_idx < column_names.size(); ++col_idx) {
    SCOPED_TRACE(column_names[col_idx]);
    parquet_format::SchemaElement const& element = footer.schema[col_idx + 1];
    EXPECT_EQ(element.name, column_names[col_idx]);
    ASSERT_EQ(element.__isset.field_id, field_ids[col_idx].has_value());
    if (field_ids[col_idx].has_value()) { EXPECT_EQ(element.field_id, *field_ids[col_idx]); }
  }
}

/// First row of every page, followed by the row count, for pages of the default row count.
std::vector<std::int64_t> fixed_page_boundaries(std::int64_t num_rows)
{
  std::vector<std::int64_t> boundaries;
  for (std::int64_t first_row = 0; first_row < num_rows; first_row += default_rows_per_page) {
    boundaries.push_back(first_row);
  }
  boundaries.push_back(num_rows);
  return boundaries;
}

/// The same for a string chunk without a dictionary: each page takes strings in row order until it
/// holds the default row count or the next string would take its characters past the default
/// `max_page_bytes`.
std::vector<std::int64_t> string_page_boundaries(std::span<std::string const> strings)
{
  std::int64_t const max_page_bytes = VanillaParquetOptions{}.max_page_bytes;
  std::vector<std::int64_t> boundaries{0};
  std::int64_t page_chars = 0;
  for (std::size_t row_idx = 0; row_idx < strings.size(); ++row_idx) {
    auto const length            = static_cast<std::int64_t>(strings[row_idx].size());
    std::int64_t const page_rows = static_cast<std::int64_t>(row_idx) - boundaries.back();
    if (page_rows == default_rows_per_page ||
        (page_rows > 0 && page_chars + length > max_page_bytes)) {
      boundaries.push_back(static_cast<std::int64_t>(row_idx));
      page_chars = 0;
    }
    page_chars += length;
  }
  boundaries.push_back(static_cast<std::int64_t>(strings.size()));
  return boundaries;
}

TEST_F(VanillaParquetFileTest, FooterAndPagesFollowTheProfile)
{
  parquet_format::FileMetaData const footer = dbcompiler::io::read_parquet_footer(converted_path());
  std::ifstream file_stream(converted_path(), std::ios::binary);
  std::vector<std::uint8_t> const file{std::istreambuf_iterator<char>(file_stream), {}};
  EXPECT_EQ(footer.version, 2);
  ASSERT_EQ(footer.key_value_metadata.size(), 1u);
  EXPECT_EQ(footer.key_value_metadata[0].key, dbcompiler::io::parquet_profile_key);
  EXPECT_EQ(footer.key_value_metadata[0].value, dbcompiler::io::vanilla_parquet_profile_version);
  EXPECT_EQ(footer.column_orders.size(), column_names.size());
  ASSERT_EQ(footer.row_groups.size(), static_cast<std::size_t>(num_row_groups));

  using parquet_format::CompressionCodec;
  using parquet_format::Encoding;
  struct ExpectedChunk {
    Encoding::type encoding;
    std::optional<CompressionCodec::type> codec;  // unset when the data decides
  };
  std::vector<ExpectedChunk> const expected_chunks = {
    {Encoding::DELTA_BINARY_PACKED, CompressionCodec::SNAPPY},
    {Encoding::DELTA_BINARY_PACKED, CompressionCodec::UNCOMPRESSED},
    {Encoding::DELTA_BINARY_PACKED, CompressionCodec::UNCOMPRESSED},
    {Encoding::RLE_DICTIONARY, std::nullopt},
    {Encoding::RLE_DICTIONARY, std::nullopt},
    {Encoding::RLE_DICTIONARY, std::nullopt},
    {Encoding::DELTA_LENGTH_BYTE_ARRAY, std::nullopt},
    {Encoding::DELTA_LENGTH_BYTE_ARRAY, CompressionCodec::SNAPPY},
    {Encoding::RLE_DICTIONARY, CompressionCodec::SNAPPY},
    {Encoding::RLE_DICTIONARY, CompressionCodec::SNAPPY},
  };
  std::vector<std::vector<std::string> const*> const string_columns = {nullptr,
                                                                       nullptr,
                                                                       nullptr,
                                                                       nullptr,
                                                                       nullptr,
                                                                       &source_->ship_mode,
                                                                       &source_->comment,
                                                                       &source_->mixed,
                                                                       nullptr,
                                                                       &source_->group_name};

  for (std::size_t row_group_idx = 0; row_group_idx < footer.row_groups.size(); ++row_group_idx) {
    parquet_format::RowGroup const& row_group = footer.row_groups[row_group_idx];
    EXPECT_EQ(row_group.num_rows, rows_per_row_group);
    for (std::size_t col_idx = 0; col_idx < column_names.size(); ++col_idx) {
      SCOPED_TRACE(column_names[col_idx] + " in row group " + std::to_string(row_group_idx));
      parquet_format::ColumnMetaData const& meta = row_group.columns[col_idx].meta_data;
      ExpectedChunk const& expected              = expected_chunks[col_idx];
      bool const has_dictionary                  = expected.encoding == Encoding::RLE_DICTIONARY;
      std::span<std::string const> row_group_strings;
      if (string_columns[col_idx] != nullptr) {
        row_group_strings = std::span<std::string const>{*string_columns[col_idx]}.subspan(
          row_group_idx * static_cast<std::size_t>(rows_per_row_group),
          static_cast<std::size_t>(rows_per_row_group));
      }
      std::vector<std::int64_t> const boundaries =
        expected.encoding == Encoding::DELTA_LENGTH_BYTE_ARRAY
          ? string_page_boundaries(row_group_strings)
          : fixed_page_boundaries(rows_per_row_group);
      if (column_names[col_idx] == "comment") {
        // The byte limit, not the row count, ends the comment pages.
        EXPECT_LT(boundaries[1], default_rows_per_page);
      }
      std::vector<Encoding::type> const expected_encodings =
        has_dictionary ? std::vector<Encoding::type>{Encoding::PLAIN, expected.encoding}
                       : std::vector<Encoding::type>{expected.encoding};
      EXPECT_EQ(meta.encodings, expected_encodings);
      if (expected.codec.has_value()) { EXPECT_EQ(meta.codec, *expected.codec); }
      EXPECT_EQ(meta.num_values, rows_per_row_group);
      EXPECT_TRUE(meta.__isset.statistics && meta.statistics.__isset.min_value &&
                  meta.statistics.__isset.max_value);
      EXPECT_EQ(meta.__isset.dictionary_page_offset, has_dictionary);
      std::int64_t const chunk_start =
        has_dictionary ? meta.dictionary_page_offset : meta.data_page_offset;
      EXPECT_EQ(
        chunk_start % static_cast<std::int64_t>(dbcompiler::io::column_chunk_file_alignment), 0);

      std::int64_t page_offset = chunk_start;
      if (has_dictionary) {
        parquet_format::PageHeader header;
        page_offset += read_thrift(file, page_offset, header);
        EXPECT_EQ(header.type, parquet_format::PageType::DICTIONARY_PAGE);
        EXPECT_EQ(header.dictionary_page_header.encoding, Encoding::PLAIN);
        page_offset += header.compressed_page_size;
        EXPECT_EQ(page_offset, meta.data_page_offset);
      }

      // The offset index lists every data page, back to back and starting at its boundary.
      ASSERT_TRUE(row_group.columns[col_idx].__isset.offset_index_offset);
      parquet_format::OffsetIndex offset_index;
      read_thrift(file, row_group.columns[col_idx].offset_index_offset, offset_index);
      std::vector<parquet_format::PageLocation> const& locations = offset_index.page_locations;
      ASSERT_EQ(locations.size() + 1, boundaries.size());
      std::vector<bool> compression_flags;
      for (std::size_t page_idx = 0; page_idx < locations.size(); ++page_idx) {
        parquet_format::PageLocation const& location = locations[page_idx];
        EXPECT_EQ(location.offset, page_offset);
        EXPECT_EQ(location.first_row_index, boundaries[page_idx]);
        parquet_format::PageHeader header;
        std::int64_t const header_bytes = read_thrift(file, location.offset, header);
        ASSERT_EQ(header.type, parquet_format::PageType::DATA_PAGE_V2);
        parquet_format::DataPageHeaderV2 const& data_header = header.data_page_header_v2;
        EXPECT_EQ(data_header.encoding, expected.encoding);
        EXPECT_EQ(data_header.num_values, boundaries[page_idx + 1] - boundaries[page_idx]);
        EXPECT_EQ(data_header.definition_levels_byte_length, 0);
        EXPECT_EQ(data_header.repetition_levels_byte_length, 0);
        EXPECT_TRUE(meta.codec == CompressionCodec::SNAPPY || !data_header.is_compressed);
        EXPECT_EQ(location.compressed_page_size, header_bytes + header.compressed_page_size);
        compression_flags.push_back(data_header.is_compressed);
        page_offset += location.compressed_page_size;
      }
      EXPECT_EQ(page_offset, chunk_start + meta.total_compressed_size);
      if (column_names[col_idx] == "mixed") {
        EXPECT_EQ(compression_flags, (std::vector<bool>{true, false, false}));
      }

      // String chunks carry their character counts per chunk and per page.
      if (string_columns[col_idx] != nullptr) {
        std::vector<std::int64_t> expected_page_chars(locations.size(), 0);
        for (std::size_t page_idx = 0; page_idx < locations.size(); ++page_idx) {
          for (std::int64_t row_idx = boundaries[page_idx]; row_idx < boundaries[page_idx + 1];
               ++row_idx) {
            expected_page_chars[page_idx] += static_cast<std::int64_t>(
              row_group_strings[static_cast<std::size_t>(row_idx)].size());
          }
        }
        EXPECT_EQ(offset_index.unencoded_byte_array_data_bytes, expected_page_chars);
        ASSERT_TRUE(meta.__isset.size_statistics);
        EXPECT_EQ(
          meta.size_statistics.unencoded_byte_array_data_bytes,
          std::accumulate(expected_page_chars.begin(), expected_page_chars.end(), std::int64_t{0}));
      } else {
        EXPECT_FALSE(meta.__isset.size_statistics);
      }
    }
  }
}

TEST_F(VanillaParquetFileTest, PyarrowAndDuckdbReproduceTheSourceFile)
{
#ifdef DBCOMPILER_PYTHON_PATH
  std::string const python = DBCOMPILER_PYTHON_PATH;
  if (std::system(('"' + python + "\" -I -c 'import pyarrow, duckdb' 2> /dev/null").c_str()) != 0) {
    GTEST_SKIP() << python << " lacks pyarrow or DuckDB";
  }
  std::string const check = '"' + python + "\" -I \"" + DBCOMPILER_VANILLA_CHECK_SCRIPT +
                            "\" --readers footer,pyarrow,duckdb \"" + source_path() + "\" \"" +
                            converted_path() + '"';
  EXPECT_EQ(std::system(check.c_str()), 0);
#else
  GTEST_SKIP() << "no Python interpreter was found at configure time";
#endif
}

TEST_F(VanillaParquetFileTest, StringsLongerThanAStringViewSkipTheDictionary)
{
  // Two distinct values in 40 rows pass the cardinality test, but the long one does not fit a
  // StringView, which the dictionary is built from. The chunk is written without a dictionary
  // and keeps every string in full.
  std::string const long_string(70000, 'x');
  std::vector<std::string> values(40);
  for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
    values[row_idx] = row_idx % 10 == 0 ? long_string : "short";
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_cudf_column(values, stream()));
  cudf::table const table{std::move(columns)};
  cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("value").set_nullability(false);
  std::string const source_path    = path("long_strings.parquet");
  std::string const converted_path = path("long_strings.vanilla.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{source_path}, table.view())
      .metadata(std::move(metadata))
      .build(),
    stream());
  ASSERT_EQ(convert_to_vanilla_parquet(source_path, converted_path), 0);

  parquet_format::FileMetaData const footer = dbcompiler::io::read_parquet_footer(converted_path);
  ASSERT_EQ(footer.row_groups.size(), 1u);
  EXPECT_EQ(footer.row_groups[0].columns[0].meta_data.encodings,
            (std::vector<parquet_format::Encoding::type>{
              parquet_format::Encoding::DELTA_LENGTH_BYTE_ARRAY}));
  cudf::io::table_with_metadata const converted = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{converted_path}).build(),
    stream());
  EXPECT_EQ(host_strings(converted.tbl->view().column(0), stream()), values);
}

TEST_F(VanillaParquetFileTest, RejectsFloatingPointColumns)
{
  std::vector<double> const values(100, 1.5);
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_cudf_column(cudf::data_type{cudf::type_id::FLOAT64}, values, stream()));
  cudf::table const table{std::move(columns)};
  std::string const source_path = path("double.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{source_path}, table.view())
      .build(),
    stream());
  EXPECT_NE(convert_to_vanilla_parquet(source_path, path("double.vanilla.parquet")), 0);
  EXPECT_FALSE(std::filesystem::exists(path("double.vanilla.parquet")));
}

// -------------------------------------------------------------------------------------------------
// Reading through the Parquet scan
// -------------------------------------------------------------------------------------------------

/// Catalog schema of the converted table, in file order.
std::vector<dbcompiler::CatalogColumnSchema> table_schema()
{
  return {{"sorted_key", DataType{DataType::INT64}},
          {"random_key", DataType{DataType::INT32}},
          {"price", DataType{DataType::DECIMAL64, 2}},
          {"ship_date", DataType{DataType::DATE}},
          {"quantity", DataType{DataType::INT64}},
          {"ship_mode", DataType{DataType::STRING}},
          {"comment", DataType{DataType::STRING}},
          {"mixed", DataType{DataType::STRING}},
          {"group_key", DataType{DataType::INT64}},
          {"group_name", DataType{DataType::STRING}}};
}

/// CPU NUMA node of the current GPU, where the scan requires its staging memory.
std::optional<dbcompiler::CpuNumaNodeId> gpu_home_node()
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  return dbcompiler::MachineTopology::discover().host_node(dbcompiler::GPUDeviceId{device});
}

/// Expects equal vectors and names the first differing row, without printing whole columns.
template <typename Value>
void expect_equal_rows(std::vector<Value> const& actual, std::vector<Value> const& expected)
{
  ASSERT_EQ(actual.size(), expected.size());
  auto const mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
  EXPECT_TRUE(mismatch.first == actual.end())
    << "first difference at row " << (mismatch.first - actual.begin());
}

/// Expects a scanned row group to hold the source table's rows for the projected columns.
void expect_source_rows(dbcompiler::Table const& table,
                        SourceTable const& source,
                        std::int64_t row_group_idx,
                        std::vector<SizeType> const& projection,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr)
{
  ASSERT_EQ(static_cast<std::int64_t>(table.num_rows()), rows_per_row_group);
  ASSERT_EQ(table.num_columns(), projection.size());
  SizeType const num_rows = table.num_rows();
  auto const first_row    = static_cast<std::size_t>(row_group_idx * rows_per_row_group);
  for (std::size_t output_idx = 0; output_idx < projection.size(); ++output_idx) {
    SCOPED_TRACE(column_names[projection[output_idx]] + " in row group " +
                 std::to_string(row_group_idx));
    Column const* const column = table.column(output_idx);
    EXPECT_EQ(column->pos_list(), nullptr);
    auto const expect_column = [&]<typename Value>(std::vector<Value> const& values) {
      std::vector<Value> const expected(values.begin() + first_row,
                                        values.begin() + first_row + num_rows);
      if constexpr (std::is_same_v<Value, std::string>) {
        expect_equal_rows(dbcompiler::test::read_strings(column, num_rows, stream, mr), expected);
      } else {
        expect_equal_rows(dbcompiler::test::read_column<Value>(column, num_rows, stream), expected);
      }
    };
    switch (projection[output_idx]) {
      case 0: expect_column(source.sorted_key); break;
      case 1: expect_column(source.random_key); break;
      case 2: expect_column(source.price); break;
      case 3: expect_column(source.ship_date); break;
      case 4: expect_column(source.quantity); break;
      case 5: expect_column(source.ship_mode); break;
      case 6: expect_column(source.comment); break;
      case 7: expect_column(source.mixed); break;
      case 8: expect_column(source.group_key); break;
      case 9: expect_column(source.group_name); break;
      default: FAIL() << "unknown column " << projection[output_idx];
    }
  }
}

/// Copies the converted file to `path` with one footer string replaced by another of equal length.
void copy_with_replaced_footer_string(std::string const& source_path,
                                      std::string const& path,
                                      std::string const& old_string,
                                      std::string const& new_string)
{
  ASSERT_EQ(old_string.size(), new_string.size());
  std::ifstream input(source_path, std::ios::binary);
  std::string bytes{std::istreambuf_iterator<char>(input), {}};
  std::size_t const position = bytes.rfind(old_string);
  ASSERT_NE(position, std::string::npos);
  bytes.replace(position, old_string.size(), new_string);
  std::ofstream(path, std::ios::binary) << bytes;
}

class VanillaParquetScanTest : public VanillaParquetFileTest {
 protected:
  void SetUp() override
  {
    VanillaParquetFileTest::SetUp();
    // Each test passes its own cache, or none. Disabling the environment's cache keeps the scan
    // from reserving a production-sized pinned pool of its own.
    ASSERT_EQ(::setenv("DBCOMPILER_IO_CACHE", "0", 1), 0);
    catalog_.register_file_table("table", table_schema(), {converted_path()});
  }

  /// Scans every row group of the table in order and checks each against the source table.
  void scan_and_check(std::vector<SizeType> const& projection,
                      rmm::host_device_async_resource_ref staging,
                      dbcompiler::io::IOCache* cache)
  {
    std::vector<SizeType> row_groups(num_row_groups);
    std::iota(row_groups.begin(), row_groups.end(), SizeType{0});
    dbcompiler::ParquetScanOperator scan{&catalog_,
                                         "table",
                                         projection,
                                         staging,
                                         std::make_shared<dbcompiler::ScanWorkQueue>(row_groups),
                                         cache};
    for (std::int64_t row_group_idx = 0; row_group_idx < num_row_groups; ++row_group_idx) {
      std::unique_ptr<dbcompiler::Table> output;
      dbcompiler::OperatorState const state = scan.execute(nullptr, output, stream(), mr());
      EXPECT_EQ(state,
                row_group_idx + 1 < num_row_groups ? dbcompiler::OperatorState::has_more_output
                                                   : dbcompiler::OperatorState::finished);
      ASSERT_NE(output, nullptr);
      expect_source_rows(*output, *source_, row_group_idx, projection, stream(), mr());
    }
  }

  dbcompiler::Catalog catalog_;
};

TEST_F(VanillaParquetScanTest, CatalogReadsTheProfileFromTheFooter)
{
  dbcompiler::io::FileTableMetadata const& metadata = catalog_.get_file_metadata("table");
  EXPECT_EQ(metadata.format, dbcompiler::io::ParquetFileFormat::vanilla);
  EXPECT_EQ(metadata.num_rows, rows_per_row_group * num_row_groups);
  ASSERT_EQ(metadata.row_groups.size(), static_cast<std::size_t>(num_row_groups));
  for (std::size_t row_group_idx = 0; row_group_idx < metadata.row_groups.size(); ++row_group_idx) {
    std::vector<dbcompiler::io::FileColumnChunkMetadata> const& chunks =
      metadata.row_groups[row_group_idx].column_chunks;
    ASSERT_EQ(chunks.size(), column_names.size());
    EXPECT_TRUE(chunks[0].is_snappy);                              // sorted_key
    EXPECT_FALSE(chunks[1].is_snappy);                             // random_key
    EXPECT_TRUE(chunks[5].has_dictionary);                         // ship_mode
    EXPECT_TRUE(chunks[9].has_dictionary && chunks[9].is_snappy);  // group_name

    // Only string chunks without a dictionary carry character counts, one per page.
    for (std::size_t col_idx = 0; col_idx < chunks.size(); ++col_idx) {
      SCOPED_TRACE(column_names[col_idx]);
      bool const has_chars = column_names[col_idx] == "comment" || column_names[col_idx] == "mixed";
      EXPECT_EQ(chunks[col_idx].page_num_chars.empty(), !has_chars);
    }
    // The comment pages end at the byte limit, so their boundaries depend on the strings.
    std::span<std::string const> const comments =
      std::span<std::string const>{source_->comment}.subspan(
        row_group_idx * static_cast<std::size_t>(rows_per_row_group),
        static_cast<std::size_t>(rows_per_row_group));
    std::vector<std::int64_t> const boundaries = string_page_boundaries(comments);
    std::vector<std::int64_t> expected_page_chars(boundaries.size() - 1, 0);
    for (std::size_t page_idx = 0; page_idx < expected_page_chars.size(); ++page_idx) {
      for (std::int64_t row_idx = boundaries[page_idx]; row_idx < boundaries[page_idx + 1];
           ++row_idx) {
        expected_page_chars[page_idx] +=
          static_cast<std::int64_t>(comments[static_cast<std::size_t>(row_idx)].size());
      }
    }
    EXPECT_EQ(chunks[6].page_num_chars, expected_page_chars);
  }
}

TEST_F(VanillaParquetScanTest, ScanReproducesTheSourceTable)
{
  std::optional<dbcompiler::CpuNumaNodeId> const home = gpu_home_node();
  ASSERT_TRUE(home.has_value());
  dbcompiler::THPHostMemoryResource pinned_mr{*home, std::size_t{2} << 20, true};
  dbcompiler::HostDevicePoolMemoryResource staging_pool{pinned_mr, std::size_t{32} << 20};
  std::vector<SizeType> projection(column_names.size());
  std::iota(projection.begin(), projection.end(), SizeType{0});
  scan_and_check(projection, staging_pool, nullptr);
}

TEST_F(VanillaParquetScanTest, CachedScanReproducesTheSourceTable)
{
  std::optional<dbcompiler::CpuNumaNodeId> const home = gpu_home_node();
  ASSERT_TRUE(home.has_value());
  dbcompiler::THPHostMemoryResource pinned_mr{*home, std::size_t{2} << 20, true};
  dbcompiler::HostDevicePoolMemoryResource staging_pool{pinned_mr, std::size_t{32} << 20};
  dbcompiler::io::IOCacheConfig config;
  config.budget_bytes = std::size_t{256} << 20;
  dbcompiler::io::IOCache cache{config, staging_pool};
  // The second scan finds every chunk and its page layout in the cache. The projection also
  // reorders the columns.
  std::vector<SizeType> const projection = {9, 6, 2, 7, 3, 8};
  scan_and_check(projection, staging_pool, &cache);
  std::size_t const cached_bytes = cache.cached_bytes();
  EXPECT_GT(cached_bytes, 0u);
  scan_and_check(projection, staging_pool, &cache);
  EXPECT_EQ(cache.cached_bytes(), cached_bytes);
}

TEST_F(VanillaParquetScanTest, RegistrationRejectsAnotherProfileVersion)
{
  std::string const other_version_path = path("other_version.parquet");
  ASSERT_NO_FATAL_FAILURE(
    copy_with_replaced_footer_string(converted_path(),
                                     other_version_path,
                                     dbcompiler::io::vanilla_parquet_profile_version,
                                     "vanilla-gpu-0"));
  dbcompiler::Catalog catalog;
  try {
    catalog.register_file_table("table", table_schema(), {other_version_path});
    FAIL() << "expected the profile version to be rejected";
  } catch (LogicError const& error) {
    EXPECT_NE(std::string{error.what()}.find("unsupported dbcompiler.parquet_profile"),
              std::string::npos);
  }
}

TEST_F(VanillaParquetScanTest, RegistrationRejectsFilesFromOtherWriters)
{
  dbcompiler::Catalog catalog;
  EXPECT_THROW(catalog.register_file_table("table", table_schema(), {source_path()}),
               NotImplementedError);
}

}  // namespace
