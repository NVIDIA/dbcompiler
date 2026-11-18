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

// Round trips through the host reference encoders in parquet_page_encode.hpp and the GPU page
// decoders in parquet_page_decode.hpp, covering the corners the geometry probe checked with vanilla
// readers: bit widths 0, 32 and 64, wrapping differences, last pages of 1 and 1,000 values, and
// full pages. Every page body sits at an odd byte offset between filler bytes, so a decoder that
// depends on alignment or reads past a body produces wrong values.

#include "test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/parquet_page_decode.hpp>
#include <dbcompiler/io/parquet_page_encode.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::ColumnContents;
using dbcompiler::LogicError;
using dbcompiler::NotImplementedError;
using dbcompiler::SizeType;
using dbcompiler::io::ParquetDecodeStatus;
using dbcompiler::io::ParquetPageDescriptor;

constexpr std::int64_t profile_rows_per_page = 32768;
constexpr std::uint8_t filler_byte           = 0xA5;

/// One encoded page on the host and the output slice it decodes into.
struct HostPage {
  std::vector<std::uint8_t> body;
  std::int64_t first_row  = 0;
  std::int32_t num_values = 0;
  std::int64_t first_char = 0;
  std::int64_t num_chars  = 0;
};

/// Copies page bodies into one device buffer, each after 1 to 3 filler bytes and followed by more
/// filler, and builds the device descriptors that point at them.
class DevicePages {
 public:
  DevicePages(std::vector<HostPage> const& pages,
              cuda::stream_ref stream,
              rmm::device_async_resource_ref mr)
  {
    std::vector<std::uint8_t> bytes;
    std::vector<std::size_t> body_offsets;
    for (std::size_t page_idx = 0; page_idx < pages.size(); ++page_idx) {
      bytes.resize(bytes.size() + 1 + page_idx % 3, filler_byte);
      body_offsets.push_back(bytes.size());
      bytes.insert(bytes.end(), pages[page_idx].body.begin(), pages[page_idx].body.end());
    }
    bytes.resize(bytes.size() + 7, filler_byte);
    bytes_ = std::make_unique<rmm::device_buffer>(bytes.data(), bytes.size(), stream, mr);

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

 private:
  std::unique_ptr<rmm::device_buffer> bytes_;
  std::unique_ptr<rmm::device_buffer> descriptors_;
  std::int32_t num_pages_ = 0;
};

/// The profile's block size for a page size: one block covering every difference of a full page.
std::int64_t profile_block_size(std::int64_t rows_per_page)
{ return dbcompiler::align_up(std::max<std::int64_t>(rows_per_page, 1), 128); }

template <typename Value>
std::vector<HostPage> make_delta_pages(std::vector<Value> const& values,
                                       std::int64_t rows_per_page,
                                       std::int64_t block_size)
{
  std::vector<HostPage> pages;
  std::int64_t const num_rows = static_cast<std::int64_t>(values.size());
  for (std::int64_t first_row = 0; first_row < num_rows; first_row += rows_per_page) {
    std::int64_t const num_values = std::min(rows_per_page, num_rows - first_row);
    HostPage page;
    page.body = dbcompiler::io::encode_delta_binary_packed(
      std::span<Value const>{values.data() + first_row, static_cast<std::size_t>(num_values)},
      block_size);
    page.first_row  = first_row;
    page.num_values = static_cast<std::int32_t>(num_values);
    pages.push_back(std::move(page));
  }
  return pages;
}

std::vector<HostPage> make_code_pages(std::vector<std::uint32_t> const& codes,
                                      std::int64_t rows_per_page,
                                      int bit_width)
{
  std::vector<HostPage> pages;
  std::int64_t const num_rows = static_cast<std::int64_t>(codes.size());
  for (std::int64_t first_row = 0; first_row < num_rows; first_row += rows_per_page) {
    std::int64_t const num_values = std::min(rows_per_page, num_rows - first_row);
    HostPage page;
    page.body = dbcompiler::io::encode_bitpacked_dictionary_codes(
      std::span<std::uint32_t const>{codes.data() + first_row,
                                     static_cast<std::size_t>(num_values)},
      bit_width);
    page.first_row  = first_row;
    page.num_values = static_cast<std::int32_t>(num_values);
    pages.push_back(std::move(page));
  }
  return pages;
}

enum class StringEncoding { delta_length, plain };

/// Splits strings into pages of `rows_per_page`, with the character positions a reader takes from
/// the size statistics.
std::vector<HostPage> make_string_pages(std::vector<std::string> const& strings,
                                        std::int64_t rows_per_page,
                                        StringEncoding encoding)
{
  std::vector<HostPage> pages;
  std::int64_t const num_rows = static_cast<std::int64_t>(strings.size());
  std::int64_t first_char     = 0;
  for (std::int64_t first_row = 0; first_row < num_rows; first_row += rows_per_page) {
    std::int64_t const num_values = std::min(rows_per_page, num_rows - first_row);
    std::vector<std::string_view> views(strings.begin() + first_row,
                                        strings.begin() + first_row + num_values);
    HostPage page;
    page.body =
      encoding == StringEncoding::delta_length
        ? dbcompiler::io::encode_delta_length_byte_array(views, profile_block_size(rows_per_page))
        : dbcompiler::io::encode_plain_byte_array(views);
    page.first_row  = first_row;
    page.num_values = static_cast<std::int32_t>(num_values);
    page.first_char = first_char;
    for (std::string_view const view : views) {
      page.num_chars += static_cast<std::int64_t>(view.size());
    }
    first_char += page.num_chars;
    pages.push_back(std::move(page));
  }
  return pages;
}

std::int64_t total_chars(std::vector<std::string> const& strings)
{
  std::int64_t num_chars = 0;
  for (std::string const& string : strings) {
    num_chars += static_cast<std::int64_t>(string.size());
  }
  return num_chars;
}

/// Row counts that end the last page after 1,000 values, after 1 value, and exactly on a page.
std::vector<std::int64_t> profile_row_counts()
{
  return {
    2 * profile_rows_per_page + 1000, 2 * profile_rows_per_page + 1, 2 * profile_rows_per_page};
}

class ParquetPageDecodeTest : public dbcompiler::test::TestWithRmm {
 protected:
  template <typename Value>
  std::vector<Value> decode_delta(std::vector<HostPage> const& pages, std::int64_t num_rows)
  {
    DevicePages const device_pages(pages, stream(), mr());
    rmm::device_buffer output(num_rows * sizeof(Value), stream(), mr());
    ParquetDecodeStatus status(stream(), mr());
    dbcompiler::io::decode_delta_binary_packed_pages(device_pages.data(),
                                                     device_pages.size(),
                                                     static_cast<Value*>(output.data()),
                                                     status,
                                                     stream());
    status.throw_if_failed(stream());
    std::vector<Value> host(num_rows);
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      host.data(), output.data(), output.size(), cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
    return host;
  }

  template <typename Value>
  void expect_delta_round_trip(std::vector<Value> const& values,
                               std::int64_t rows_per_page = profile_rows_per_page)
  {
    std::vector<HostPage> const pages =
      make_delta_pages(values, rows_per_page, profile_block_size(rows_per_page));
    std::vector<Value> const decoded =
      decode_delta<Value>(pages, static_cast<std::int64_t>(values.size()));
    ASSERT_EQ(decoded.size(), values.size());
    for (std::size_t row_idx = 0; row_idx < values.size(); ++row_idx) {
      ASSERT_EQ(decoded[row_idx], values[row_idx]) << "row " << row_idx;
    }
  }

  std::vector<SizeType> decode_codes(std::vector<HostPage> const& pages,
                                     std::int64_t num_rows,
                                     std::int32_t rows_per_page,
                                     std::int32_t dictionary_size)
  {
    DevicePages const device_pages(pages, stream(), mr());
    rmm::device_buffer output(num_rows * sizeof(SizeType), stream(), mr());
    ParquetDecodeStatus status(stream(), mr());
    dbcompiler::io::decode_dictionary_code_pages(device_pages.data(),
                                                 device_pages.size(),
                                                 rows_per_page,
                                                 dictionary_size,
                                                 static_cast<SizeType*>(output.data()),
                                                 status,
                                                 stream());
    status.throw_if_failed(stream());
    std::vector<SizeType> host(num_rows);
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      host.data(), output.data(), output.size(), cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
    return host;
  }

  std::vector<std::string> decode_strings(std::vector<HostPage> const& pages,
                                          std::int64_t num_rows,
                                          std::int64_t num_chars,
                                          StringEncoding encoding)
  {
    DevicePages const device_pages(pages, stream(), mr());
    ParquetDecodeStatus status(stream(), mr());
    ColumnContents contents =
      encoding == StringEncoding::delta_length
        ? dbcompiler::io::decode_delta_length_byte_array_column(device_pages.data(),
                                                                device_pages.size(),
                                                                static_cast<SizeType>(num_rows),
                                                                num_chars,
                                                                status,
                                                                stream(),
                                                                mr())
        : dbcompiler::io::decode_plain_byte_array_column(device_pages.data(),
                                                         device_pages.size(),
                                                         static_cast<SizeType>(num_rows),
                                                         num_chars,
                                                         status,
                                                         stream(),
                                                         mr());
    Column const column(std::move(contents));
    return dbcompiler::test::read_strings(&column, static_cast<SizeType>(num_rows), stream(), mr());
  }

  void expect_string_round_trip(std::vector<std::string> const& strings,
                                std::int64_t rows_per_page,
                                StringEncoding encoding)
  {
    std::vector<HostPage> const pages      = make_string_pages(strings, rows_per_page, encoding);
    std::vector<std::string> const decoded = decode_strings(
      pages, static_cast<std::int64_t>(strings.size()), total_chars(strings), encoding);
    ASSERT_EQ(decoded.size(), strings.size());
    for (std::size_t row_idx = 0; row_idx < strings.size(); ++row_idx) {
      ASSERT_EQ(decoded[row_idx], strings[row_idx]) << "row " << row_idx;
    }
  }
};

template <typename Value>
std::vector<Value> uniform_values(std::int64_t num_rows, Value low, Value high, std::uint64_t seed)
{
  std::mt19937_64 generator(seed);
  std::uniform_int_distribution<Value> distribution(low, high);
  std::vector<Value> values(num_rows);
  for (Value& value : values) {
    value = distribution(generator);
  }
  return values;
}

template <typename Value>
std::vector<Value> full_range_values(std::int64_t num_rows, std::uint64_t seed)
{
  return uniform_values<Value>(
    num_rows, std::numeric_limits<Value>::min(), std::numeric_limits<Value>::max(), seed);
}

/// Strings of 0 to 40 bytes, so most are short enough to live inline in a StringView, with every
/// 97th string between 100 and 2,000 bytes.
std::vector<std::string> random_strings(std::int64_t num_rows, std::uint64_t seed)
{
  std::mt19937_64 generator(seed);
  std::uniform_int_distribution<int> short_length(0, 40);
  std::uniform_int_distribution<int> long_length(100, 2000);
  std::uniform_int_distribution<int> letter('a', 'z');
  std::vector<std::string> strings(num_rows);
  for (std::int64_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    int const length = row_idx % 97 == 0 ? long_length(generator) : short_length(generator);
    strings[row_idx].resize(length);
    for (char& character : strings[row_idx]) {
      character = static_cast<char>(letter(generator));
    }
  }
  return strings;
}

// --- DELTA_BINARY_PACKED ------------------------------------------------------------------------

TEST_F(ParquetPageDecodeTest, DeltaInt32FullRangeWrapsAt32Bits)
{
  // Neighbours anywhere in the int32 range give differences that need every bit of the type.
  for (std::int64_t const num_rows : profile_row_counts()) {
    SCOPED_TRACE(num_rows);
    expect_delta_round_trip(full_range_values<std::int32_t>(num_rows, num_rows));
  }
}

TEST_F(ParquetPageDecodeTest, DeltaInt64FullRangeWrapsAt64Bits)
{
  for (std::int64_t const num_rows : profile_row_counts()) {
    SCOPED_TRACE(num_rows);
    expect_delta_round_trip(full_range_values<std::int64_t>(num_rows, num_rows));
  }
}

TEST_F(ParquetPageDecodeTest, DeltaConstantStepsUseWidthZero)
{
  std::int64_t const num_rows = 2 * profile_rows_per_page + 1000;
  std::vector<std::int32_t> int32_values(num_rows);
  std::vector<std::int64_t> int64_values(num_rows);
  for (std::int64_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    int32_values[row_idx] = static_cast<std::int32_t>(-500 + 7 * row_idx);
    int64_values[row_idx] = (std::int64_t{1} << 40) - 3 * row_idx;
  }
  std::vector<std::uint8_t> const first_page = dbcompiler::io::encode_delta_binary_packed(
    std::span<std::int32_t const>{int32_values.data(), profile_rows_per_page},
    profile_rows_per_page);
  // Header, minimum difference and one zero width byte per mini-block, with no payload at all.
  EXPECT_LT(first_page.size(), 1100u);
  expect_delta_round_trip(int32_values);
  expect_delta_round_trip(int64_values);
}

TEST_F(ParquetPageDecodeTest, DeltaSortedKeysAndMixedWidths)
{
  // Sorted keys with gaps of 1 to 4, like an order key, then stretches whose mini-blocks need
  // different widths: constant, narrow noise, and occasional jumps across the int64 range.
  std::int64_t const num_rows = 3 * profile_rows_per_page + 1000;
  std::mt19937_64 generator(42);
  std::vector<std::int64_t> sorted_keys(num_rows);
  std::int64_t key = 1;
  for (std::int64_t& value : sorted_keys) {
    key += 1 + static_cast<std::int64_t>(generator() % 4);
    value = key;
  }
  expect_delta_round_trip(sorted_keys);

  std::vector<std::int64_t> mixed(num_rows);
  for (std::int64_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    std::int64_t const stretch = (row_idx / 700) % 4;
    if (stretch == 0) {
      mixed[row_idx] = 123;
    } else if (stretch == 1) {
      mixed[row_idx] = static_cast<std::int64_t>(generator() % 1000) - 500;
    } else if (stretch == 2) {
      mixed[row_idx] = row_idx % 1000 == 0 ? static_cast<std::int64_t>(generator()) : row_idx;
    } else {
      mixed[row_idx] = row_idx % 2 == 0 ? std::numeric_limits<std::int64_t>::min()
                                        : std::numeric_limits<std::int64_t>::max();
    }
  }
  expect_delta_round_trip(mixed);
}

TEST_F(ParquetPageDecodeTest, DeltaSmallPagesAndRoundBoundaries)
{
  // Value counts around the 32-value mini-block and the 1,024-value round, in pages of several
  // sizes, including pages with one and two values.
  for (std::int64_t const num_rows : {1, 2, 32, 33, 34, 1024, 1025, 1026, 2049, 5000}) {
    SCOPED_TRACE(num_rows);
    expect_delta_round_trip(full_range_values<std::int32_t>(num_rows, 7 + num_rows));
    expect_delta_round_trip(full_range_values<std::int64_t>(num_rows, 11 + num_rows), 1000);
  }
  expect_delta_round_trip(uniform_values<std::int32_t>(100000, -1000, 1000, 3), 4096);
}

TEST_F(ParquetPageDecodeTest, DeltaRejectsSeveralBlocksPerPage)
{
  // The common writer geometry of 128-value blocks needs a sequential walk the profile avoids.
  std::vector<std::int32_t> const values = full_range_values<std::int32_t>(1000, 5);
  std::vector<HostPage> const pages      = make_delta_pages(values, 1000, 128);
  EXPECT_THROW(decode_delta<std::int32_t>(pages, 1000), NotImplementedError);
}

TEST_F(ParquetPageDecodeTest, DeltaRejectsMismatchedPages)
{
  std::vector<std::int64_t> const values = full_range_values<std::int64_t>(5000, 9);
  std::vector<HostPage> const pages      = make_delta_pages(values, 5000, 5120);

  std::vector<HostPage> wrong_count = pages;
  wrong_count[0].num_values -= 1;
  EXPECT_THROW(decode_delta<std::int64_t>(wrong_count, 5000), LogicError);

  std::vector<HostPage> truncated = pages;
  truncated[0].body.pop_back();
  EXPECT_THROW(decode_delta<std::int64_t>(truncated, 5000), LogicError);

  std::vector<HostPage> trailing_byte = pages;
  trailing_byte[0].body.push_back(0);
  EXPECT_THROW(decode_delta<std::int64_t>(trailing_byte, 5000), LogicError);
}

// --- RLE_DICTIONARY codes -----------------------------------------------------------------------

TEST_F(ParquetPageDecodeTest, DictionaryCodesAtManyWidths)
{
  for (int const bit_width : {0, 1, 3, 6, 12, 17, 31}) {
    for (std::int64_t const num_rows : profile_row_counts()) {
      SCOPED_TRACE(testing::Message() << "width " << bit_width << " rows " << num_rows);
      // Width 31 cannot use all 2^31 codes, since the dictionary size is an int32.
      std::int64_t const dictionary_size = std::min<std::int64_t>(
        std::int64_t{1} << bit_width, std::numeric_limits<std::int32_t>::max());
      std::vector<std::uint32_t> const codes = uniform_values<std::uint32_t>(
        num_rows, 0, static_cast<std::uint32_t>(dictionary_size - 1), bit_width + num_rows);
      std::vector<HostPage> const pages = make_code_pages(codes, profile_rows_per_page, bit_width);
      std::vector<SizeType> const decoded = decode_codes(
        pages, num_rows, profile_rows_per_page, static_cast<std::int32_t>(dictionary_size));
      ASSERT_TRUE(std::equal(codes.begin(), codes.end(), decoded.begin(), decoded.end()));
    }
  }
}

TEST_F(ParquetPageDecodeTest, DictionaryCodesRejectBadPages)
{
  std::vector<std::uint32_t> const codes = uniform_values<std::uint32_t>(5000, 0, 99, 1);
  std::vector<HostPage> const pages      = make_code_pages(codes, 4096, 7);
  EXPECT_NO_THROW(decode_codes(pages, 5000, 4096, 100));
  EXPECT_THROW(decode_codes(pages, 5000, 4096, 99), LogicError);

  // A run-length run is valid Parquet, but the profile never writes one.
  HostPage run_length_page;
  run_length_page.body       = {7, static_cast<std::uint8_t>(16 << 1), 5};
  run_length_page.num_values = 16;
  EXPECT_THROW(decode_codes({run_length_page}, 16, 4096, 100), NotImplementedError);

  std::vector<HostPage> truncated = pages;
  truncated[1].body.pop_back();
  EXPECT_THROW(decode_codes(truncated, 5000, 4096, 100), LogicError);
}

// --- DELTA_LENGTH_BYTE_ARRAY --------------------------------------------------------------------

TEST_F(ParquetPageDecodeTest, DeltaLengthStringsRoundTrip)
{
  for (std::int64_t const num_rows : profile_row_counts()) {
    SCOPED_TRACE(num_rows);
    expect_string_round_trip(
      random_strings(num_rows, num_rows), profile_rows_per_page, StringEncoding::delta_length);
  }
  expect_string_round_trip(random_strings(10000, 1), 1000, StringEncoding::delta_length);
  expect_string_round_trip({"", "", ""}, 2, StringEncoding::delta_length);
  expect_string_round_trip({"only"}, profile_rows_per_page, StringEncoding::delta_length);
}

TEST_F(ParquetPageDecodeTest, DeltaLengthStringsRejectBadPages)
{
  std::vector<std::string> const strings = random_strings(3000, 2);
  std::int64_t const num_chars           = total_chars(strings);
  std::vector<HostPage> const pages =
    make_string_pages(strings, 1000, StringEncoding::delta_length);

  std::vector<HostPage> wrong_chars = pages;
  wrong_chars[1].num_chars += 1;
  wrong_chars[2].first_char += 1;
  EXPECT_THROW(decode_strings(wrong_chars, 3000, num_chars + 1, StringEncoding::delta_length),
               LogicError);

  std::vector<HostPage> gap = pages;
  gap.erase(gap.begin() + 1);
  EXPECT_THROW(decode_strings(gap, 3000, num_chars, StringEncoding::delta_length), LogicError);

  // dbcompiler strings hold at most 65,535 bytes.
  std::vector<std::string> const too_long = {"a", std::string(70000, 'b')};
  EXPECT_THROW(decode_strings(make_string_pages(too_long, 1000, StringEncoding::delta_length),
                              2,
                              total_chars(too_long),
                              StringEncoding::delta_length),
               LogicError);
}

// --- PLAIN byte arrays --------------------------------------------------------------------------

TEST_F(ParquetPageDecodeTest, PlainByteArrayDictionaryPagesRoundTrip)
{
  // Several dictionary pages of different sizes decode in one launch, as the dictionaries of all
  // row groups of a column would.
  std::vector<std::string> const strings = random_strings(7000, 4);
  std::vector<HostPage> pages;
  std::int64_t first_row  = 0;
  std::int64_t first_char = 0;
  for (std::int64_t const page_rows : {1, 3000, 0, 2500, 1499}) {
    std::vector<std::string_view> views(strings.begin() + first_row,
                                        strings.begin() + first_row + page_rows);
    HostPage page;
    page.body       = dbcompiler::io::encode_plain_byte_array(views);
    page.first_row  = first_row;
    page.num_values = static_cast<std::int32_t>(page_rows);
    page.first_char = first_char;
    page.num_chars  = static_cast<std::int64_t>(page.body.size()) - 4 * page_rows;
    first_row += page_rows;
    first_char += page.num_chars;
    pages.push_back(std::move(page));
  }
  std::vector<std::string> const decoded =
    decode_strings(pages, first_row, first_char, StringEncoding::plain);
  EXPECT_EQ(decoded, strings);
}

TEST_F(ParquetPageDecodeTest, PlainByteArrayRejectsBadPages)
{
  std::vector<std::string> const strings = random_strings(500, 5);
  std::vector<HostPage> const pages      = make_string_pages(strings, 500, StringEncoding::plain);
  std::vector<HostPage> truncated        = pages;
  truncated[0].body.pop_back();
  truncated[0].num_chars -= 1;
  EXPECT_THROW(decode_strings(truncated, 500, total_chars(strings) - 1, StringEncoding::plain),
               LogicError);
}

}  // namespace
