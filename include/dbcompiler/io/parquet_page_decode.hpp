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

// GPU decoders for the page bodies of the GPU-friendly Parquet v2 profile. A column chunk without a
// dictionary stores integers as DELTA_BINARY_PACKED pages and strings as DELTA_LENGTH_BYTE_ARRAY
// pages, with one delta block of values or lengths per page. A chunk with a dictionary starts with
// a PLAIN dictionary page, and each of its RLE_DICTIONARY data pages holds its codes as one
// bit-packed run.
//
// Each decoder takes the pages of one column chunk, or of several chunks that share an output,
// already on the device and already decompressed, and decodes all of them in one kernel launch.
// Every page writes straight into its own slice of the output.
//
// The decoders accept only the profile's layouts, not every layout the Parquet specification
// allows. A page outside the profile is reported, never decoded wrongly.

#include <dbcompiler/table/column.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>

namespace dbcompiler::io {

/**
 * @brief Describes one page for a page decoder: where its encoded values are on the device and
 * where its decoded values go.
 *
 * Descriptors live in device memory, one per page, in page order. The host builds them from the
 * footer and the page headers.
 */
struct ParquetPageDescriptor {
  /// Device pointer to the page's encoded values. For a version 2 data page of a required column
  /// this is the whole decompressed page body. Any byte alignment is allowed.
  std::uint8_t const* body;
  std::int64_t body_bytes;  ///< Size of the encoded values. They must fill it exactly.
  std::int64_t first_row;   ///< Output position of the page's first value.
  /// String pages only: output position of the page's first character, which is the number of
  /// characters in all earlier pages of the output.
  std::int64_t first_char;
  std::int64_t num_chars;   ///< String pages only: number of characters in the page.
  std::int32_t num_values;  ///< Number of values in the page.
};

/// Problems a page decoder can find in a page. Each is one bit of `ParquetDecodeStatus`.
enum class ParquetDecodeError : std::uint32_t {
  /// A header field is cut off by the end of the body or does not fit in 64 bits, or the first
  /// value of a delta stream does not fit in the value type.
  malformed_header = 1u << 0,
  /// The value count in the page body differs from the descriptor's.
  value_count_mismatch = 1u << 1,
  /// The page is valid Parquet but uses a layout the profile never writes, such as a delta stream
  /// with several blocks or dictionary codes in several runs.
  unsupported_layout = 1u << 2,
  /// The encoded values end before or after the end of the body.
  body_size_mismatch = 1u << 3,
  /// A bit width is wider than the value type.
  bit_width_too_wide = 1u << 4,
  /// A string length is negative or longer than the 65,535 bytes a dbcompiler string can hold.
  invalid_string_length = 1u << 5,
  /// The characters in a string page differ from the descriptor's count.
  char_count_mismatch = 1u << 6,
  /// A dictionary code is not smaller than the dictionary size.
  code_out_of_range = 1u << 7,
  /// String page descriptors do not cover the output rows and characters back to back.
  page_layout_mismatch = 1u << 8,
};

/**
 * @brief Collects the errors that page decoders find, so a decode can run without waiting for the
 * device.
 *
 * Decoders record every problem in a device-side word and keep going. Pages with a problem leave
 * their output slice undefined. The caller checks the word once, at a point where it waits for the
 * stream anyway.
 */
class ParquetDecodeStatus {
 public:
  /**
   * @brief Allocates the error word and clears it on `stream`.
   *
   * @param[in] stream Stream the decoders using this status run on.
   * @param[in] mr     Memory resource for the error word.
   */
  ParquetDecodeStatus(cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  /// Device pointer to the error word, a bitwise OR of `ParquetDecodeError` values.
  [[nodiscard]] std::uint32_t* data() { return flags_.data(); }

  /**
   * @brief Waits for `stream` and throws if any decoder recorded an error.
   *
   * @param[in] stream Stream the decoders ran on.
   *
   * @throw NotImplementedError if the only problem is a layout outside the profile.
   * @throw LogicError for any other problem.
   */
  void throw_if_failed(cuda::stream_ref stream) const;

 private:
  rmm::device_scalar<std::uint32_t> flags_;
};

/**
 * @brief Decodes `DELTA_BINARY_PACKED` integer pages.
 *
 * Each page must hold a single delta block whose mini-blocks have 32 values, which is what the
 * profile writes. Value `i` of a page is written to `output[first_row + i]`.
 *
 * @tparam Value `int32_t` or `int64_t`, matching the column's physical Parquet type.
 *
 * @param[in] pages     Device array of `num_pages` page descriptors.
 * @param[in] num_pages Number of pages.
 * @param[out] output   Device array receiving the decoded values.
 * @param[in,out] status Receives any problem found in a page.
 * @param[in] stream    Stream to run on.
 */
template <typename Value>
void decode_delta_binary_packed_pages(ParquetPageDescriptor const* pages,
                                      std::int32_t num_pages,
                                      Value* output,
                                      ParquetDecodeStatus& status,
                                      cuda::stream_ref stream);

/**
 * @brief Decodes the dictionary codes of `RLE_DICTIONARY` data pages.
 *
 * Each page must hold its codes as a single bit-packed run, which is what the profile writes. Code
 * `i` of a page is written to `codes[first_row + i]`, so the result can serve directly as the
 * position list of a dictionary column.
 *
 * @param[in] pages           Device array of `num_pages` page descriptors.
 * @param[in] num_pages       Number of pages.
 * @param[in] rows_per_page   Largest value count of any page.
 * @param[in] dictionary_size Number of dictionary entries. Every code must be smaller.
 * @param[out] codes          Device array receiving the decoded codes.
 * @param[in,out] status      Receives any problem found in a page.
 * @param[in] stream          Stream to run on.
 */
void decode_dictionary_code_pages(ParquetPageDescriptor const* pages,
                                  std::int32_t num_pages,
                                  std::int32_t rows_per_page,
                                  std::int32_t dictionary_size,
                                  SizeType* codes,
                                  ParquetDecodeStatus& status,
                                  cuda::stream_ref stream);

/**
 * @brief Decodes `DELTA_LENGTH_BYTE_ARRAY` string pages into a string column.
 *
 * The pages must cover the output back to back: the first page starts at row 0 and character 0,
 * and each later page starts where the previous one ends, with `num_rows` rows and `num_chars`
 * characters in total. The lengths inside each page follow the same delta block rules as
 * `decode_delta_binary_packed_pages`.
 *
 * @param[in] pages     Device array of `num_pages` page descriptors.
 * @param[in] num_pages Number of pages.
 * @param[in] num_rows  Total number of strings.
 * @param[in] num_chars Total number of characters.
 * @param[in,out] status Receives any problem found in a page. It is checked before the column is
 *                      built, so this call waits for the stream.
 * @param[in] stream    Stream to run on.
 * @param[in] mr        Memory resource for the column.
 *
 * @return The decoded string column.
 *
 * @throw NotImplementedError or LogicError as `ParquetDecodeStatus::throw_if_failed` does.
 */
[[nodiscard]] ColumnContents decode_delta_length_byte_array_column(
  ParquetPageDescriptor const* pages,
  std::int32_t num_pages,
  SizeType num_rows,
  std::int64_t num_chars,
  ParquetDecodeStatus& status,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Decodes `PLAIN` byte-array pages, the layout of string dictionary pages, into a string
 * column.
 *
 * Several pages, such as the dictionary pages of all row groups of one column, decode in one call.
 * They must cover the output back to back as for `decode_delta_length_byte_array_column`. A
 * page's character count is its body size minus four bytes per string.
 *
 * @param[in] pages     Device array of `num_pages` page descriptors.
 * @param[in] num_pages Number of pages.
 * @param[in] num_rows  Total number of strings.
 * @param[in] num_chars Total number of characters.
 * @param[in,out] status Receives any problem found in a page. It is checked before the column is
 *                      built, so this call waits for the stream.
 * @param[in] stream    Stream to run on.
 * @param[in] mr        Memory resource for the column.
 *
 * @return The decoded string column.
 *
 * @throw LogicError as `ParquetDecodeStatus::throw_if_failed` does.
 */
[[nodiscard]] ColumnContents decode_plain_byte_array_column(ParquetPageDescriptor const* pages,
                                                            std::int32_t num_pages,
                                                            SizeType num_rows,
                                                            std::int64_t num_chars,
                                                            ParquetDecodeStatus& status,
                                                            cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr);

}  // namespace dbcompiler::io
