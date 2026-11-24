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

// Host-side encoders for the page bodies of the vanilla Parquet profile, whose page layouts
// parquet_page_decode.hpp describes. Each function returns the encoded values of one data or
// dictionary page, before any compression, exactly as the bytes appear in a standard Parquet file.

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace dbcompiler::io {

/// Values per mini-block in every DELTA_BINARY_PACKED stream the profile writes.
inline constexpr std::int64_t delta_values_per_miniblock = 32;

/**
 * @brief Encodes integers as a Parquet `DELTA_BINARY_PACKED` stream.
 *
 * The stream holds a header with the block size, the number of mini-blocks per block, the value
 * count and the first value, then one block per `block_size` differences between neighbouring
 * values. Each block stores its smallest difference and packs every difference minus that minimum
 * into mini-blocks of 32 values, each with its own bit width.
 *
 * @tparam Value `int32_t` or `int64_t`.
 *
 * @param[in] values     Values of one page.
 * @param[in] block_size Differences per block. Must be a positive multiple of 128.
 *
 * @return The encoded stream.
 *
 * @throw LogicError if `block_size` is not a positive multiple of 128.
 */
template <typename Value>
[[nodiscard]] std::vector<std::uint8_t> encode_delta_binary_packed(std::span<Value const> values,
                                                                   std::int64_t block_size);

/**
 * @brief Encodes dictionary codes as the body of an `RLE_DICTIONARY` data page that uses a single
 * bit-packed run.
 *
 * The body is one byte holding the bit width, the run header, and the codes packed LSB-first. The
 * run covers all values, padded with zero codes to a multiple of eight.
 *
 * @param[in] codes     Dictionary codes of one page.
 * @param[in] bit_width Bits per code, from 0 to 32. Every code must fit in it.
 *
 * @return The encoded page body.
 *
 * @throw LogicError if `bit_width` is out of range or a code does not fit in it.
 */
[[nodiscard]] std::vector<std::uint8_t> encode_bitpacked_dictionary_codes(
  std::span<std::uint32_t const> codes, int bit_width);

/**
 * @brief Encodes strings as a Parquet `DELTA_LENGTH_BYTE_ARRAY` stream: every length as one
 * `DELTA_BINARY_PACKED` stream, followed by all string bytes back to back.
 *
 * @param[in] strings    Strings of one page.
 * @param[in] block_size Block size of the length stream, as for `encode_delta_binary_packed`.
 *
 * @return The encoded stream.
 *
 * @throw LogicError if `block_size` is invalid or a string is longer than `INT32_MAX` bytes.
 */
[[nodiscard]] std::vector<std::uint8_t> encode_delta_length_byte_array(
  std::span<std::string_view const> strings, std::int64_t block_size);

/**
 * @brief Encodes integers as Parquet `PLAIN` values, the layout every numeric dictionary page must
 * use: each value in little-endian byte order at its own width.
 *
 * @tparam Value `int32_t` or `int64_t`.
 *
 * @param[in] values Values of one page.
 *
 * @return The encoded page body.
 */
template <typename Value>
[[nodiscard]] std::vector<std::uint8_t> encode_plain_integers(std::span<Value const> values);

/**
 * @brief Encodes strings as Parquet `PLAIN` byte arrays, the layout every string dictionary page
 * must use: a 4-byte little-endian length before the bytes of each string.
 *
 * @param[in] strings Strings of one page.
 *
 * @return The encoded page body.
 *
 * @throw LogicError if a string is longer than `INT32_MAX` bytes.
 */
[[nodiscard]] std::vector<std::uint8_t> encode_plain_byte_array(
  std::span<std::string_view const> strings);

}  // namespace dbcompiler::io
