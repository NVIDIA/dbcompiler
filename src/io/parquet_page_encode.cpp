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

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/parquet_page_encode.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace dbcompiler::io {

namespace {

using Bytes = std::vector<std::uint8_t>;

void append_uleb128(Bytes& out, std::uint64_t value)
{
  while (value >= 0x80) {
    out.push_back(static_cast<std::uint8_t>(value | 0x80));
    value >>= 7;
  }
  out.push_back(static_cast<std::uint8_t>(value));
}

void append_zigzag(Bytes& out, std::int64_t value)
{
  append_uleb128(
    out, (static_cast<std::uint64_t>(value) << 1) ^ static_cast<std::uint64_t>(value >> 63));
}

void append_le_u32(Bytes& out, std::uint32_t value)
{
  std::uint8_t bytes[sizeof(value)];
  std::memcpy(bytes, &value, sizeof(value));
  out.insert(out.end(), bytes, bytes + sizeof(value));
}

// Packs values LSB-first, the bit order of Parquet's bit-packed runs and delta mini-blocks.
class BitPacker {
 public:
  explicit BitPacker(Bytes& out) : out_(out) {}

  void append(std::uint64_t value, int bit_width)
  {
    // Feed at most 32 bits at a time so the 64-bit accumulator, which holds fewer than 8 pending
    // bits between calls, never overflows.
    while (bit_width > 0) {
      int const piece_bits = std::min(bit_width, 32);
      pending_ |= (value & ((std::uint64_t{1} << piece_bits) - 1)) << pending_bits_;
      pending_bits_ += piece_bits;
      while (pending_bits_ >= 8) {
        out_.push_back(static_cast<std::uint8_t>(pending_));
        pending_ >>= 8;
        pending_bits_ -= 8;
      }
      value >>= piece_bits;
      bit_width -= piece_bits;
    }
  }

  void flush()
  {
    if (pending_bits_ > 0) { out_.push_back(static_cast<std::uint8_t>(pending_)); }
    pending_      = 0;
    pending_bits_ = 0;
  }

 private:
  Bytes& out_;
  std::uint64_t pending_ = 0;
  int pending_bits_      = 0;
};

}  // namespace

template <typename Value>
std::vector<std::uint8_t> encode_delta_binary_packed(std::span<Value const> values,
                                                     std::int64_t block_size)
{
  static_assert(std::is_same_v<Value, std::int32_t> || std::is_same_v<Value, std::int64_t>);
  using Unsigned = std::make_unsigned_t<Value>;
  DBCOMPILER_EXPECTS(block_size > 0 && block_size % 128 == 0,
                     "DELTA_BINARY_PACKED block size must be a positive multiple of 128");
  std::int64_t const num_miniblocks = block_size / delta_values_per_miniblock;
  std::int64_t const num_values     = static_cast<std::int64_t>(values.size());

  Bytes out;
  append_uleb128(out, static_cast<std::uint64_t>(block_size));
  append_uleb128(out, static_cast<std::uint64_t>(num_miniblocks));
  append_uleb128(out, static_cast<std::uint64_t>(num_values));
  append_zigzag(out, num_values > 0 ? static_cast<std::int64_t>(values[0]) : 0);

  std::int64_t const num_deltas = std::max<std::int64_t>(num_values - 1, 0);
  auto delta_at                 = [&](std::int64_t delta_idx) {
    return static_cast<Unsigned>(static_cast<Unsigned>(values[delta_idx + 1]) -
                                 static_cast<Unsigned>(values[delta_idx]));
  };

  std::vector<int> widths(static_cast<std::size_t>(num_miniblocks));
  for (std::int64_t block_begin = 0; block_begin < num_deltas; block_begin += block_size) {
    std::int64_t const block_deltas = std::min(block_size, num_deltas - block_begin);

    // The minimum is taken as a signed value, which is what the specification stores. The
    // residuals below are then the unsigned distances from it.
    Value min_delta = std::numeric_limits<Value>::max();
    for (std::int64_t delta_idx = 0; delta_idx < block_deltas; ++delta_idx) {
      min_delta = std::min(min_delta, static_cast<Value>(delta_at(block_begin + delta_idx)));
    }
    append_zigzag(out, static_cast<std::int64_t>(min_delta));

    // Mini-blocks past the last difference keep a zero width byte and store no payload.
    auto residual_at = [&](std::int64_t delta_idx) -> Unsigned {
      if (delta_idx >= block_deltas) { return 0; }
      return static_cast<Unsigned>(delta_at(block_begin + delta_idx) -
                                   static_cast<Unsigned>(min_delta));
    };

    for (std::int64_t miniblock_idx = 0; miniblock_idx < num_miniblocks; ++miniblock_idx) {
      Unsigned max_residual = 0;
      for (std::int64_t lane_idx = 0; lane_idx < delta_values_per_miniblock; ++lane_idx) {
        max_residual = std::max(max_residual,
                                residual_at(miniblock_idx * delta_values_per_miniblock + lane_idx));
      }
      widths[miniblock_idx] = static_cast<int>(std::bit_width(max_residual));
      out.push_back(static_cast<std::uint8_t>(widths[miniblock_idx]));
    }

    BitPacker packer(out);
    for (std::int64_t miniblock_idx = 0; miniblock_idx * delta_values_per_miniblock < block_deltas;
         ++miniblock_idx) {
      for (std::int64_t lane_idx = 0; lane_idx < delta_values_per_miniblock; ++lane_idx) {
        packer.append(residual_at(miniblock_idx * delta_values_per_miniblock + lane_idx),
                      widths[miniblock_idx]);
      }
    }
    packer.flush();
  }
  return out;
}

template std::vector<std::uint8_t> encode_delta_binary_packed<std::int32_t>(
  std::span<std::int32_t const>, std::int64_t);
template std::vector<std::uint8_t> encode_delta_binary_packed<std::int64_t>(
  std::span<std::int64_t const>, std::int64_t);

std::vector<std::uint8_t> encode_bitpacked_dictionary_codes(std::span<std::uint32_t const> codes,
                                                            int bit_width)
{
  DBCOMPILER_EXPECTS(bit_width >= 0 && bit_width <= 32, "dictionary code width must be 0 to 32");
  std::int64_t const num_values = static_cast<std::int64_t>(codes.size());
  std::int64_t const num_groups = (num_values + 7) / 8;

  Bytes out;
  out.push_back(static_cast<std::uint8_t>(bit_width));
  // A bit-packed run header is the number of 8-value groups shifted left by one with the low bit
  // set. The low bit distinguishes it from a run-length run.
  append_uleb128(out, (static_cast<std::uint64_t>(num_groups) << 1) | 1);
  BitPacker packer(out);
  for (std::int64_t value_idx = 0; value_idx < num_groups * 8; ++value_idx) {
    std::uint32_t const code = value_idx < num_values ? codes[value_idx] : 0;
    DBCOMPILER_EXPECTS(std::bit_width(code) <= bit_width, "dictionary code exceeds the bit width");
    packer.append(code, bit_width);
  }
  packer.flush();
  return out;
}

std::vector<std::uint8_t> encode_delta_length_byte_array(std::span<std::string_view const> strings,
                                                         std::int64_t block_size)
{
  std::vector<std::int32_t> lengths;
  lengths.reserve(strings.size());
  for (std::string_view const string : strings) {
    DBCOMPILER_EXPECTS(string.size() <= std::numeric_limits<std::int32_t>::max(),
                       "Parquet byte arrays are limited to INT32_MAX bytes");
    lengths.push_back(static_cast<std::int32_t>(string.size()));
  }
  Bytes out = encode_delta_binary_packed(std::span<std::int32_t const>{lengths}, block_size);
  for (std::string_view const string : strings) {
    out.insert(out.end(), string.begin(), string.end());
  }
  return out;
}

template <typename Value>
std::vector<std::uint8_t> encode_plain_integers(std::span<Value const> values)
{
  static_assert(std::is_same_v<Value, std::int32_t> || std::is_same_v<Value, std::int64_t>);
  static_assert(std::endian::native == std::endian::little,
                "PLAIN values are little-endian, so the host bytes are copied as they are");
  Bytes out(values.size_bytes());
  if (!values.empty()) { std::memcpy(out.data(), values.data(), values.size_bytes()); }
  return out;
}

template std::vector<std::uint8_t> encode_plain_integers<std::int32_t>(
  std::span<std::int32_t const>);
template std::vector<std::uint8_t> encode_plain_integers<std::int64_t>(
  std::span<std::int64_t const>);

std::vector<std::uint8_t> encode_plain_byte_array(std::span<std::string_view const> strings)
{
  Bytes out;
  for (std::string_view const string : strings) {
    DBCOMPILER_EXPECTS(string.size() <= std::numeric_limits<std::int32_t>::max(),
                       "Parquet byte arrays are limited to INT32_MAX bytes");
    append_le_u32(out, static_cast<std::uint32_t>(string.size()));
    out.insert(out.end(), string.begin(), string.end());
  }
  return out;
}

}  // namespace dbcompiler::io
