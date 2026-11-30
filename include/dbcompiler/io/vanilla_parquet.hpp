/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// This header is for the GPU-friendly Parquet v2 profile. It holds the footer marker that
// identifies such a file, the settings a conversion may change, and the column chunk encoder that
// applies the profile's rules. The encoder works on host values and returns finished page bodies.
// Page headers, the file layout and the footer are written by parquet_writer.
//
// For the reader, the header also holds the page layout of a column chunk, which the Parquet scan
// parses from the page headers once per cached chunk. The footer is read by
// `read_file_table_metadata` in parquet_metadata.hpp, which serves both of parquet_writer's
// formats.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace dbcompiler::io {

/// Value of the `parquet_profile_key` footer entry that marks a vanilla Parquet file. A profile
/// change that a reader must know about gets a new value.
inline constexpr char vanilla_parquet_profile_version[] = "vanilla-gpu-1";

/// Settings of the vanilla Parquet profile.
struct VanillaParquetOptions {
  /// Most rows in a data page. Every page of a chunk holds this many except the last, unless
  /// `max_page_bytes` ends a string page early. Must be a power of two.
  std::int64_t rows_per_page = 32768;
  /// Most bytes of string data in a data page of a string chunk without a dictionary. Only the
  /// characters count, not their encoded lengths or the page header. Such a page ends early when
  /// its next string would pass this limit.
  std::int64_t max_page_bytes = std::int64_t{1} << 20;
  /// Snappy is used for a chunk, and for a data page within it, only when it shrinks the encoded
  /// bytes by more than this factor.
  double min_snappy_ratio = 1.2;
};

/// How the values of a column chunk are encoded.
enum class VanillaChunkEncoding {
  /// A `PLAIN` dictionary page, then `RLE_DICTIONARY` data pages that each hold their codes as one
  /// bit-packed run.
  dictionary,
  /// `DELTA_BINARY_PACKED` integer pages with one delta block per page.
  delta_binary_packed,
  /// `DELTA_LENGTH_BYTE_ARRAY` string pages whose lengths use one delta block per page.
  delta_length_byte_array,
};

/// One page of an encoded column chunk.
struct VanillaParquetPage {
  /// The page body as it is stored in the file: Snappy output when `is_compressed` is set,
  /// otherwise the encoded values.
  std::vector<std::uint8_t> body;
  std::int64_t encoded_bytes = 0;  ///< Size of the encoded values before compression.
  std::int32_t num_values    = 0;  ///< Values in the page. For a dictionary page, its entries.
  /// Whether `body` is Snappy output.  A dictionary page header (DictionaryPageHeader) has no such
  /// field. A reader decompresses the dictionary page whenever the chunk's codec says Snappy, and
  /// reads it raw otherwise.
  bool is_compressed = false;
  /// String columns only: the characters of the page's values, without any length prefixes.
  /// Parquet's size statistics call this the unencoded byte array data bytes.
  std::int64_t num_chars = 0;
};

/// The pages of one column chunk and the facts its footer entry records.
struct VanillaParquetChunk {
  VanillaChunkEncoding encoding = VanillaChunkEncoding::delta_binary_packed;
  bool is_snappy                = false;  ///< Whether the chunk declares the Snappy codec.
  std::optional<VanillaParquetPage> dictionary_page;  ///< Set exactly for dictionary chunks.
  std::vector<VanillaParquetPage> data_pages;
  /// `PLAIN` bytes of the smallest and largest value, without a length prefix for strings, as the
  /// column chunk statistics store them.
  std::string min_value;
  std::string max_value;
};

/// A dictionary for a column chunk, built by the caller, that the encoder may use.
template <typename Value>
struct DictionaryCandidate {
  std::span<Value const> values;         ///< Distinct values in any order.
  std::span<std::uint32_t const> codes;  ///< For each row, the index of its value in `values`.
};

/**
 * @brief Whether a chunk passes the profile's cardinality test for dictionary encoding.
 *
 * @param[in] cardinality Number of distinct values in the chunk.
 * @param[in] num_rows    Number of rows in the chunk.
 *
 * @return Whether `cardinality * 10 <= num_rows` for a nonempty chunk.
 */
[[nodiscard]] bool passes_dictionary_cardinality_test(std::int64_t cardinality,
                                                      std::int64_t num_rows);

/**
 * @brief Encodes the values of one column chunk by the rules of the vanilla Parquet profile.
 *
 * The chunk uses the dictionary when one is given, it passes the cardinality test, and the
 * dictionary page plus the code pages take fewer bytes than the chunk without a dictionary, which
 * is `DELTA_BINARY_PACKED` for integers and `DELTA_LENGTH_BYTE_ARRAY` for strings. Sizes are
 * compared before compression. Every data page holds `rows_per_page` values except the last. A
 * string chunk without a dictionary instead fills its pages in row order and ends a page early
 * when its next string would take its characters past `max_page_bytes`, so its pages can hold
 * different numbers of rows.
 *
 * Snappy is then decided in two steps by `min_snappy_ratio`. First, each data page is marked to be
 * stored compressed when Snappy shrinks it by more than that factor, and is marked to stay raw
 * otherwise. Second, the chunk declares the Snappy codec only when this layout shrinks the whole
 * chunk by more than the same factor. The dictionary page counts at its compressed size in that
 * comparison. Its page header has no flag to mark it raw, so a reader decompresses it whenever the
 * chunk declares Snappy.
 *
 * A chunk that declares Snappy can therefore hold raw data pages, each marked as uncompressed in
 * its page header. A chunk that does not declare Snappy stores every page raw, even data pages
 * that passed the first step, because a page can only use the codec its chunk declares.
 *
 * Pages are encoded and compressed on all host cores.
 *
 * @tparam Value `int32_t`, `int64_t` or `std::string_view`, matching the column's physical type.
 *
 * @param[in] values     Values of the chunk in row order. Must not be empty.
 * @param[in] dictionary Optional dictionary for the chunk. Without one, the chunk never uses a
 *                       dictionary.
 * @param[in] options    Profile settings.
 *
 * @return The encoded chunk.
 *
 * @throw LogicError if `values` is empty, an option is out of range, or the dictionary does not
 *        reproduce `values`.
 */
template <typename Value>
[[nodiscard]] VanillaParquetChunk encode_vanilla_parquet_chunk(
  std::span<Value const> values,
  std::optional<DictionaryCandidate<Value>> const& dictionary,
  VanillaParquetOptions const& options);

/**
 * @brief Where one page of a column chunk lies and what its header says about it.
 *
 * This is the reader's view of a page, as `parse_vanilla_parquet_chunk_layout` finds it in an
 * existing chunk. `VanillaParquetPage` is the writer's view of the same page before it is written.
 * The two differ in three ways:
 *
 * - The layout holds no bytes. `body_offset` and `stored_bytes` locate the body within the chunk
 *   the layout was parsed from, so the same layout serves any copy of that chunk, such as one in
 *   device memory.
 * - The layout has no character count for string pages. Page headers do not record it, so a reader
 *   takes it from the chunk's offset index instead.
 * - The layout does not say whether a page body is Snappy compressed, because the chunk's codec is
 *   in the footer, not in the page headers. The body is Snappy compressed exactly when
 *   `uses_chunk_codec` is set and the footer gives the chunk the Snappy codec.
 */
struct VanillaParquetPageLayout {
  std::int64_t body_offset   = 0;  ///< Offset of the page body from the start of the chunk.
  std::int64_t stored_bytes  = 0;  ///< Size of the body as stored in the file.
  std::int64_t encoded_bytes = 0;  ///< Size of the encoded values, the body after decompression.
  std::int32_t num_values    = 0;  ///< Values in the page. For a dictionary page, its entries.
  /// Whether the chunk's codec applies to the page. A data page states this in its header's
  /// `is_compressed` field. A dictionary page header has no such field, so the codec always applies
  /// to it. A page whose chunk is UNCOMPRESSED is stored raw either way.
  bool uses_chunk_codec = false;
};

/// The pages of one column chunk as its page headers describe them.
struct VanillaParquetChunkLayout {
  /// The encoding of the chunk, which every data page shares.
  VanillaChunkEncoding encoding = VanillaChunkEncoding::delta_binary_packed;
  /// Set exactly when `encoding` is `dictionary`.
  std::optional<VanillaParquetPageLayout> dictionary_page;
  std::vector<VanillaParquetPageLayout> data_pages;  ///< Data pages, in row order.
  std::int64_t num_rows = 0;                         ///< Values in all data pages.
};

/**
 * @brief Walks the page headers of one vanilla column chunk and returns its pages.
 *
 * The chunk may start with a `PLAIN` dictionary page, followed by `RLE_DICTIONARY` data pages.
 * Otherwise all its data pages share one encoding, `DELTA_BINARY_PACKED` or
 * `DELTA_LENGTH_BYTE_ARRAY`. Data pages must be version 2 pages without nulls or level sections,
 * which is what the profile writes, and a page stored raw must have equal stored and encoded sizes.
 *
 * @param[in] column_chunk      Host pointer to the column chunk, from its first page header.
 * @param[in] column_chunk_size Size of the column chunk.
 *
 * @return The pages of the chunk.
 *
 * @throw LogicError if the page headers are malformed or extend past the chunk.
 * @throw NotImplementedError for page types or encodings outside the profile.
 */
[[nodiscard]] VanillaParquetChunkLayout parse_vanilla_parquet_chunk_layout(
  std::uint8_t const* column_chunk, std::size_t column_chunk_size);

}  // namespace dbcompiler::io
