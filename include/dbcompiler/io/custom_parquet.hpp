/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace dbcompiler::io {

/**
 * @brief Page layout of custom Parquet.
 *
 * A custom Parquet file is a structurally valid Parquet container (PAR1 magic, thrift
 * compact-protocol FileMetaData footer, DICTIONARY_PAGE and DATA_PAGE_V2 pages). Its page bodies,
 * however, use dbcompiler's own encoding, marked with the non-standard
 * `Encoding::DBCOMPILER_CUSTOM`, so only dbcompiler can read them. Every page body is one or more
 * self-describing `CompressedBlock`s, stored without page-level compression. Fixed-width values,
 * string offsets and dictionary codes are compressed with nvCOMP 6.0 Cascaded, and string
 * characters with Snappy. Every stored chunk inside a CompressedBlock sits at a
 * `compressed_block_payload_alignment`-aligned offset relative to the column chunk's first page
 * header, so the reader decompresses chunks straight out of the staged page stream without an
 * input repack.
 */

/// Value of the `parquet_profile_key` footer entry that marks a custom Parquet file. The number is
/// the format version, which covers the CompressedBlock framing, the nvCOMP 6.0 Cascaded bitstream
/// and the integer type mapping. A change that a reader must know about gets a new value.
inline constexpr char custom_parquet_profile_version[] = "custom-6";

/// Kind of page located while walking a column chunk's page stream.
enum class CustomParquetPageKind { dictionary, data };

/// One page located while walking a column chunk's page stream.
struct CustomParquetPageInfo {
  CustomParquetPageKind kind;  ///< Dictionary or data page.
  /// Byte offset of the page body within the column chunk. The absolute offset would be
  /// `column_chunk.file_offset + page.body_offset`.
  std::size_t body_offset;
  std::int32_t page_size;   ///< Page body bytes.
  std::int32_t num_values;  ///< Dictionary entries or rows in this page.
};

/**
 * @brief Walks the serialized page stream of one column chunk and returns its pages.
 *
 * `column_chunk` must span exactly the column chunk's `total_compressed_size` bytes starting at
 * its `file_offset`. A chunk may start with one DICTIONARY_PAGE; all remaining pages must be
 * DATA_PAGE_V2 pages. Every page uses `Encoding::DBCOMPILER_CUSTOM` and no page-level compression.
 * Data pages have no nulls or definition/repetition levels.
 *
 * @param[in] column_chunk      Host pointer to the column chunk's page stream.
 * @param[in] column_chunk_size Byte size of the page stream.
 *
 * @return The pages in stream order.
 *
 * @throw LogicError if the stream is malformed.
 * @throw NotImplementedError for page types or encodings this reader does not support.
 */
[[nodiscard]] std::vector<CustomParquetPageInfo> parse_custom_parquet_page_headers(
  std::uint8_t const* column_chunk, std::size_t column_chunk_size);

/// Compressor that produced a `CompressedBlock` (framing header `algorithm` field).
enum class BlockAlgorithm : std::uint8_t { cascaded = 0, snappy = 1 };

/**
 * @brief Alignment guaranteed for every stored chunk inside the CompressedBlock, relative to the
 * column chunk's first page header (`file_offset`).
 *
 * The reader stages each column chunk from that file offset into a device buffer at least this
 * aligned, so the guarantee carries to the chunk device pointers and covers the cascaded
 * decompressor's 8-byte input requirement. It also sizes the fixed pad region between a block's
 * framing header and its first chunk.
 */
constexpr std::size_t compressed_block_payload_alignment = 8;

/**
 * @brief Parsed framing header of one `CompressedBlock` inside a page body.
 *
 * The framing layout is little-endian: u8 algorithm, u8 element_width, u16 payload_pad, u32
 * num_chunks, u64 uncompressed_bytes, u64 chunk_bytes, then u64 compressed_sizes[num_chunks],
 * a fixed pad region of `compressed_block_payload_alignment` bytes, and the compressed chunks.
 * Every chunk decompresses to `chunk_bytes` bytes except the last, which holds the remainder of
 * `uncompressed_bytes`.
 *
 * The first chunk starts `payload_pad` bytes into the pad region, and each later chunk starts at
 * the next `compressed_block_payload_alignment`-aligned offset after its predecessor ends. The
 * writer picks `payload_pad` so every chunk lands aligned relative to the column chunk's first
 * page header. Because the pad region's size is fixed (8B), the block's total size is independent
 * of `payload_pad`, always `header + payload + 8`.
 * Each block looks like this:
 * header | leading pad (p) | chunk 0 | gaps/chunks... | trailing pad (8 - p)
 */
struct CompressedBlockHeader {
  BlockAlgorithm algorithm;
  std::uint8_t element_width;
  std::uint16_t payload_pad;  ///< Pad between the framing header and the first chunk.
  std::uint32_t num_chunks;
  std::uint64_t uncompressed_bytes;
  std::uint64_t chunk_bytes;
  std::vector<std::uint64_t> compressed_sizes;  ///< Exact per-chunk compressed sizes.
  std::vector<std::size_t> chunk_offsets;       ///< Block-relative offset of each stored chunk.
  std::size_t header_bytes;                     ///< Framing size: 24 + 8 * num_chunks.
  std::size_t block_bytes;  ///< Total extent: framing header, pad region, strided chunks.

  /// Uncompressed size of chunk `chunk_idx`.
  [[nodiscard]] std::uint64_t uncompressed_chunk_bytes(std::uint32_t chunk_idx) const
  {
    return chunk_idx + 1 < num_chunks ? chunk_bytes
                                      : uncompressed_bytes - chunk_bytes * (num_chunks - 1);
  }
};

/// Framing bytes needed to parse a block header (not including the pad region).
[[nodiscard]] constexpr std::size_t compressed_block_header_bytes(std::uint64_t num_chunks)
{ return 24 + 8 * num_chunks; }

/// Fixed framing prefix that holds everything up to (and including) the chunk count.
constexpr std::size_t compressed_block_prefix_bytes = compressed_block_header_bytes(0);

/**
 * @brief Parses one `CompressedBlock` framing header from host bytes.
 *
 * @param[in] bytes Host pointer to the start of the block.
 * @param[in] size  Bytes available from `bytes`; must cover the framing header and payload.
 *
 * @return The parsed header.
 *
 * @throw LogicError if the header is truncated, the algorithm is unknown, or the payload exceeds
 *        `size`.
 */
[[nodiscard]] CompressedBlockHeader parse_compressed_block_header(std::uint8_t const* bytes,
                                                                  std::size_t size);

/// One `CompressedBlock` of a page body: its parsed framing header and where it starts.
struct CustomParquetCompressedBlock {
  CompressedBlockHeader header;
  std::size_t block_offset = 0;  ///< Byte offset of the block within the page body.
};

/// One page of a parsed column chunk.
struct CustomParquetPageLayout {
  CustomParquetPageInfo info;
  SizeType row_start = 0;  ///< First data-page row; zero for the dictionary page.
  std::vector<CustomParquetCompressedBlock> blocks;  ///< Blocks in page-body stream order.
};

/**
 * @brief Host-parsed directory of one column chunk: its pages and their CompressedBlock framing.
 *
 * Stored in the IOCache (see `IOCache::custom_chunk_layout`) such that repeated scans of a cached
 * chunk can skip the thrift and framing walks.
 */
struct CustomParquetChunkLayout {
  /// Present for dictionary-encoded chunks.
  std::optional<CustomParquetPageLayout> dictionary_page;
  std::vector<CustomParquetPageLayout> data_pages;  ///< Data pages, in stream order.
  SizeType num_rows = 0;                            ///< Total rows across the data pages.
};

/**
 * @brief Walks one staged column chunk and parses its pages and compressed block framing headers.
 *
 * @param[in] column_chunk      Host pointer to the column chunk's page stream.
 * @param[in] column_chunk_size Byte size of the page stream.
 *
 * @return The parsed layout, pages in stream order.
 *
 * @throw LogicError if the stream is malformed or a block payload breaks the alignment guarantee.
 * @throw NotImplementedError for page types or encodings this reader does not support.
 */
[[nodiscard]] CustomParquetChunkLayout parse_custom_parquet_chunk_layout(
  std::uint8_t const* column_chunk, std::size_t column_chunk_size);

}  // namespace dbcompiler::io
