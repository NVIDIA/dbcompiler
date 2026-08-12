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

#include <dbcompiler/types.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Generated thrift type (parquet_types.h); forward-declared so this header stays thrift-free.
namespace parquet_format {
class FileMetaData;
}

namespace dbcompiler::io {

/**
 * @brief Reader-side metadata for NVCOMP-encoded Parquet files written by parquet_writer.
 *
 * These files are structurally valid Parquet containers (PAR1 magic, thrift compact-protocol
 * FileMetaData footer, DICTIONARY_PAGE and DATA_PAGE_V2 pages) whose page bodies use the
 * non-standard `Encoding::NVCOMP`: every page body is one or more self-describing
 * `CompressedBlock`s (nvCOMP Cascaded Next for fixed-width values, string offsets, and dictionary
 * codes; Snappy for string characters), stored without using page-level compression. Every stored
 * chunk inside the CompressedBlock sits at a `compressed_block_payload_alignment`-aligned offset
 * relative to the column chunk's first page header, so the reader decompresses chunks straight
 * out of the staged page stream without an input repack. Files are identified by the footer
 * key-value entry `nvcomp.framing.version = 5`.
 */

/**
 * @brief Reads and deserializes the thrift FileMetaData footer of one parquet file.
 *
 * Generic parquet container handling only — file sizing, trailing PAR1 magic, footer length
 * validation, and compact-protocol deserialization — with no NVCOMP-specific validation. The
 * vendored thrift definition is a superset of the standard one, so standard parquet footers
 * deserialize with it too (parquet_writer reads its input footer this way).
 *
 * @param[in] path Parquet file to read.
 *
 * @return The deserialized footer.
 *
 * @throw SystemError if the file cannot be opened.
 * @throw LogicError if the file is not a structurally valid parquet container.
 */
[[nodiscard]] parquet_format::FileMetaData read_parquet_footer(std::string const& path);

/// Location and size of one column chunk's page stream within its file.
struct FileColumnChunkMetadata {
  std::int64_t file_offset;            ///< Absolute file offset of the first page header.
  std::int64_t total_compressed_size;  ///< Page headers plus stored page bodies, in bytes (equal to
                                       ///< the column chunk's size in the file).
  bool has_dictionary;                 ///< Whether the chunk starts with a dictionary page.
};

/// One row group: its row count and the column chunks of the projected columns, in schema order.
struct FileRowGroupMetadata {
  std::size_t file_idx;   ///< Index into `FileTableMetadata::paths`.
  std::int64_t num_rows;  ///< Rows in this row group.
  std::vector<FileColumnChunkMetadata> column_chunks;
};

/// Footer metadata of a file-backed table: file paths and their row groups in file order.
struct FileTableMetadata {
  std::vector<std::string> paths;
  std::vector<FileRowGroupMetadata> row_groups;  ///< All files' row groups, in file order.
  std::int64_t num_rows = 0;                     ///< Total rows across all row groups.
};

/**
 * @brief Reads and validates the footers of NVCOMP-encoded Parquet files for a projected schema.
 *
 * Every file must carry the `nvcomp.framing.version = 5` key-value marker and contain each
 * projected column as a flat REQUIRED leaf whose physical and logical Parquet types match the
 * declared dbcompiler `DataType`: INT32 <- physical INT32, INT64 <- physical INT64, DATE <-
 * physical INT32 with a DATE annotation, DECIMAL64 <- physical INT64 with a DECIMAL annotation of
 * equal scale and precision <= 18, FLOAT32 <- FLOAT, FLOAT64 <- DOUBLE, and STRING <- BYTE_ARRAY
 * with a UTF8/STRING annotation. Every column chunk must be NVCOMP-encoded and stored without a
 * page-level codec (UNCOMPRESSED).
 *
 * @param[in] paths        Parquet files, in row-group order.
 * @param[in] column_names Parquet column names to project, positionally aligned with
 *                         `column_types`.
 * @param[in] column_types Declared dbcompiler types the file columns must match.
 *
 * @return Footer metadata with per-row-group column chunks in projection order.
 *
 * @throw LogicError if a file cannot be read, is not an NVCOMP-framing parquet file, a projected
 *        column is missing, or a column's parquet type does not match the declared `DataType`.
 * @throw NotImplementedError for nested or OPTIONAL columns, BOOL columns, unsupported physical
 *        types, and page codecs other than UNCOMPRESSED.
 */
[[nodiscard]] FileTableMetadata read_file_table_metadata(
  std::vector<std::string> paths,
  std::vector<std::string> const& column_names,
  std::vector<DataType> const& column_types);

/// Kind of page located while walking a column chunk's page stream.
enum class ParquetPageKind { dictionary, data };

/// One page located while walking a column chunk's page stream.
struct PageInfo {
  ParquetPageKind kind;     ///< Dictionary or data page.
  std::size_t body_offset;  ///< Byte offset of the page body within the column chunk. The absolute
                            ///< offset would be `column_chunk.file_offset + page.body_offset`.
  std::int32_t page_size;   ///< Page body bytes.
  std::int32_t num_values;  ///< Dictionary entries or rows in this page.
};

/**
 * @brief Walks the serialized page stream of one column chunk and returns its pages.
 *
 * `column_chunk` must span exactly the column chunk's `total_compressed_size` bytes starting at
 * its `file_offset`. A chunk may start with one DICTIONARY_PAGE; all remaining pages must be
 * DATA_PAGE_V2 pages. Every page uses `Encoding::NVCOMP` and no page-level compression. Data pages
 * have no nulls or definition/repetition levels.
 *
 * @param[in] column_chunk      Host pointer to the column chunk's page stream.
 * @param[in] column_chunk_size Byte size of the page stream.
 *
 * @return The pages in stream order.
 *
 * @throw LogicError if the stream is malformed.
 * @throw NotImplementedError for page types or encodings this reader does not support.
 */
[[nodiscard]] std::vector<PageInfo> parse_page_headers(std::uint8_t const* column_chunk,
                                                       std::size_t column_chunk_size);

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
 * @brief File alignment the writer guarantees for every column chunk's start
 * (`file_offset`), including a pad after the last column chunk before the footer.
 *
 * Together the two guarantees mean the rounded-up extent `align_up(file_offset +
 * total_compressed_size)` of every chunk stays inside the file, so the direct-I/O load path of
 * the Parquet scan can read `align_up(total_compressed_size)` bytes at `file_offset`
 * with no offset windowing, EOF handling, or payload copies. O_DIRECT requires the file offset,
 * transfer size, and buffer address to be aligned to the device's logical block size; 4096
 * covers both 512-byte and 4K-sector devices. The footer's `total_compressed_size` stays exact
 * (the pad is not part of the chunk).
 */
constexpr std::size_t column_chunk_file_alignment = 4096;

/**
 * @brief Parsed framing header of one `CompressedBlock` inside a page body.
 *
 * The framing layout is little-endian: u8 algorithm, u8 element_width, u16 payload_pad, u32
 * num_chunks, u64 uncompressed_bytes, u64 chunk_bytes, then u64 compressed_sizes[num_chunks],
 * a fixed pad region of `compressed_block_payload_alignment` bytes, and the compressed chunks.
 * Every chunk decompresses to `chunk_bytes` bytes except the last, which holds the remainder of
 * `uncompressed_bytes`.
 *
 * For a Cascaded block, the framing does not duplicate the Cascaded Next compression preset. The
 * reader derives the preset from the Parquet column type and supplies it to preset-aware
 * decompression. Snappy blocks use the standard Snappy bitstream.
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
struct ParquetPageCompressedBlock {
  CompressedBlockHeader header;
  std::size_t block_offset = 0;  ///< Byte offset of the block within the page body.
};

/// One page of a parsed column chunk.
struct ParquetPageLayout {
  PageInfo info;
  SizeType row_start = 0;  ///< First data-page row; zero for the dictionary page.
  std::vector<ParquetPageCompressedBlock> blocks;  ///< Blocks in page-body stream order.
};

/**
 * @brief Host-parsed directory of one column chunk: its pages and their CompressedBlock framing.
 *
 * Stored in the IOCache (see `IOCache::chunk_layout`) such that repeated scans of a cached chunk
 * can skip the thrift and framing walks.
 */
struct ParquetColumnChunkLayout {
  std::optional<ParquetPageLayout> dictionary_page;  ///< Present for dictionary-encoded chunks.
  std::vector<ParquetPageLayout> pages;              ///< Data pages, in stream order.
  SizeType num_rows = 0;                             ///< Total rows across the data pages.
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
[[nodiscard]] ParquetColumnChunkLayout parse_column_chunk_layout(std::uint8_t const* column_chunk,
                                                                 std::size_t column_chunk_size);

}  // namespace dbcompiler::io
