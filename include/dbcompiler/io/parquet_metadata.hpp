/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// This header reads the footers of the Parquet files that parquet_writer produces. The writer has
// two formats, custom Parquet and vanilla Parquet. Both are Parquet containers with the same kind
// of footer, and both place their column chunks in the file the same way. Only the page bodies, and
// therefore the decode, differ. This header holds what the formats share: reading a footer, telling
// the formats apart, and locating every column chunk of a table.

#include <dbcompiler/types.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Generated thrift type (parquet_types.h); forward-declared so this header stays thrift-free.
namespace parquet_format {
class FileMetaData;
}

namespace dbcompiler::io {

/**
 * @brief Reads and deserializes the thrift FileMetaData footer of one parquet file.
 *
 * The vendored thrift definition is a superset of the standard one, so standard Parquet footers
 * deserialize with it too. For example, parquet_writer uses this function to read the footer of the
 * standard Parquet file it converts from.
 *
 * @param[in] path Parquet file to read.
 *
 * @return The deserialized footer.
 *
 * @throw SystemError if the file cannot be opened.
 * @throw LogicError if the file is not a structurally valid parquet container.
 */
[[nodiscard]] parquet_format::FileMetaData read_parquet_footer(std::string const& path);

/**
 * @brief The two page layouts `parquet_writer` produces, both of which the Parquet scan reads.
 *
 * The footer and the I/O cache treat both the same way. Only the page bodies, and therefore the
 * decode, differ.
 */
enum class ParquetFileFormat {
  /// Page bodies in dbcompiler's own encoding, which only dbcompiler reads, described in
  /// `custom_parquet.hpp`.
  custom,
  /// Standard Parquet in the GPU-friendly profile described in `vanilla_parquet.hpp`.
  vanilla,
};

/**
 * @brief Key of the footer key-value entry that marks a file as written by `parquet_writer`.
 *
 * Its value names the format and its version: `custom_parquet_profile_version` or
 * `vanilla_parquet_profile_version`.
 */
inline constexpr char parquet_profile_key[] = "dbcompiler.parquet_profile";

/// Location and size of one column chunk's page stream within its file.
/// This is everything a reader can learn about a chunk from the footer and the offset index
/// alone. `CustomParquetChunkLayout` and `VanillaParquetChunkLayout`, in contrast, require reading
/// the chunk's own bytes, even though they only walk its page headers.
struct FileColumnChunkMetadata {
  std::int64_t file_offset;            ///< Absolute file offset of the first page header.
  std::int64_t total_compressed_size;  ///< Page headers plus stored page bodies, in bytes (equal to
                                       ///< the column chunk's size in the file).
  bool has_dictionary;                 ///< Whether the chunk starts with a dictionary page.
  /// Vanilla files only: whether the chunk declares the Snappy codec. If true, its dictionary page
  /// is Snappy-compressed for sure, and each data page may or may not be Snappy compressed, to be
  /// indicated in its page header.
  bool is_snappy = false;
  /// Vanilla string chunks without a dictionary only: the number of characters in each data page,
  /// from the offset index. They size the decoded characters before any page is read.
  std::vector<std::int64_t> page_num_chars = {};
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
  ParquetFileFormat format = ParquetFileFormat::custom;  ///< Shared by every file of the table.
  std::vector<FileRowGroupMetadata> row_groups;          ///< All files' row groups, in file order.
  std::int64_t num_rows = 0;                             ///< Total rows across all row groups.
};

/**
 * @brief Reads and validates the footers of Parquet files written by `parquet_writer` for a
 * projected schema.
 *
 * The `dbcompiler.parquet_profile` footer entry of the first file decides the format, and every
 * other file must carry the same value. Each projected column must be a flat REQUIRED leaf whose
 * physical and logical Parquet types match the declared dbcompiler `DataType`: INT32 <- physical
 * INT32, INT64 <- physical INT64, DATE <- physical INT32 with a DATE annotation, DECIMAL64 <-
 * physical INT64 with a DECIMAL annotation of equal scale and precision <= 18, FLOAT32 <- FLOAT,
 * FLOAT64 <- DOUBLE, and STRING <- BYTE_ARRAY with a UTF8/STRING annotation.
 *
 * Custom Parquet column chunks must use the custom encoding and be stored without a page-level
 * codec (UNCOMPRESSED). Vanilla column chunks must use the encodings and codecs of the profile,
 * have no floating-point type, and, for strings without a dictionary, have an offset index that
 * records the characters of every page. Those character counts are read here, so the scan never
 * reads the offset index.
 *
 * @param[in] paths        Parquet files, in row-group order.
 * @param[in] column_names Parquet column names to project, positionally aligned with
 *                         `column_types`.
 * @param[in] column_types Declared dbcompiler types the file columns must match.
 *
 * @return Footer metadata with per-row-group column chunks in projection order.
 *
 * @throw LogicError if a file cannot be read, carries an unknown profile value, differs in format
 *        from the first file, lacks a projected column, or declares a column whose parquet type
 *        does not match the declared `DataType`.
 * @throw NotImplementedError for files without the profile entry, nested or OPTIONAL columns, BOOL
 *        columns, unsupported physical types, and encodings or codecs outside the file's format.
 */
[[nodiscard]] FileTableMetadata read_file_table_metadata(
  std::vector<std::string> paths,
  std::vector<std::string> const& column_names,
  std::vector<DataType> const& column_types);

/**
 * @brief File alignment the writer guarantees for every column chunk's start
 * (`FileColumnChunkMetadata::file_offset`), in both formats, including a pad after the last column
 * chunk before the footer.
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

}  // namespace dbcompiler::io
