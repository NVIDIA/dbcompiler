/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/custom_parquet.hpp>
#include <dbcompiler/io/detail/thrift_compact.hpp>
#include <dbcompiler/io/parquet_metadata.hpp>
#include <dbcompiler/io/vanilla_parquet.hpp>

#include <parquet_types.h>  // generated from thrift/parquet.thrift into the build directory

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler::io {
namespace {

using detail::deserialize_compact;

// Returns the value of the footer's key-value entry `key`, or nothing if the footer has none.
std::optional<std::string> find_key_value(parquet_format::FileMetaData const& footer,
                                          std::string_view key)
{
  if (!footer.__isset.key_value_metadata) { return std::nullopt; }
  for (auto const& kv : footer.key_value_metadata) {
    if (kv.key == key) { return kv.__isset.value ? kv.value : std::string{}; }
  }
  return std::nullopt;
}

// Identifies the format of one file from the profile entry in its footer.
ParquetFileFormat read_file_format(parquet_format::FileMetaData const& footer)
{
  std::optional<std::string> const profile = find_key_value(footer, parquet_profile_key);
  DBCOMPILER_EXPECTS(profile.has_value(),
                     "read_file_table_metadata: file has no dbcompiler.parquet_profile entry; only "
                     "parquet files written by the current parquet_writer are supported",
                     NotImplementedError);
  if (*profile == custom_parquet_profile_version) { return ParquetFileFormat::custom; }
  if (*profile == vanilla_parquet_profile_version) { return ParquetFileFormat::vanilla; }
  throw LogicError{"read_file_table_metadata: unsupported dbcompiler.parquet_profile \"" +
                   *profile + "\"; re-encode the file with the current parquet_writer"};
}

// Validates that a leaf SchemaElement matches the declared dbcompiler DataType.
void validate_column_type(parquet_format::SchemaElement const& element, DataType type)
{
  DBCOMPILER_EXPECTS(!element.__isset.num_children || element.num_children == 0,
                     "read_file_table_metadata: nested columns are not supported",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(element.__isset.repetition_type &&
                       element.repetition_type == parquet_format::FieldRepetitionType::REQUIRED,
                     "read_file_table_metadata: only REQUIRED (non-nullable) columns are "
                     "supported",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(element.__isset.type,
                     "read_file_table_metadata: leaf column has no physical type");

  auto const expect = [&](parquet_format::Type::type physical,
                          std::optional<parquet_format::ConvertedType::type> converted) {
    DBCOMPILER_EXPECTS(element.type == physical,
                       "read_file_table_metadata: parquet physical type does not match the "
                       "declared catalog type");
    DBCOMPILER_EXPECTS(element.__isset.converted_type == converted.has_value() &&
                         (!converted.has_value() || element.converted_type == *converted),
                       "read_file_table_metadata: parquet logical annotation does not match the "
                       "declared catalog type");
  };

  switch (type.type_id()) {
    case DataType::INT32: expect(parquet_format::Type::INT32, std::nullopt); break;
    case DataType::INT64: expect(parquet_format::Type::INT64, std::nullopt); break;
    case DataType::FLOAT32: expect(parquet_format::Type::FLOAT, std::nullopt); break;
    case DataType::FLOAT64: expect(parquet_format::Type::DOUBLE, std::nullopt); break;
    case DataType::DATE:
      expect(parquet_format::Type::INT32, parquet_format::ConvertedType::DATE);
      break;
    case DataType::DECIMAL64:
      expect(parquet_format::Type::INT64, parquet_format::ConvertedType::DECIMAL);
      DBCOMPILER_EXPECTS(element.__isset.scale && element.scale == type.scale() &&
                           element.__isset.precision && element.precision <= 18,
                         "read_file_table_metadata: parquet decimal scale/precision does not "
                         "match the declared DECIMAL64 type");
      break;
    case DataType::STRING:
      expect(parquet_format::Type::BYTE_ARRAY, parquet_format::ConvertedType::UTF8);
      break;
    default:
      throw NotImplementedError{
        "read_file_table_metadata: catalog data type is not supported for file-backed tables"};
  }
}

// Checks the page offsets of one column chunk and returns where its page stream lies in the file.
FileColumnChunkMetadata locate_column_chunk(parquet_format::ColumnMetaData const& chunk_meta,
                                            std::int64_t num_rows)
{
  DBCOMPILER_EXPECTS(chunk_meta.num_values == num_rows,
                     "read_file_table_metadata: column chunk value count does not match "
                     "the row group row count");
  bool const has_dictionary = chunk_meta.__isset.dictionary_page_offset;
  std::int64_t const file_offset =
    has_dictionary ? chunk_meta.dictionary_page_offset : chunk_meta.data_page_offset;
  DBCOMPILER_EXPECTS(file_offset >= 0 && chunk_meta.data_page_offset >= file_offset &&
                       chunk_meta.total_compressed_size >= 0,
                     "read_file_table_metadata: invalid column chunk page offsets or size");
  std::int64_t const dictionary_bytes = chunk_meta.data_page_offset - file_offset;
  DBCOMPILER_EXPECTS(dictionary_bytes <= chunk_meta.total_compressed_size,
                     "read_file_table_metadata: data page offset lies past the column chunk");
  DBCOMPILER_EXPECTS(!has_dictionary || (dictionary_bytes > 0 &&
                                         dictionary_bytes < chunk_meta.total_compressed_size),
                     "read_file_table_metadata: dictionary chunk has invalid page offsets");
  return FileColumnChunkMetadata{file_offset, chunk_meta.total_compressed_size, has_dictionary};
}

void validate_nvcomp_column_chunk(parquet_format::ColumnMetaData const& chunk_meta)
{
  bool has_nvcomp_encoding = false;
  for (auto const encoding : chunk_meta.encodings) {
    has_nvcomp_encoding =
      has_nvcomp_encoding || encoding == parquet_format::Encoding::DBCOMPILER_CUSTOM;
  }
  DBCOMPILER_EXPECTS(has_nvcomp_encoding,
                     "read_file_table_metadata: column chunk is not custom-encoded",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(chunk_meta.codec == parquet_format::CompressionCodec::UNCOMPRESSED,
                     "read_file_table_metadata: only the UNCOMPRESSED column chunk codec is "
                     "supported",
                     NotImplementedError);
}

// Checks the codec and encodings of one vanilla column chunk against the profile and records its
// codec in `chunk`.
void validate_vanilla_column_chunk(parquet_format::ColumnMetaData const& chunk_meta,
                                   DataType type,
                                   FileColumnChunkMetadata& chunk)
{
  DBCOMPILER_EXPECTS(chunk_meta.codec == parquet_format::CompressionCodec::UNCOMPRESSED ||
                       chunk_meta.codec == parquet_format::CompressionCodec::SNAPPY,
                     "read_file_table_metadata: vanilla column chunks must be UNCOMPRESSED or "
                     "SNAPPY",
                     NotImplementedError);
  chunk.is_snappy = chunk_meta.codec == parquet_format::CompressionCodec::SNAPPY;

  // A chunk with a dictionary lists the PLAIN dictionary page and its RLE_DICTIONARY data pages.
  // Any other chunk lists the single encoding of its data pages.
  parquet_format::Encoding::type const data_page_encoding =
    chunk.has_dictionary                 ? parquet_format::Encoding::RLE_DICTIONARY
    : type.type_id() == DataType::STRING ? parquet_format::Encoding::DELTA_LENGTH_BYTE_ARRAY
                                         : parquet_format::Encoding::DELTA_BINARY_PACKED;
  for (auto const encoding : chunk_meta.encodings) {
    DBCOMPILER_EXPECTS(
      encoding == data_page_encoding ||
        (chunk.has_dictionary && encoding == parquet_format::Encoding::PLAIN),
      "read_file_table_metadata: vanilla column chunk lists an encoding outside the profile",
      NotImplementedError);
  }
}

// Where to find the offset index of one vanilla string chunk without a dictionary, which records
// the number of characters in each page.
struct OffsetIndexLocation {
  std::int64_t offset;        ///< File offset of the serialized offset index.
  std::int32_t length;        ///< Size in bytes of the serialized offset index.
  std::size_t row_group_idx;  ///< Row group of the chunk in `FileTableMetadata::row_groups`.
  std::size_t column_idx;     ///< Position of the chunk in the projection.
  /// Number of characters in the whole chunk from its size statistics, if the footer records them.
  std::optional<std::int64_t> total_chars;
};

std::vector<std::uint8_t> read_file_range(std::string const& path,
                                          std::int64_t offset,
                                          std::size_t length)
{
  std::ifstream file{path, std::ios::binary};
  DBCOMPILER_EXPECTS(
    file.good(), "read_file_table_metadata: could not open parquet file", SystemError);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  std::vector<std::uint8_t> bytes(length);
  file.seekg(static_cast<std::streamoff>(offset));
  file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(length));
  return bytes;
}

// Reads the offset indexes at `locations` from one file and stores the number of characters in
// each page in `page_num_chars` of the matching column chunk. The scan needs these per-page counts
// to know where each page's characters start in the column's buffer before decoding, so that all
// pages can decode in parallel. The footer's size statistics record only the chunk's total, and
// the page headers record no character counts. The offset index is the only place to get them
// without decoding the pages. When the size statistics are present, the per-page counts must add
// up to them. The writer places all offset indexes together before the footer, so one read covers
// them.
void read_page_num_chars(std::string const& path,
                         std::vector<OffsetIndexLocation> const& locations,
                         FileTableMetadata& metadata)
{
  if (locations.empty()) { return; }
  std::int64_t begin = std::numeric_limits<std::int64_t>::max();
  std::int64_t end   = 0;
  for (OffsetIndexLocation const& location : locations) {
    DBCOMPILER_EXPECTS(location.offset >= 0 && location.length > 0,
                       "read_file_table_metadata: invalid offset index location");
    begin = std::min(begin, location.offset);
    end   = std::max(end, location.offset + location.length);
  }
  std::vector<std::uint8_t> const bytes =
    read_file_range(path, begin, static_cast<std::size_t>(end - begin));

  for (OffsetIndexLocation const& location : locations) {
    parquet_format::OffsetIndex offset_index;
    deserialize_compact(offset_index,
                        bytes.data() + (location.offset - begin),
                        static_cast<std::size_t>(location.length));
    DBCOMPILER_EXPECTS(
      offset_index.__isset.unencoded_byte_array_data_bytes &&
        offset_index.unencoded_byte_array_data_bytes.size() == offset_index.page_locations.size(),
      "read_file_table_metadata: the offset index of a string chunk does not "
      "record the characters of every page");
    std::int64_t total_chars = 0;
    for (std::int64_t const page_chars : offset_index.unencoded_byte_array_data_bytes) {
      DBCOMPILER_EXPECTS(
        page_chars >= 0 && page_chars <= std::numeric_limits<std::int64_t>::max() - total_chars,
        "read_file_table_metadata: invalid page character count");
      total_chars += page_chars;
    }
    DBCOMPILER_EXPECTS(!location.total_chars.has_value() || *location.total_chars == total_chars,
                       "read_file_table_metadata: the page character counts of a string chunk do "
                       "not add up to its size statistics");
    metadata.row_groups[location.row_group_idx].column_chunks[location.column_idx].page_num_chars =
      std::move(offset_index.unencoded_byte_array_data_bytes);
  }
}

}  // namespace

parquet_format::FileMetaData read_parquet_footer(std::string const& path)
{
  std::ifstream file{path, std::ios::binary};
  DBCOMPILER_EXPECTS(file.good(), "read_parquet_footer: could not open parquet file", SystemError);
  // Configure the file stream to throw exceptions on failure.
  file.exceptions(std::ios::failbit | std::ios::badbit);

  file.seekg(0, std::ios::end);
  auto const file_size               = static_cast<std::uint64_t>(file.tellg());
  constexpr std::size_t magic_bytes  = 4;
  constexpr std::size_t suffix_bytes = sizeof(std::uint32_t) + magic_bytes;
  DBCOMPILER_EXPECTS(file_size >= 2 * magic_bytes + suffix_bytes,
                     "read_parquet_footer: file is too small to be a parquet file");

  std::uint8_t suffix[suffix_bytes];
  file.seekg(static_cast<std::streamoff>(file_size - suffix_bytes));
  file.read(reinterpret_cast<char*>(suffix), suffix_bytes);
  DBCOMPILER_EXPECTS(std::memcmp(suffix + sizeof(std::uint32_t), "PAR1", magic_bytes) == 0,
                     "read_parquet_footer: missing trailing parquet magic");
  std::uint32_t footer_len = 0;
  std::memcpy(&footer_len, suffix, sizeof(footer_len));
  DBCOMPILER_EXPECTS(footer_len > 0 && footer_len <= file_size - magic_bytes - suffix_bytes,
                     "read_parquet_footer: footer length is out of range");

  std::vector<std::uint8_t> footer_bytes(footer_len);
  file.seekg(static_cast<std::streamoff>(file_size - suffix_bytes - footer_len));
  file.read(reinterpret_cast<char*>(footer_bytes.data()), footer_len);

  parquet_format::FileMetaData footer;
  deserialize_compact(footer, footer_bytes.data(), footer_bytes.size());
  return footer;
}

FileTableMetadata read_file_table_metadata(std::vector<std::string> paths,
                                           std::vector<std::string> const& column_names,
                                           std::vector<DataType> const& column_types)
{
  DBCOMPILER_EXPECTS(!paths.empty(), "read_file_table_metadata: paths must not be empty");
  DBCOMPILER_EXPECTS(!column_names.empty() && column_names.size() == column_types.size(),
                     "read_file_table_metadata: column_names and column_types must be non-empty "
                     "and equal-sized");

  FileTableMetadata metadata;
  for (std::size_t file_idx = 0; file_idx < paths.size(); ++file_idx) {
    parquet_format::FileMetaData const footer = read_parquet_footer(paths[file_idx]);
    ParquetFileFormat const format            = read_file_format(footer);
    if (file_idx == 0) { metadata.format = format; }
    DBCOMPILER_EXPECTS(format == metadata.format,
                       "read_file_table_metadata: every file of a table must have the same format");
    bool const is_vanilla = format == ParquetFileFormat::vanilla;

    // The schema list is depth-first with the root first; a flat file has only root + leaves.
    DBCOMPILER_EXPECTS(!footer.schema.empty(), "read_file_table_metadata: footer has no schema");
    // `leaf_lookup` maps column name to index in the schema
    std::unordered_map<std::string, std::size_t> leaf_lookup;
    leaf_lookup.reserve(footer.schema.size() - 1);
    for (std::size_t element_idx = 1; element_idx < footer.schema.size(); ++element_idx) {
      leaf_lookup.emplace(footer.schema[element_idx].name, element_idx);
    }

    for (std::size_t col_idx = 0; col_idx < column_names.size(); ++col_idx) {
      auto const it = leaf_lookup.find(column_names[col_idx]);
      DBCOMPILER_EXPECTS(it != leaf_lookup.end(),
                         "read_file_table_metadata: projected column not found in parquet file");
      validate_column_type(footer.schema[it->second], column_types[col_idx]);
      DataType::TypeId const type_id = column_types[col_idx].type_id();
      DBCOMPILER_EXPECTS(
        !is_vanilla || (type_id != DataType::FLOAT32 && type_id != DataType::FLOAT64),
        "read_file_table_metadata: vanilla Parquet files have no floating-point columns",
        NotImplementedError);
    }

    std::vector<OffsetIndexLocation> offset_index_locations;
    for (auto const& row_group : footer.row_groups) {
      FileRowGroupMetadata row_group_meta;
      row_group_meta.file_idx = file_idx;
      row_group_meta.num_rows = row_group.num_rows;
      row_group_meta.column_chunks.reserve(column_names.size());

      std::unordered_map<std::string, parquet_format::ColumnChunk const*> chunk_lookup;
      chunk_lookup.reserve(row_group.columns.size());
      for (auto const& chunk : row_group.columns) {
        DBCOMPILER_EXPECTS(chunk.__isset.meta_data && chunk.meta_data.path_in_schema.size() == 1,
                           "read_file_table_metadata: column chunk has no flat metadata path");
        chunk_lookup.emplace(chunk.meta_data.path_in_schema.front(), &chunk);
      }

      for (std::size_t col_idx = 0; col_idx < column_names.size(); ++col_idx) {
        auto const it = chunk_lookup.find(column_names[col_idx]);
        DBCOMPILER_EXPECTS(it != chunk_lookup.end(),
                           "read_file_table_metadata: projected column missing from a row group");
        parquet_format::ColumnChunk const& column_chunk  = *it->second;
        parquet_format::ColumnMetaData const& chunk_meta = column_chunk.meta_data;
        FileColumnChunkMetadata chunk = locate_column_chunk(chunk_meta, row_group.num_rows);
        if (!is_vanilla) {
          validate_nvcomp_column_chunk(chunk_meta);
        } else {
          validate_vanilla_column_chunk(chunk_meta, column_types[col_idx], chunk);
          if (column_types[col_idx].type_id() == DataType::STRING && !chunk.has_dictionary) {
            DBCOMPILER_EXPECTS(
              column_chunk.__isset.offset_index_offset && column_chunk.__isset.offset_index_length,
              "read_file_table_metadata: a vanilla string chunk without a dictionary has no "
              "offset index");
            std::optional<std::int64_t> total_chars;
            if (chunk_meta.__isset.size_statistics &&
                chunk_meta.size_statistics.__isset.unencoded_byte_array_data_bytes) {
              total_chars = chunk_meta.size_statistics.unencoded_byte_array_data_bytes;
            }
            offset_index_locations.push_back(OffsetIndexLocation{column_chunk.offset_index_offset,
                                                                 column_chunk.offset_index_length,
                                                                 metadata.row_groups.size(),
                                                                 col_idx,
                                                                 total_chars});
          }
        }
        row_group_meta.column_chunks.push_back(std::move(chunk));
      }
      metadata.num_rows += row_group_meta.num_rows;
      metadata.row_groups.push_back(std::move(row_group_meta));
    }
    read_page_num_chars(paths[file_idx], offset_index_locations, metadata);
  }
  metadata.paths = std::move(paths);
  return metadata;
}

}  // namespace dbcompiler::io
