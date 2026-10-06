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
#include <dbcompiler/io/nvcomp_parquet.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <parquet_types.h>  // generated from thrift/parquet.thrift into the build directory
#include <thrift/protocol/TCompactProtocol.h>
#include <thrift/transport/TBufferTransports.h>

#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler::io {
namespace {

namespace thrift_transport = apache::thrift::transport;
namespace thrift_protocol  = apache::thrift::protocol;

// Deserializes one thrift compact-protocol struct from `buffer` into `obj` and returns the consumed
// length.
template <typename ThriftStruct>
std::uint32_t deserialize_compact(ThriftStruct& obj,
                                  std::uint8_t const* buffer,
                                  std::size_t buffer_size)
{
  // TMemoryBuffer's OBSERVE mode reads the caller's buffer without taking ownership. The const_cast
  // is safe because no write ever happens through it.
  auto transport = std::make_shared<thrift_transport::TMemoryBuffer>(
    const_cast<std::uint8_t*>(buffer),
    static_cast<std::uint32_t>(std::min<std::size_t>(buffer_size, UINT32_MAX)),
    thrift_transport::TMemoryBuffer::OBSERVE);
  thrift_protocol::TCompactProtocolT<thrift_transport::TMemoryBuffer> protocol{transport};
  return obj.read(&protocol);
}

// Validates the NVCOMP framing marker of one deserialized footer.
void validate_framing_marker(parquet_format::FileMetaData const& footer)
{
  bool has_framing_marker = false;
  if (footer.__isset.key_value_metadata) {
    for (auto const& kv : footer.key_value_metadata) {
      if (kv.key == "nvcomp.framing.version") {
        DBCOMPILER_EXPECTS(kv.__isset.value && kv.value == nvcomp_framing_version,
                           "read_file_table_metadata: unsupported nvcomp.framing.version; "
                           "re-encode the file with the current parquet_writer");
        has_framing_marker = true;
      }
    }
  }
  DBCOMPILER_EXPECTS(has_framing_marker,
                     "read_file_table_metadata: file has no nvcomp.framing.version marker; only "
                     "NVCOMP-encoded parquet files written by parquet_writer are supported");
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
    validate_framing_marker(footer);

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
    }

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

      for (auto const& column_name : column_names) {
        auto const it = chunk_lookup.find(column_name);
        DBCOMPILER_EXPECTS(it != chunk_lookup.end(),
                           "read_file_table_metadata: projected column missing from a row group");
        parquet_format::ColumnMetaData const& chunk_meta = it->second->meta_data;

        bool has_nvcomp_encoding = false;
        for (auto const encoding : chunk_meta.encodings) {
          has_nvcomp_encoding = has_nvcomp_encoding || encoding == parquet_format::Encoding::NVCOMP;
        }
        DBCOMPILER_EXPECTS(has_nvcomp_encoding,
                           "read_file_table_metadata: column chunk is not NVCOMP-encoded",
                           NotImplementedError);
        DBCOMPILER_EXPECTS(chunk_meta.codec == parquet_format::CompressionCodec::UNCOMPRESSED,
                           "read_file_table_metadata: only the UNCOMPRESSED column chunk codec is "
                           "supported",
                           NotImplementedError);
        DBCOMPILER_EXPECTS(chunk_meta.num_values == row_group.num_rows,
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
        row_group_meta.column_chunks.push_back(
          FileColumnChunkMetadata{file_offset, chunk_meta.total_compressed_size, has_dictionary});
      }
      metadata.num_rows += row_group_meta.num_rows;
      metadata.row_groups.push_back(std::move(row_group_meta));
    }
  }
  metadata.paths = std::move(paths);
  return metadata;
}

std::vector<PageInfo> parse_page_headers(std::uint8_t const* column_chunk,
                                         std::size_t column_chunk_size)
{
  std::vector<PageInfo> pages;
  std::size_t pos      = 0;
  bool seen_dictionary = false;
  bool seen_data       = false;
  while (pos < column_chunk_size) {
    parquet_format::PageHeader header;
    std::uint32_t const header_bytes =
      deserialize_compact(header, column_chunk + pos, column_chunk_size - pos);

    DBCOMPILER_EXPECTS(header.compressed_page_size >= 0 &&
                         header.uncompressed_page_size == header.compressed_page_size,
                       "parse_page_headers: page-level compressed pages are not supported",
                       NotImplementedError);

    ParquetPageKind kind;
    std::int32_t num_values = 0;
    if (header.type == parquet_format::PageType::DICTIONARY_PAGE) {
      DBCOMPILER_EXPECTS(!seen_dictionary && !seen_data && header.__isset.dictionary_page_header,
                         "parse_page_headers: dictionary page must occur once before data pages");
      parquet_format::DictionaryPageHeader const& page = header.dictionary_page_header;
      DBCOMPILER_EXPECTS(page.encoding == parquet_format::Encoding::NVCOMP,
                         "parse_page_headers: only NVCOMP-encoded pages are supported",
                         NotImplementedError);
      DBCOMPILER_EXPECTS(page.num_values >= 0,
                         "parse_page_headers: negative dictionary value count");
      kind            = ParquetPageKind::dictionary;
      num_values      = page.num_values;
      seen_dictionary = true;
    } else if (header.type == parquet_format::PageType::DATA_PAGE_V2) {
      DBCOMPILER_EXPECTS(header.__isset.data_page_header_v2,
                         "parse_page_headers: DATA_PAGE_V2 has no page header");
      parquet_format::DataPageHeaderV2 const& page = header.data_page_header_v2;
      DBCOMPILER_EXPECTS(page.encoding == parquet_format::Encoding::NVCOMP,
                         "parse_page_headers: only NVCOMP-encoded pages are supported",
                         NotImplementedError);
      DBCOMPILER_EXPECTS(
        page.num_nulls == 0 && page.definition_levels_byte_length == 0 &&
          page.repetition_levels_byte_length == 0,
        "parse_page_headers: pages with nulls or repetition/definition levels are not supported",
        NotImplementedError);
      DBCOMPILER_EXPECTS(page.num_rows == page.num_values && page.num_values >= 0,
                         "parse_page_headers: page row count does not match its value count");
      DBCOMPILER_EXPECTS(!page.is_compressed,
                         "parse_page_headers: page-level compressed pages are not supported",
                         NotImplementedError);
      kind       = ParquetPageKind::data;
      num_values = page.num_values;
      seen_data  = true;
    } else {
      throw NotImplementedError{
        "parse_page_headers: only DICTIONARY_PAGE and DATA_PAGE_V2 pages are supported"};
    }

    std::size_t const body_offset = pos + header_bytes;
    std::size_t const body_bytes  = static_cast<std::size_t>(header.compressed_page_size);
    DBCOMPILER_EXPECTS(body_offset + body_bytes <= column_chunk_size,
                       "parse_page_headers: page body extends past the column chunk");

    pages.push_back(PageInfo{kind, body_offset, header.compressed_page_size, num_values});
    pos = body_offset + body_bytes;
  }
  return pages;
}

CompressedBlockHeader parse_compressed_block_header(std::uint8_t const* bytes, std::size_t size)
{
  DBCOMPILER_EXPECTS(size >= compressed_block_prefix_bytes,
                     "parse_compressed_block_header: truncated framing header");

  auto const read_le = [&](std::size_t offset, auto value_out) {
    std::memcpy(&value_out, bytes + offset, sizeof(value_out));
    return value_out;
  };

  CompressedBlockHeader header;
  auto const algorithm      = read_le(0, std::uint8_t{});
  header.algorithm          = static_cast<BlockAlgorithm>(algorithm);
  header.element_width      = read_le(1, std::uint8_t{});
  header.payload_pad        = read_le(2, std::uint16_t{});
  header.num_chunks         = read_le(4, std::uint32_t{});
  header.uncompressed_bytes = read_le(8, std::uint64_t{});
  header.chunk_bytes        = read_le(16, std::uint64_t{});
  header.header_bytes       = compressed_block_header_bytes(header.num_chunks);
  DBCOMPILER_EXPECTS(
    header.algorithm == BlockAlgorithm::cascaded || header.algorithm == BlockAlgorithm::snappy,
    "parse_compressed_block_header: unsupported compression algorithm");
  DBCOMPILER_EXPECTS(header.payload_pad < compressed_block_payload_alignment,
                     "parse_compressed_block_header: payload pad exceeds the fixed pad region");
  DBCOMPILER_EXPECTS(size >= header.header_bytes,
                     "parse_compressed_block_header: truncated per-chunk size list");

  if (header.uncompressed_bytes == 0) {
    DBCOMPILER_EXPECTS(header.num_chunks == 0,
                       "parse_compressed_block_header: empty block with a nonzero chunk count");
  } else {
    DBCOMPILER_EXPECTS(
      header.chunk_bytes > 0 &&
        header.num_chunks == divide_round_up(header.uncompressed_bytes, header.chunk_bytes),
      "parse_compressed_block_header: chunk count does not match the block's "
      "uncompressed size");
  }

  header.compressed_sizes.resize(header.num_chunks);
  header.chunk_offsets.resize(header.num_chunks);
  // Chunk strides are relative to the first chunk, so the walk stays payload-relative. The extent
  // ends at the last chunk's exact end; with the fixed pad region counted separately,
  // `block_bytes` is independent of `payload_pad`.
  std::size_t const payload_offset = header.header_bytes + header.payload_pad;
  std::size_t payload_cursor       = 0;
  std::size_t payload_extent       = 0;
  for (std::uint32_t chunk_idx = 0; chunk_idx < header.num_chunks; ++chunk_idx) {
    header.compressed_sizes[chunk_idx] = read_le(
      compressed_block_prefix_bytes + 8 * static_cast<std::size_t>(chunk_idx), std::uint64_t{});
    header.chunk_offsets[chunk_idx] = payload_offset + payload_cursor;
    payload_extent                  = payload_cursor + header.compressed_sizes[chunk_idx];
    payload_cursor                  = align_up(payload_extent, compressed_block_payload_alignment);
  }
  header.block_bytes = header.header_bytes + compressed_block_payload_alignment + payload_extent;
  DBCOMPILER_EXPECTS(header.block_bytes <= size,
                     "parse_compressed_block_header: compressed payload extends past the block");
  return header;
}

ParquetColumnChunkLayout parse_column_chunk_layout(std::uint8_t const* column_chunk,
                                                   std::size_t column_chunk_size)
{
  std::vector<PageInfo> const page_infos = parse_page_headers(column_chunk, column_chunk_size);
  ParquetColumnChunkLayout layout;
  layout.pages.reserve(page_infos.size());
  SizeType row_start = 0;
  for (PageInfo const& info : page_infos) {
    DBCOMPILER_EXPECTS(info.num_values > 0, "parse_column_chunk_layout: page has no values");
    ParquetPageLayout page;
    page.info                    = info;
    page.row_start               = info.kind == ParquetPageKind::data ? row_start : 0;
    std::size_t const body_bytes = static_cast<std::size_t>(info.page_size);
    std::size_t block_offset     = 0;
    DBCOMPILER_EXPECTS(body_bytes > 0,
                       "parse_column_chunk_layout: page body has no compressed blocks");
    while (block_offset < body_bytes) {
      CompressedBlockHeader header = parse_compressed_block_header(
        column_chunk + info.body_offset + block_offset, body_bytes - block_offset);
      // The scan decompresses chunks in place, which relies on the writer aligning every chunk
      // relative to the column chunk start.
      DBCOMPILER_EXPECTS(
        (info.body_offset + block_offset + header.header_bytes + header.payload_pad) %
            compressed_block_payload_alignment ==
          0,
        "parse_column_chunk_layout: block payload is misaligned relative to the column chunk "
        "start");
      std::size_t const block_bytes = header.block_bytes;
      page.blocks.push_back(ParquetPageCompressedBlock{std::move(header), block_offset});
      block_offset += block_bytes;
    }
    if (info.kind == ParquetPageKind::dictionary) {
      DBCOMPILER_EXPECTS(!layout.dictionary_page.has_value(),
                         "parse_column_chunk_layout: multiple dictionary pages");
      layout.dictionary_page.emplace(std::move(page));
    } else {
      DBCOMPILER_EXPECTS(
        static_cast<std::uint64_t>(info.num_values) <=
          static_cast<std::uint64_t>(std::numeric_limits<SizeType>::max() - row_start),
        "parse_column_chunk_layout: column chunk row count exceeds the SizeType range");
      row_start += static_cast<SizeType>(info.num_values);
      layout.pages.push_back(std::move(page));
    }
  }
  layout.num_rows = row_start;
  return layout;
}

}  // namespace dbcompiler::io
