/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/custom_parquet.hpp>
#include <dbcompiler/io/detail/thrift_compact.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <parquet_types.h>  // generated from thrift/parquet.thrift into the build directory

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace dbcompiler::io {

std::vector<CustomParquetPageInfo> parse_custom_parquet_page_headers(
  std::uint8_t const* column_chunk, std::size_t column_chunk_size)
{
  std::vector<CustomParquetPageInfo> pages;
  std::size_t pos      = 0;
  bool seen_dictionary = false;
  bool seen_data       = false;
  while (pos < column_chunk_size) {
    parquet_format::PageHeader header;
    std::uint32_t const header_bytes =
      detail::deserialize_compact(header, column_chunk + pos, column_chunk_size - pos);

    DBCOMPILER_EXPECTS(
      header.compressed_page_size >= 0 &&
        header.uncompressed_page_size == header.compressed_page_size,
      "parse_custom_parquet_page_headers: page-level compressed pages are not supported",
      NotImplementedError);

    CustomParquetPageKind kind;
    std::int32_t num_values = 0;
    if (header.type == parquet_format::PageType::DICTIONARY_PAGE) {
      DBCOMPILER_EXPECTS(
        !seen_dictionary && !seen_data && header.__isset.dictionary_page_header,
        "parse_custom_parquet_page_headers: dictionary page must occur once before data pages");
      parquet_format::DictionaryPageHeader const& page = header.dictionary_page_header;
      DBCOMPILER_EXPECTS(
        page.encoding == parquet_format::Encoding::DBCOMPILER_CUSTOM,
        "parse_custom_parquet_page_headers: only custom-encoded pages are supported",
        NotImplementedError);
      DBCOMPILER_EXPECTS(page.num_values >= 0,
                         "parse_custom_parquet_page_headers: negative dictionary value count");
      kind            = CustomParquetPageKind::dictionary;
      num_values      = page.num_values;
      seen_dictionary = true;
    } else if (header.type == parquet_format::PageType::DATA_PAGE_V2) {
      DBCOMPILER_EXPECTS(header.__isset.data_page_header_v2,
                         "parse_custom_parquet_page_headers: DATA_PAGE_V2 has no page header");
      parquet_format::DataPageHeaderV2 const& page = header.data_page_header_v2;
      DBCOMPILER_EXPECTS(
        page.encoding == parquet_format::Encoding::DBCOMPILER_CUSTOM,
        "parse_custom_parquet_page_headers: only custom-encoded pages are supported",
        NotImplementedError);
      DBCOMPILER_EXPECTS(page.num_nulls == 0 && page.definition_levels_byte_length == 0 &&
                           page.repetition_levels_byte_length == 0,
                         "parse_custom_parquet_page_headers: pages with nulls or "
                         "repetition/definition levels are not supported",
                         NotImplementedError);
      DBCOMPILER_EXPECTS(
        page.num_rows == page.num_values && page.num_values >= 0,
        "parse_custom_parquet_page_headers: page row count does not match its value count");
      DBCOMPILER_EXPECTS(
        !page.is_compressed,
        "parse_custom_parquet_page_headers: page-level compressed pages are not supported",
        NotImplementedError);
      kind       = CustomParquetPageKind::data;
      num_values = page.num_values;
      seen_data  = true;
    } else {
      throw NotImplementedError{
        "parse_custom_parquet_page_headers: only DICTIONARY_PAGE and DATA_PAGE_V2 pages are "
        "supported"};
    }

    std::size_t const body_offset = pos + header_bytes;
    std::size_t const body_bytes  = static_cast<std::size_t>(header.compressed_page_size);
    DBCOMPILER_EXPECTS(
      body_offset + body_bytes <= column_chunk_size,
      "parse_custom_parquet_page_headers: page body extends past the column chunk");

    pages.push_back(
      CustomParquetPageInfo{kind, body_offset, header.compressed_page_size, num_values});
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

CustomParquetChunkLayout parse_custom_parquet_chunk_layout(std::uint8_t const* column_chunk,
                                                           std::size_t column_chunk_size)
{
  std::vector<CustomParquetPageInfo> const page_infos =
    parse_custom_parquet_page_headers(column_chunk, column_chunk_size);
  CustomParquetChunkLayout layout;
  layout.data_pages.reserve(page_infos.size());
  SizeType row_start = 0;
  for (CustomParquetPageInfo const& info : page_infos) {
    DBCOMPILER_EXPECTS(info.num_values > 0,
                       "parse_custom_parquet_chunk_layout: page has no values");
    CustomParquetPageLayout page;
    page.info                    = info;
    page.row_start               = info.kind == CustomParquetPageKind::data ? row_start : 0;
    std::size_t const body_bytes = static_cast<std::size_t>(info.page_size);
    std::size_t block_offset     = 0;
    DBCOMPILER_EXPECTS(body_bytes > 0,
                       "parse_custom_parquet_chunk_layout: page body has no compressed blocks");
    while (block_offset < body_bytes) {
      CompressedBlockHeader header = parse_compressed_block_header(
        column_chunk + info.body_offset + block_offset, body_bytes - block_offset);
      // The scan decompresses chunks in place, which relies on the writer aligning every chunk
      // relative to the column chunk start.
      DBCOMPILER_EXPECTS(
        (info.body_offset + block_offset + header.header_bytes + header.payload_pad) %
            compressed_block_payload_alignment ==
          0,
        "parse_custom_parquet_chunk_layout: block payload is misaligned relative to the column "
        "chunk "
        "start");
      std::size_t const block_bytes = header.block_bytes;
      page.blocks.push_back(CustomParquetCompressedBlock{std::move(header), block_offset});
      block_offset += block_bytes;
    }
    if (info.kind == CustomParquetPageKind::dictionary) {
      DBCOMPILER_EXPECTS(!layout.dictionary_page.has_value(),
                         "parse_custom_parquet_chunk_layout: multiple dictionary pages");
      layout.dictionary_page.emplace(std::move(page));
    } else {
      DBCOMPILER_EXPECTS(
        static_cast<std::uint64_t>(info.num_values) <=
          static_cast<std::uint64_t>(std::numeric_limits<SizeType>::max() - row_start),
        "parse_custom_parquet_chunk_layout: column chunk row count exceeds the SizeType range");
      row_start += static_cast<SizeType>(info.num_values);
      layout.data_pages.push_back(std::move(page));
    }
  }
  layout.num_rows = row_start;
  return layout;
}

}  // namespace dbcompiler::io
