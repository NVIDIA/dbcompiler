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

// Standalone tool that re-encodes a Parquet file with nvCOMP instead of the standard Parquet
// encodings, producing the NVCOMP-parquet files consumed by ParquetScanOperator. It parses the
// input footer with thrift to plan the output schema, reads the data one row group at a time with
// cuDF, and compresses it:
//
//   * Integer columns, string offsets, and dictionary codes -> nvCOMP Cascaded on the GPU.
//   * Floating-point columns                                -> Cascaded on unsigned raw bits.
//   * BYTE_ARRAY character data                             -> Snappy on the host.
//
// The result is a structurally valid Parquet file: PAR1 magic, one row group per input row group,
// one column chunk per column, and a thrift (TCompactProtocol) FileMetaData footer generated from
// the vendored thrift/parquet.thrift.
//
// A chunk whose cardinality is below 10% starts with one DICTIONARY_PAGE and stores Cascaded UInt32
// dictionary codes in its DATA_PAGE_V2 pages. Other chunks store encoded values directly in their
// DATA_PAGE_V2 pages.
//
// Every page is marked with the non-standard Encoding::NVCOMP added to that thrift file.
//
// No page-level general-string compressor is applied on top of the encoded blocks
// (CompressionCodec::UNCOMPRESSED).
//
// The per-page payload carries a self-describing framing of the compressed outputs (see
// CompressedBlock below) that places every compressed chunk at an
// io::compressed_block_payload_alignment-aligned offset relative to the column chunk's first page
// header, so the reader decompresses chunks directly from the staged page stream without alignment
// issues.
//
// Columns that actually contain nulls are rejected (this writer handles only flat, non-null
// columns). A column whose schema is OPTIONAL but that is null-free is accepted and written as
// REQUIRED. Every TPC-H column is non-null.
//
// Usage:
//   parquet_writer <input_path> <output_path> [data_page_size_bytes]
//
// e.g. parquet_writer /data/tpch/nation.parquet /tmp/nation.nvcomp.parquet

#include "parquet_types.h"  // generated from thrift/parquet.thrift into the build directory

#include <dbcompiler/compression/dictionary.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/io/detail/nvcomp_options.hpp>
#include <dbcompiler/io/nvcomp_parquet.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <nvcomp/cascaded.h>
#include <snappy.h>
#include <thrift/protocol/TCompactProtocol.h>
#include <thrift/transport/TBufferTransports.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace thrift_transport = apache::thrift::transport;
namespace thrift_protocol  = apache::thrift::protocol;

namespace {

using dbcompiler::align_up;
using dbcompiler::Buffer;
using dbcompiler::Column;
using dbcompiler::ColumnContents;
using dbcompiler::copy_to_device;
using dbcompiler::DataType;
using dbcompiler::DictionaryEncoding;
using dbcompiler::divide_round_up;
using dbcompiler::NotImplementedError;
using dbcompiler::NVCompError;
using dbcompiler::SizeType;
using dbcompiler::SystemError;
using dbcompiler::io::read_parquet_footer;
using dbcompiler::io::detail::cascaded_compress_opts;
using BlockAlgorithm = dbcompiler::io::BlockAlgorithm;

// Granularity at which each page buffer is split into chunks before being handed to the
// compressors. Cascaded caps a single chunk at 1 << 24 bytes, so this must stay at or below that
// bound.
constexpr std::size_t compression_chunk_bytes = std::size_t{1} << 16;  // 64KB

// Default target for the uncompressed size of one Parquet data page, overridable on the command
// line. A column chunk is split into pages of about this many bytes of source data.
constexpr std::size_t default_data_page_size_bytes = std::size_t{1} << 20;  // 1MB

// Upper bound on the configurable data page size.
constexpr std::size_t max_data_page_size_bytes = std::size_t{1} << 24;

// Dictionary encoding is selected independently for each nonempty column chunk when fewer than one
// in ten rows is distinct. The integer comparison in `should_dictionary_encode` is exact.
constexpr std::uint64_t dictionary_cardinality_ratio_denominator = 10;

bool should_dictionary_encode(SizeType cardinality, SizeType num_rows)
{
  return num_rows > 0 &&
         static_cast<std::uint64_t>(cardinality) * dictionary_cardinality_ratio_denominator <
           static_cast<std::uint64_t>(num_rows);
}

// Appends a little-endian scalar to a byte vector, used by the framing headers.
template <typename ScalarType>
void append_le(std::vector<std::uint8_t>& out, ScalarType value)
{
  std::uint8_t bytes[sizeof(ScalarType)];
  std::memcpy(bytes, &value, sizeof(ScalarType));
  out.insert(out.end(), bytes, bytes + sizeof(ScalarType));
}

// A single compressed buffer, framed so it can be decoded standalone. `CompressedBlock`s are the
// building blocks of a page body: a fixed-width page holds one cascaded block, a string page
// holds a cascaded offsets block followed by a Snappy chars block.
struct CompressedBlock {
  BlockAlgorithm algorithm       = BlockAlgorithm::cascaded;
  std::uint8_t element_width     = 1;
  std::size_t uncompressed_bytes = 0;           // total source bytes for all chunks
  std::vector<std::uint64_t> compressed_sizes;  // exact per-chunk compressed sizes
  // Compressed payload. Every chunk starts at an alignment-multiple offset relative to the
  // first chunk; gaps are zero-filled, and the payload ends at the last chunk's exact end.
  std::vector<std::uint8_t> payload;
  std::size_t compressed_payload_bytes = 0;  // sum of the per-chunk compressed sizes (no padding)

  [[nodiscard]] std::size_t header_bytes() const
  { return dbcompiler::io::compressed_block_header_bytes(compressed_sizes.size()); }

  // On-disk extent: framing header, fixed pad region, and the strided payload.
  [[nodiscard]] std::size_t block_bytes() const
  { return header_bytes() + dbcompiler::io::compressed_block_payload_alignment + payload.size(); }
};

// Compresses a host buffer with Google's Snappy and returns it as a CompressedBlock with
// algorithm = snappy. The buffer is split into compression_chunk_bytes chunks, each compressed as
// an independent standard Snappy stream so nvCOMP's batched Snappy decompressor can decode them
// on the GPU at scan time.
CompressedBlock snappy_compress_block(std::uint8_t const* host_data, std::size_t data_bytes)
{
  CompressedBlock block;
  block.algorithm              = BlockAlgorithm::snappy;
  block.element_width          = 1;  // characters
  block.uncompressed_bytes     = data_bytes;
  std::size_t const num_chunks = divide_round_up(data_bytes, compression_chunk_bytes);
  block.compressed_sizes.reserve(num_chunks);

  for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    std::size_t const chunk_offset = chunk_idx * compression_chunk_bytes;
    std::size_t const chunk_bytes  = std::min(compression_chunk_bytes, data_bytes - chunk_offset);
    // Start each chunk at the next aligned stride (the resize zero-fills the gap) and trim it to
    // the exact compressed size afterwards.
    block.payload.resize(
      align_up(block.payload.size(), dbcompiler::io::compressed_block_payload_alignment), 0);
    std::size_t const payload_offset = block.payload.size();
    block.payload.resize(payload_offset + snappy::MaxCompressedLength(chunk_bytes));
    std::size_t compressed_bytes = 0;
    snappy::RawCompress(reinterpret_cast<char const*>(host_data + chunk_offset),
                        chunk_bytes,
                        reinterpret_cast<char*>(block.payload.data() + payload_offset),
                        &compressed_bytes);
    block.payload.resize(payload_offset + compressed_bytes);
    block.compressed_sizes.push_back(compressed_bytes);
    block.compressed_payload_bytes += compressed_bytes;
  }
  return block;
}

// Compresses a contiguous device buffer with the cascaded low-level batched API and returns it
// framed as a CompressedBlock. `element_width` is the logical element width recorded in the
// framing header; `compress_opts` selects the Cascaded options for the column's data type.
// FIXME: This interface is compressing a single page at a time, which is inefficient. A more
// efficient interface would compress all pages in a column chunk at once.
CompressedBlock cascaded_compress_block(void const* device_data,
                                        std::size_t data_bytes,
                                        std::size_t element_width,
                                        nvcompBatchedCascadedCompressOpts_t compress_opts,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  CompressedBlock block;
  block.algorithm          = BlockAlgorithm::cascaded;
  block.element_width      = static_cast<std::uint8_t>(element_width);
  block.uncompressed_bytes = data_bytes;

  // An empty block has no chunks and an empty payload.
  if (data_bytes == 0) { return block; }

  std::size_t const num_chunks = divide_round_up(data_bytes, compression_chunk_bytes);

  nvcompAlignmentRequirements_t alignment{};
  DBCOMPILER_NVCOMP_TRY(
    nvcompBatchedCascadedCompressGetRequiredAlignments(compress_opts, &alignment));
  std::size_t const input_alignment = std::max<std::size_t>(alignment.input, 1);
  DBCOMPILER_EXPECTS(reinterpret_cast<std::uintptr_t>(device_data) % input_alignment == 0,
                     "parquet_writer: Cascaded compression input is misaligned");

  // Describe each input chunk by its device pointer and byte size.
  std::vector<void const*> host_uncompressed_ptrs(num_chunks);
  std::vector<std::size_t> host_uncompressed_bytes(num_chunks);
  auto const* data_base                    = static_cast<std::uint8_t const*>(device_data);
  std::size_t max_uncompressed_chunk_bytes = 0;
  for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    std::size_t const chunk_offset = chunk_idx * compression_chunk_bytes;
    std::size_t const chunk_bytes  = std::min(compression_chunk_bytes, data_bytes - chunk_offset);
    host_uncompressed_ptrs[chunk_idx]  = data_base + chunk_offset;
    host_uncompressed_bytes[chunk_idx] = chunk_bytes;
    max_uncompressed_chunk_bytes       = std::max(max_uncompressed_chunk_bytes, chunk_bytes);
  }
  auto device_uncompressed_ptrs  = copy_to_device(host_uncompressed_ptrs, stream, mr);
  auto device_uncompressed_bytes = copy_to_device(host_uncompressed_bytes, stream, mr);

  // Query alignment, maximum compressed chunk size, and temp size from the compressor.
  std::size_t max_compressed_chunk_bytes = 0;
  std::size_t temp_bytes                 = 0;
  DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedCompressGetMaxOutputChunkSize(
    max_uncompressed_chunk_bytes, compress_opts, &max_compressed_chunk_bytes));
  DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedCompressGetTempSize(num_chunks,
                                                                 max_uncompressed_chunk_bytes,
                                                                 compress_opts,
                                                                 &temp_bytes,
                                                                 data_bytes,
                                                                 stream.get()));

  // Size and lay out the per-chunk output buffers, honoring the required output alignment.
  std::size_t const output_stride = align_up(max_compressed_chunk_bytes, alignment.output);
  rmm::device_buffer device_compressed_pool(num_chunks * output_stride, stream, mr);
  std::vector<void*> host_compressed_ptrs(num_chunks);
  auto* compressed_base = static_cast<std::uint8_t*>(device_compressed_pool.data());
  for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    host_compressed_ptrs[chunk_idx] = compressed_base + chunk_idx * output_stride;
  }
  auto device_compressed_ptrs = copy_to_device(host_compressed_ptrs, stream, mr);
  rmm::device_uvector<std::size_t> device_compressed_bytes(num_chunks, stream, mr);
  rmm::device_uvector<nvcompStatus_t> device_statuses(num_chunks, stream, mr);
  rmm::device_buffer device_temp(temp_bytes, stream, mr);

  DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedCompressAsync(device_uncompressed_ptrs->data(),
                                                           device_uncompressed_bytes->data(),
                                                           max_uncompressed_chunk_bytes,
                                                           num_chunks,
                                                           device_temp.data(),
                                                           temp_bytes,
                                                           device_compressed_ptrs->data(),
                                                           device_compressed_bytes.data(),
                                                           compress_opts,
                                                           device_statuses.data(),
                                                           stream.get()));

  // Pull the per-chunk statuses and compressed sizes back to the host so failures are reported and
  // the packed output can be sized.
  std::vector<std::size_t> host_compressed_bytes(num_chunks);
  std::vector<nvcompStatus_t> host_statuses(num_chunks);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_compressed_bytes.data(),
                                      device_compressed_bytes.data(),
                                      num_chunks * sizeof(std::size_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_statuses.data(),
                                      device_statuses.data(),
                                      num_chunks * sizeof(nvcompStatus_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();
  for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    if (host_statuses[chunk_idx] != nvcompSuccess) {
      throw NVCompError{"parquet_writer: Cascaded compression failed for chunk " +
                        std::to_string(chunk_idx) + " with status " +
                        std::to_string(static_cast<int>(host_statuses[chunk_idx]))};
    }
  }

  std::size_t const total_compressed =
    std::accumulate(host_compressed_bytes.begin(), host_compressed_bytes.end(), std::size_t{0});

  // Lay the payload out at aligned strides (zero-filled gaps) and copy each strided device chunk
  // directly into its position in the output.
  block.compressed_sizes.assign(host_compressed_bytes.begin(), host_compressed_bytes.end());
  std::vector<std::size_t> payload_offsets(num_chunks);
  std::size_t payload_extent = 0;
  for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    payload_offsets[chunk_idx] =
      align_up(payload_extent, dbcompiler::io::compressed_block_payload_alignment);
    payload_extent = payload_offsets[chunk_idx] + host_compressed_bytes[chunk_idx];
  }
  block.payload.assign(payload_extent, 0);
  for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    std::size_t const compressed_bytes = host_compressed_bytes[chunk_idx];
    if (compressed_bytes != 0) {
      DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(block.payload.data() + payload_offsets[chunk_idx],
                                          compressed_base + chunk_idx * output_stride,
                                          compressed_bytes,
                                          cudaMemcpyDeviceToHost,
                                          stream.get()));
    }
  }
  stream.sync();

  block.compressed_payload_bytes = total_compressed;
  return block;
}

// Logical annotation carried into the output schema for a column.
enum class LogicalKind { none, decimal, date, string };

// Plan for encoding one column, derived from the input footer's SchemaElement.
struct ColumnPlan {
  parquet_format::Type::type physical_type = parquet_format::Type::INT32;
  std::size_t element_width                = 0;  // element width in bytes; 0 for strings
  LogicalKind logical                      = LogicalKind::none;
  int precision                            = 0;  // decimal only
  int scale                                = 0;  // decimal only
};

// Selects the Cascaded integer representation matching a fixed-width Parquet physical type.
nvcompBatchedCascadedCompressOpts_t cascaded_compress_opts(ColumnPlan const& plan)
{
  switch (plan.physical_type) {
    case parquet_format::Type::INT32: return cascaded_compress_opts(NVCOMP_TYPE_INT);
    case parquet_format::Type::INT64: return cascaded_compress_opts(NVCOMP_TYPE_LONGLONG);
    case parquet_format::Type::FLOAT: return cascaded_compress_opts(NVCOMP_TYPE_UINT);
    case parquet_format::Type::DOUBLE: return cascaded_compress_opts(NVCOMP_TYPE_ULONGLONG);
    default:
      throw NotImplementedError{
        "parquet_writer: no Cascaded representation for the fixed-width column type"};
  }
}

// Decides how to encode a column from its input SchemaElement, or throws NotImplementedError for
// anything this writer does not handle (nested columns, booleans, INT96, decimals wider than 64
// bits, ...). Nullability is not rejected here: an OPTIONAL column whose data is null-free is
// accepted and written as REQUIRED; actual nulls are rejected per row group.
ColumnPlan plan_column(parquet_format::SchemaElement const& element)
{
  DBCOMPILER_EXPECTS(!element.__isset.num_children || element.num_children == 0,
                     "parquet_writer: nested columns are not supported",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(!element.__isset.repetition_type ||
                       element.repetition_type != parquet_format::FieldRepetitionType::REPEATED,
                     "parquet_writer: REPEATED columns are not supported",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(element.__isset.type, "parquet_writer: schema element has no physical type");

  bool const is_decimal = element.__isset.converted_type &&
                          element.converted_type == parquet_format::ConvertedType::DECIMAL;
  if (is_decimal) {
    // Only decimals stored as INT64 are handled. Narrower or wider physical types would need a
    // cast.
    DBCOMPILER_EXPECTS(element.type == parquet_format::Type::INT64,
                       "parquet_writer: only INT64-backed decimals are supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(element.__isset.precision && element.precision <= 18,
                       "parquet_writer: decimal precision > 18 is not supported",
                       NotImplementedError);
    return {parquet_format::Type::INT64, 8, LogicalKind::decimal, element.precision, element.scale};
  }

  bool const is_date =
    element.__isset.converted_type && element.converted_type == parquet_format::ConvertedType::DATE;
  bool const is_utf8 =
    element.__isset.converted_type && element.converted_type == parquet_format::ConvertedType::UTF8;

  switch (element.type) {
    case parquet_format::Type::INT32:
      return {
        parquet_format::Type::INT32, 4, is_date ? LogicalKind::date : LogicalKind::none, 0, 0};
    case parquet_format::Type::INT64:
      return {parquet_format::Type::INT64, 8, LogicalKind::none, 0, 0};
    case parquet_format::Type::FLOAT:
      return {parquet_format::Type::FLOAT, 4, LogicalKind::none, 0, 0};
    case parquet_format::Type::DOUBLE:
      return {parquet_format::Type::DOUBLE, 8, LogicalKind::none, 0, 0};
    case parquet_format::Type::BYTE_ARRAY:
      DBCOMPILER_EXPECTS(is_utf8,
                         "parquet_writer: only UTF-8 BYTE_ARRAY columns are supported",
                         NotImplementedError);
      return {parquet_format::Type::BYTE_ARRAY, 0, LogicalKind::string, 0, 0};
    default:
      throw NotImplementedError{"parquet_writer: unsupported physical type for column " +
                                element.name};
  }
}

// Short human-readable type name for the per-column report.
std::string plan_type_name(ColumnPlan const& plan)
{
  switch (plan.logical) {
    case LogicalKind::decimal:
      return "DECIMAL(" + std::to_string(plan.precision) + "," + std::to_string(plan.scale) + ")";
    case LogicalKind::date: return "DATE";
    case LogicalKind::string: return "STRING";
    case LogicalKind::none: break;
  }
  switch (plan.physical_type) {
    case parquet_format::Type::INT32: return "INT32";
    case parquet_format::Type::INT64: return "INT64";
    case parquet_format::Type::FLOAT: return "FLOAT";
    case parquet_format::Type::DOUBLE: return "DOUBLE";
    default: return "UNKNOWN";
  }
}

// Builds the leaf SchemaElement for a planned column in the output footer, mirroring the standard
// Parquet logical-type annotations so the file is self-describing. Both the deprecated
// ConvertedType and the LogicalType are populated, as recommended for format v1 compatibility.
parquet_format::SchemaElement make_schema_element(ColumnPlan const& plan, std::string const& name)
{
  parquet_format::SchemaElement element;
  element.__set_name(name);
  element.__set_type(plan.physical_type);
  // The writer only supports flat, non-nullable columns, so the repetition type is REQUIRED.
  element.__set_repetition_type(parquet_format::FieldRepetitionType::REQUIRED);

  switch (plan.logical) {
    case LogicalKind::decimal: {
      element.__set_converted_type(parquet_format::ConvertedType::DECIMAL);
      element.__set_scale(plan.scale);
      element.__set_precision(plan.precision);
      parquet_format::DecimalType decimal_type;
      decimal_type.__set_scale(plan.scale);
      decimal_type.__set_precision(plan.precision);
      parquet_format::LogicalType logical_type;
      logical_type.__set_DECIMAL(decimal_type);
      element.__set_logicalType(logical_type);
      break;
    }
    case LogicalKind::date: {
      element.__set_converted_type(parquet_format::ConvertedType::DATE);
      parquet_format::LogicalType logical_type;
      logical_type.__set_DATE(parquet_format::DateType{});
      element.__set_logicalType(logical_type);
      break;
    }
    case LogicalKind::string: {
      element.__set_converted_type(parquet_format::ConvertedType::UTF8);
      parquet_format::LogicalType logical_type;
      logical_type.__set_STRING(parquet_format::StringType{});
      element.__set_logicalType(logical_type);
      break;
    }
    case LogicalKind::none: break;
  }
  return element;
}

// Serializes a thrift struct with the compact protocol into a byte string (used for page headers
// and the file footer).
template <typename ThriftStruct>
std::string serialize_compact(ThriftStruct const& obj)
{
  auto transport = std::make_shared<thrift_transport::TMemoryBuffer>();
  thrift_protocol::TCompactProtocolFactoryT<thrift_transport::TMemoryBuffer> factory;
  std::shared_ptr<thrift_protocol::TProtocol> protocol = factory.getProtocol(transport);
  obj.write(protocol.get());
  std::uint8_t* buffer_ptr = nullptr;
  std::uint32_t buffer_len = 0;
  transport->getBuffer(&buffer_ptr, &buffer_len);
  return std::string(reinterpret_cast<char const*>(buffer_ptr), buffer_len);
}

// Thin wrapper over an output stream that tracks the current byte offset (needed for the column
// chunk / row group offsets recorded in the footer). The stream throws on any write error.
class FileWriter {
 public:
  explicit FileWriter(std::string const& path) : out_(path, std::ios::binary | std::ios::trunc)
  {
    DBCOMPILER_EXPECTS(out_.good(), "parquet_writer: could not open the output file", SystemError);
    out_.exceptions(std::ios::failbit | std::ios::badbit);
  }

  void write(void const* data, std::size_t bytes)
  {
    out_.write(static_cast<char const*>(data), static_cast<std::streamsize>(bytes));
    offset_ += static_cast<std::int64_t>(bytes);
  }
  void write(std::string const& bytes) { write(bytes.data(), bytes.size()); }
  void write(std::vector<std::uint8_t> const& bytes) { write(bytes.data(), bytes.size()); }

  [[nodiscard]] std::int64_t offset() const { return offset_; }
  void close() { out_.close(); }

 private:
  std::ofstream out_;
  std::int64_t offset_ = 0;
};

// Pads the output with zeros to the next `column_chunk_file_alignment` boundary.
void pad_to_column_chunk_alignment(FileWriter& writer)
{
  constexpr std::size_t alignment = dbcompiler::io::column_chunk_file_alignment;
  std::size_t const remainder     = static_cast<std::size_t>(writer.offset()) % alignment;
  if (remainder != 0) {
    std::vector<std::uint8_t> const zeros(alignment - remainder, 0);
    writer.write(zeros);
  }
}

// Builds a DATA_PAGE_V2 header for a page holding `num_values` required values encoded with
// NVCOMP. The column is REQUIRED and flat, so there are no definition/repetition levels (both byte
// lengths are 0) and num_nulls is 0. The whole page body is the data section, stored without a
// page-level codec.
parquet_format::PageHeader make_data_page_v2_header(std::int32_t num_values,
                                                    std::int32_t payload_bytes)
{
  parquet_format::DataPageHeaderV2 data_page_header;
  data_page_header.__set_num_values(num_values);
  data_page_header.__set_num_nulls(0);
  data_page_header.__set_num_rows(num_values);
  data_page_header.__set_encoding(parquet_format::Encoding::NVCOMP);
  data_page_header.__set_definition_levels_byte_length(0);
  data_page_header.__set_repetition_levels_byte_length(0);
  data_page_header.__set_is_compressed(false);

  parquet_format::PageHeader page_header;
  page_header.__set_type(parquet_format::PageType::DATA_PAGE_V2);
  page_header.__set_uncompressed_page_size(payload_bytes);
  page_header.__set_compressed_page_size(payload_bytes);
  page_header.__set_data_page_header_v2(data_page_header);
  return page_header;
}

// Builds a DICTIONARY_PAGE header for `num_values` distinct values. The page body uses the same
// private NVCOMP block framing as data pages rather than Parquet's standard PLAIN dictionary body.
parquet_format::PageHeader make_dictionary_page_header(std::int32_t num_values,
                                                       std::int32_t payload_bytes)
{
  parquet_format::DictionaryPageHeader dictionary_page_header;
  dictionary_page_header.__set_num_values(num_values);
  dictionary_page_header.__set_encoding(parquet_format::Encoding::NVCOMP);
  dictionary_page_header.__set_is_sorted(false);

  parquet_format::PageHeader page_header;
  page_header.__set_type(parquet_format::PageType::DICTIONARY_PAGE);
  page_header.__set_uncompressed_page_size(payload_bytes);
  page_header.__set_compressed_page_size(payload_bytes);
  page_header.__set_dictionary_page_header(dictionary_page_header);
  return page_header;
}

// Running totals reported per column at the end of the run. These stats feed the console output
// only; they are not used to write the output Parquet file.
struct ColumnStats {
  std::uint64_t source_bytes      = 0;  // dense logical input bytes (values, or offsets + chars)
  std::uint64_t stored_bytes      = 0;  // page body bytes written
  std::uint64_t pages             = 0;  // dictionary and data pages written
  std::uint64_t dictionary_chunks = 0;  // chunks selected by the cardinality heuristic
  std::uint64_t dictionary_values = 0;  // distinct values across selected chunks
};

// Outcome of writing one page.
struct PageWriteResult {
  std::int64_t header_bytes  = 0;  // serialized PageHeader length
  std::int64_t payload_bytes = 0;  // page body bytes written
};

// Serializes one block into `body` starting at `block_start_in_chunk`, its offset relative to the
// column chunk's first page header: the framing header, a leading pad that aligns the first chunk
// relative to the column chunk start, the strided payload (whose strides keep the remaining
// chunks aligned), and the tail remainder of the fixed pad region.
void append_block(std::vector<std::uint8_t>& body,
                  CompressedBlock const& block,
                  std::size_t block_start_in_chunk)
{
  constexpr std::size_t alignment = dbcompiler::io::compressed_block_payload_alignment;
  std::size_t const header_end    = block_start_in_chunk + block.header_bytes();
  std::size_t const payload_pad   = (alignment - header_end % alignment) % alignment;

  append_le<std::uint8_t>(body, static_cast<std::uint8_t>(block.algorithm));
  append_le<std::uint8_t>(body, block.element_width);
  append_le<std::uint16_t>(body, static_cast<std::uint16_t>(payload_pad));
  append_le<std::uint32_t>(body, static_cast<std::uint32_t>(block.compressed_sizes.size()));
  append_le<std::uint64_t>(body, static_cast<std::uint64_t>(block.uncompressed_bytes));
  append_le<std::uint64_t>(body, static_cast<std::uint64_t>(compression_chunk_bytes));
  for (std::uint64_t const compressed_size : block.compressed_sizes) {
    append_le<std::uint64_t>(body, compressed_size);
  }
  body.insert(body.end(), payload_pad, 0);
  body.insert(body.end(), block.payload.begin(), block.payload.end());
  body.insert(body.end(), alignment - payload_pad, 0);
}

enum class EncodedPageKind { dictionary, data };

// Writes one dictionary or data page: its serialized header followed by the page body assembled
// from `blocks`. `chunk_first_page_offset` is the file offset of the column chunk's first page
// header; block payload pads are computed relative to it because the scanner stages and decodes
// each column chunk from that offset. The page header is serialized before the body is assembled
// (its length shifts the body, and the body size is independent of the pads).
PageWriteResult write_page(FileWriter& writer,
                           std::int64_t chunk_first_page_offset,
                           EncodedPageKind page_kind,
                           std::int64_t num_values,
                           std::vector<CompressedBlock const*> const& blocks)
{
  std::size_t body_bytes = 0;
  for (CompressedBlock const* block : blocks) {
    body_bytes += block->block_bytes();
  }
  DBCOMPILER_EXPECTS(
    body_bytes <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
    "parquet_writer: page payload exceeds the signed 32-bit Parquet page-size range");

  parquet_format::PageHeader const header =
    page_kind == EncodedPageKind::dictionary
      ? make_dictionary_page_header(static_cast<std::int32_t>(num_values),
                                    static_cast<std::int32_t>(body_bytes))
      : make_data_page_v2_header(static_cast<std::int32_t>(num_values),
                                 static_cast<std::int32_t>(body_bytes));
  std::string const header_bytes = serialize_compact(header);

  std::vector<std::uint8_t> body;
  body.reserve(body_bytes);
  std::size_t const body_start_in_chunk =
    static_cast<std::size_t>(writer.offset() - chunk_first_page_offset) + header_bytes.size();
  for (CompressedBlock const* block : blocks) {
    append_block(body, *block, body_start_in_chunk + body.size());
  }

  writer.write(header_bytes);
  writer.write(body);
  return {static_cast<std::int64_t>(header_bytes.size()), static_cast<std::int64_t>(body.size())};
}

// Assembles the ColumnChunk metadata shared by both column writers.
parquet_format::ColumnChunk make_column_chunk(parquet_format::Type::type physical_type,
                                              std::string const& name,
                                              std::int64_t num_values,
                                              std::int64_t total_bytes,
                                              std::int64_t data_page_offset,
                                              std::optional<std::int64_t> dictionary_page_offset)
{
  parquet_format::ColumnMetaData column_meta;
  column_meta.__set_type(physical_type);
  column_meta.__set_encodings({parquet_format::Encoding::NVCOMP});
  column_meta.__set_path_in_schema({name});
  column_meta.__set_codec(parquet_format::CompressionCodec::UNCOMPRESSED);
  column_meta.__set_num_values(num_values);
  // `total_bytes` (page headers plus page bodies) fills both footer size fields, as there is no
  // page-level codec.
  column_meta.__set_total_uncompressed_size(total_bytes);
  column_meta.__set_total_compressed_size(total_bytes);
  column_meta.__set_data_page_offset(data_page_offset);
  if (dictionary_page_offset.has_value()) {
    column_meta.__set_dictionary_page_offset(*dictionary_page_offset);
  }

  parquet_format::ColumnChunk column_chunk;
  column_chunk.__set_file_offset(0);  // deprecated field; writers should set 0
  column_chunk.__set_meta_data(column_meta);
  return column_chunk;
}

// Row granularity that keeps every data page's destination aligned for the reader's direct
// decode. ParquetScanOperator decompresses each fixed-width page straight into element
// `row_start` of the dense column output and rejects the file unless that destination byte
// offset meets the cascaded decompressor's output alignment, so page row counts must be
// multiples of this value. Taking the max with the static header constant mirrors the scanner's
// conservative alignment check.
std::int64_t page_alignment_rows(std::size_t element_width)
{
  nvcompAlignmentRequirements_t requirements{};
  DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedDecompressGetRequiredAlignments(
    nvcompBatchedCascadedDecompressDefaultOpts, &requirements));
  std::size_t const out_align =
    std::max<std::size_t>(requirements.output, nvcompCascadedRequiredDecompressionAlignment);
  return static_cast<std::int64_t>(out_align / std::gcd(out_align, element_width));
}

// Builds a dbcompiler view/copy of a null-free cuDF column for the non-destructive dictionary
// encoder. Fixed-width data is borrowed directly. Strings are converted to StringViews because
// `encode_dictionary` compares those values by content; the cuDF offsets and chars remain owned by
// `column` so the dense writer can still use them when the candidate is rejected.
std::unique_ptr<Column> make_dictionary_source_column(cudf::column_view const& column,
                                                      cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(column.size() >= 0 && static_cast<std::uint64_t>(column.size()) <=
                                             std::numeric_limits<SizeType>::max(),
                     "parquet_writer: column row count exceeds the SizeType range");
  SizeType const num_rows = static_cast<SizeType>(column.size());
  DataType const type     = dbcompiler::cudf_type_to_dbcompiler(column.type(), false);

  if (column.type().id() == cudf::type_id::STRING) {
    cudf::strings_column_view const strings{column};
    cudf::column_view const offsets = strings.offsets();
    ColumnContents contents         = [&] {
      if (offsets.type().id() == cudf::type_id::INT64) {
        return dbcompiler::convert_offsets_to_string_column<std::int64_t>(
          offsets.head<std::int64_t>() + column.offset(),
          strings.chars_begin(stream),
          num_rows,
          stream,
          mr);
      }
      DBCOMPILER_EXPECTS(offsets.type().id() == cudf::type_id::INT32,
                         "parquet_writer: string offsets must be INT32 or INT64");
      return dbcompiler::convert_offsets_to_string_column<std::int32_t>(
        offsets.head<std::int32_t>() + column.offset(),
        strings.chars_begin(stream),
        num_rows,
        stream,
        mr);
    }();
    contents.type = type;
    return std::make_unique<Column>(std::move(contents));
  }

  std::size_t const element_width = dbcompiler::fixed_element_size(type.type_id());
  std::size_t const data_bytes    = static_cast<std::size_t>(num_rows) * element_width;
  std::uint8_t const* values =
    column.head<std::uint8_t>() + static_cast<std::size_t>(column.offset()) * element_width;
  return std::make_unique<Column>(type, num_rows, Buffer{values, data_bytes, mr});
}

// Writes one dictionary-encoded column chunk. The dictionary page stores typed distinct values; a
// string dictionary stores Cascaded Int64 end offsets followed by Snappy characters. Every data
// page contains Cascaded UInt32 codes into that dictionary.
parquet_format::ColumnChunk write_dictionary_column(FileWriter& writer,
                                                    ColumnPlan const& plan,
                                                    std::string const& name,
                                                    DictionaryEncoding const& encoding,
                                                    std::size_t data_page_size_bytes,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr,
                                                    ColumnStats& stats)
{
  std::int64_t const num_rows = static_cast<std::int64_t>(encoding.codes.size());
  DBCOMPILER_EXPECTS(encoding.cardinality > 0,
                     "parquet_writer: a nonempty dictionary chunk has no dictionary values");

  std::int64_t const dictionary_page_offset = writer.offset();
  std::int64_t total_bytes                  = 0;

  // Step 1: Builds and writes the single DICTIONARY_PAGE.
  PageWriteResult dictionary_page;
  if (plan.logical == LogicalKind::string) {
    // String dictionaries: convert StringViews to offsets/chars, compress offsets with Cascaded and
    // chars with Snappy.
    dbcompiler::OffsetCharsBuffers dictionary_strings =
      dbcompiler::convert_string_column_to_offsets<std::int64_t>(
        static_cast<unsigned long long const*>(encoding.dictionary_values->data()),
        static_cast<char const*>(encoding.dictionary_varlen->data()),
        encoding.cardinality,
        stream,
        mr);
    std::size_t const offsets_bytes =
      static_cast<std::size_t>(encoding.cardinality) * sizeof(std::int64_t);
    std::int64_t const* dictionary_offsets =
      static_cast<std::int64_t const*>(dictionary_strings.offsets->data()) + 1;
    CompressedBlock const offsets_block =
      cascaded_compress_block(dictionary_offsets,
                              offsets_bytes,
                              sizeof(std::int64_t),
                              cascaded_compress_opts(NVCOMP_TYPE_LONGLONG),
                              stream,
                              mr);

    std::vector<std::uint8_t> host_chars(dictionary_strings.total_chars);
    if (!host_chars.empty()) {
      DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_chars.data(),
                                          dictionary_strings.chars->data(),
                                          host_chars.size(),
                                          cudaMemcpyDeviceToHost,
                                          stream.get()));
      stream.sync();
    }
    CompressedBlock const chars_block = snappy_compress_block(host_chars.data(), host_chars.size());
    dictionary_page                   = write_page(writer,
                                                   dictionary_page_offset,
                                                   EncodedPageKind::dictionary,
                                                   encoding.cardinality,
                                                   {&offsets_block, &chars_block});
  } else {
    // Fixed-width dictionaries: compress distinct values with Cascaded.
    std::size_t const dictionary_bytes =
      static_cast<std::size_t>(encoding.cardinality) * plan.element_width;
    CompressedBlock const values_block = cascaded_compress_block(encoding.dictionary_values->data(),
                                                                 dictionary_bytes,
                                                                 plan.element_width,
                                                                 cascaded_compress_opts(plan),
                                                                 stream,
                                                                 mr);
    dictionary_page                    = write_page(writer,
                                                    dictionary_page_offset,
                                                    EncodedPageKind::dictionary,
                                                    encoding.cardinality,
                                                    {&values_block});
  }
  total_bytes += dictionary_page.header_bytes + dictionary_page.payload_bytes;
  stats.stored_bytes += static_cast<std::uint64_t>(dictionary_page.payload_bytes);
  stats.pages += 1;
  stats.dictionary_chunks += 1;
  stats.dictionary_values += encoding.cardinality;

  // Step 2: Writes DATA_PAGE_V2 pages containing dictionary codes.
  std::int64_t const data_page_offset = writer.offset();
  std::size_t constexpr code_width    = sizeof(SizeType);
  std::int64_t const alignment_rows   = page_alignment_rows(code_width);
  std::int64_t const requested_rows =
    std::max<std::int64_t>(1, static_cast<std::int64_t>(data_page_size_bytes / code_width));
  std::int64_t const rows_per_page =
    std::max(alignment_rows, requested_rows / alignment_rows * alignment_rows);

  for (std::int64_t row_start = 0; row_start < num_rows; row_start += rows_per_page) {
    std::int64_t const row_end        = std::min(num_rows, row_start + rows_per_page);
    std::int64_t const page_rows      = row_end - row_start;
    std::size_t const page_bytes      = static_cast<std::size_t>(page_rows) * code_width;
    SizeType const* page_codes        = encoding.codes.data() + static_cast<std::size_t>(row_start);
    CompressedBlock const codes_block = cascaded_compress_block(
      page_codes, page_bytes, code_width, cascaded_compress_opts(NVCOMP_TYPE_UINT), stream, mr);
    PageWriteResult const page =
      write_page(writer, dictionary_page_offset, EncodedPageKind::data, page_rows, {&codes_block});
    total_bytes += page.header_bytes + page.payload_bytes;
    stats.stored_bytes += static_cast<std::uint64_t>(page.payload_bytes);
    stats.pages += 1;
  }

  return make_column_chunk(
    plan.physical_type, name, num_rows, total_bytes, data_page_offset, dictionary_page_offset);
}

// Encodes one fixed-width column chunk into one or more NVCOMP-encoded data pages, writing them
// to the output file and returning the assembled ColumnChunk metadata.
parquet_format::ColumnChunk write_fixed_width_column(FileWriter& writer,
                                                     ColumnPlan const& plan,
                                                     std::string const& name,
                                                     cudf::column_view const& column,
                                                     std::size_t data_page_size_bytes,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr,
                                                     ColumnStats& stats)
{
  auto const num_rows                  = static_cast<std::int64_t>(column.size());
  std::int64_t const first_page_offset = writer.offset();
  std::int64_t total_bytes             = 0;  // on disk: page headers + page bodies

  std::size_t const element_width = plan.element_width;
  std::uint8_t const* values =
    column.head<std::uint8_t>() + static_cast<std::size_t>(column.offset()) * element_width;
  // Cut pages at a multiple of the alignment granularity so every page starts at a destination
  // the scanner can decode into directly; only the final page may be ragged.
  std::int64_t const alignment_rows = page_alignment_rows(element_width);
  std::int64_t const requested_rows =
    std::max<std::int64_t>(1, static_cast<std::int64_t>(data_page_size_bytes / element_width));
  std::int64_t const rows_per_page =
    std::max(alignment_rows, requested_rows / alignment_rows * alignment_rows);

  for (std::int64_t row_start = 0; row_start < num_rows; row_start += rows_per_page) {
    std::int64_t const row_end   = std::min(num_rows, row_start + rows_per_page);
    std::int64_t const page_rows = row_end - row_start;
    std::size_t const page_bytes = static_cast<std::size_t>(page_rows) * element_width;
    void const* page_src         = values + static_cast<std::size_t>(row_start) * element_width;

    CompressedBlock const block = cascaded_compress_block(
      page_src, page_bytes, element_width, cascaded_compress_opts(plan), stream, mr);

    PageWriteResult const page =
      write_page(writer, first_page_offset, EncodedPageKind::data, page_rows, {&block});
    total_bytes += page.header_bytes + page.payload_bytes;
    stats.stored_bytes += static_cast<std::uint64_t>(page.payload_bytes);
    stats.pages += 1;
  }

  return make_column_chunk(
    plan.physical_type, name, num_rows, total_bytes, first_page_offset, std::nullopt);
}

// Encodes one BYTE_ARRAY (string) column chunk into one or more NVCOMP-encoded data pages. Each
// page stores Cascaded Int64 end offsets followed by Snappy-compressed character bytes. The
// offsets are absolute offsets to the column chunk, not relative to the page.
parquet_format::ColumnChunk write_string_column(FileWriter& writer,
                                                std::string const& name,
                                                cudf::column_view const& column,
                                                std::size_t data_page_size_bytes,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr,
                                                ColumnStats& stats)
{
  auto const num_rows                  = static_cast<std::int64_t>(column.size());
  std::int64_t const first_page_offset = writer.offset();
  std::int64_t total_bytes             = 0;  // on disk: page headers + page bodies

  cudf::strings_column_view const strings{column};
  cudf::column_view const offsets_view = strings.offsets();
  // cuDF stores strings with either int32 offsets or int64 offsets
  bool const is_large = offsets_view.type().id() == cudf::type_id::INT64;

  // Stage the row offsets to the host: page planning walks them row by row to determine how many
  // rows are packed into each page.
  std::vector<std::int64_t> offsets(static_cast<std::size_t>(num_rows) + 1);
  if (is_large) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(offsets.data(),
                                        offsets_view.head<std::int64_t>() + column.offset(),
                                        offsets.size() * sizeof(std::int64_t),
                                        cudaMemcpyDeviceToHost,
                                        stream.get()));
    stream.sync();
  } else {
    std::vector<std::int32_t> offsets32(offsets.size());
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(offsets32.data(),
                                        offsets_view.head<std::int32_t>() + column.offset(),
                                        offsets32.size() * sizeof(std::int32_t),
                                        cudaMemcpyDeviceToHost,
                                        stream.get()));
    stream.sync();
    std::copy(offsets32.begin(), offsets32.end(), offsets.begin());
  }
  char const* device_chars = strings.chars_begin(stream);

  // Offsets are written chunk-absolute, so the chunk's character stream must start at zero. The
  // staged first offset is nonzero when the column view is a slice.
  std::int64_t const chunk_base = offsets[0];

  auto const target_chars = static_cast<std::int64_t>(data_page_size_bytes);
  std::int64_t row_start  = 0;
  while (row_start < num_rows) {
    // Grow the page by whole rows until its character bytes reach the target.
    std::int64_t const start_char = offsets[static_cast<std::size_t>(row_start)];
    std::int64_t row_end          = row_start;
    do {
      ++row_end;
    } while (row_end < num_rows &&
             (offsets[static_cast<std::size_t>(row_end)] - start_char) < target_chars);

    std::int64_t const page_rows = row_end - row_start;
    std::int64_t const end_char  = offsets[static_cast<std::size_t>(row_end)];
    auto const page_chars        = static_cast<std::size_t>(end_char - start_char);

    // Chunk-absolute end offsets. There is no leading zero in the offset. int64 because a chunk's
    // character stream can exceed 2 GiB; cascaded's delta encoding makes the element width barely
    // affects the encoded size.
    std::vector<std::int64_t> absolute_offsets(static_cast<std::size_t>(page_rows));
    for (std::int64_t row_idx = 0; row_idx < page_rows; ++row_idx) {
      absolute_offsets[static_cast<std::size_t>(row_idx)] =
        offsets[static_cast<std::size_t>(row_start + row_idx + 1)] - chunk_base;
    }
    std::size_t const offsets_bytes = absolute_offsets.size() * sizeof(std::int64_t);

    auto device_offsets = copy_to_device(absolute_offsets, stream, mr);
    CompressedBlock const offsets_block =
      cascaded_compress_block(device_offsets->data(),
                              offsets_bytes,
                              sizeof(std::int64_t),
                              cascaded_compress_opts(NVCOMP_TYPE_LONGLONG),
                              stream,
                              mr);
    // Chars compress on the host: the page payload is assembled host-side anyway, and host
    // Snappy avoids a separate GPU compression launch for every string page.
    std::vector<std::uint8_t> host_chars(page_chars);
    if (page_chars > 0) {
      DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_chars.data(),
                                          device_chars + start_char,
                                          page_chars,
                                          cudaMemcpyDeviceToHost,
                                          stream.get()));
      stream.sync();
    }
    CompressedBlock const chars_block = snappy_compress_block(host_chars.data(), page_chars);

    // Page body = framed offsets block followed by framed chars block.
    PageWriteResult const page = write_page(
      writer, first_page_offset, EncodedPageKind::data, page_rows, {&offsets_block, &chars_block});
    total_bytes += page.header_bytes + page.payload_bytes;
    stats.stored_bytes += static_cast<std::uint64_t>(page.payload_bytes);
    stats.pages += 1;

    row_start = row_end;
  }

  return make_column_chunk(
    parquet_format::Type::BYTE_ARRAY, name, num_rows, total_bytes, first_page_offset, std::nullopt);
}

// Builds a dictionary candidate without consuming the dense source, applies the per-chunk 10%
// cardinality threshold, and dispatches to the selected writer.
parquet_format::ColumnChunk write_column(FileWriter& writer,
                                         ColumnPlan const& plan,
                                         std::string const& name,
                                         cudf::column_view const& column,
                                         std::size_t data_page_size_bytes,
                                         cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr,
                                         ColumnStats& stats)
{
  std::uint64_t const num_rows = static_cast<std::uint64_t>(column.size());
  if (plan.logical == LogicalKind::string) {
    cudf::strings_column_view const strings{column};
    stats.source_bytes +=
      num_rows * sizeof(std::int64_t) + static_cast<std::uint64_t>(strings.chars_size(stream));
  } else {
    stats.source_bytes += num_rows * plan.element_width;
  }

  std::unique_ptr<Column> dictionary_source = make_dictionary_source_column(column, stream, mr);
  DictionaryEncoding dictionary = dbcompiler::encode_dictionary(*dictionary_source, stream, mr);
  if (should_dictionary_encode(dictionary.cardinality, dictionary_source->num_rows())) {
    return write_dictionary_column(
      writer, plan, name, dictionary, data_page_size_bytes, stream, mr, stats);
  }

  if (plan.logical == LogicalKind::string) {
    return write_string_column(writer, name, column, data_page_size_bytes, stream, mr, stats);
  }
  return write_fixed_width_column(
    writer, plan, name, column, data_page_size_bytes, stream, mr, stats);
}

// The cuDF column type expected for a planned column, used to validate each row group read.
bool cudf_type_matches_plan(cudf::data_type type, ColumnPlan const& plan)
{
  switch (plan.logical) {
    case LogicalKind::decimal:
      return type.id() == cudf::type_id::DECIMAL64 && -type.scale() == plan.scale;
    case LogicalKind::date: return type.id() == cudf::type_id::TIMESTAMP_DAYS;
    case LogicalKind::string: return type.id() == cudf::type_id::STRING;
    case LogicalKind::none:
      switch (plan.physical_type) {
        case parquet_format::Type::INT32: return type.id() == cudf::type_id::INT32;
        case parquet_format::Type::INT64: return type.id() == cudf::type_id::INT64;
        case parquet_format::Type::FLOAT: return type.id() == cudf::type_id::FLOAT32;
        case parquet_format::Type::DOUBLE: return type.id() == cudf::type_id::FLOAT64;
        default: return false;
      }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::cerr
      << "Usage: " << argv[0] << " <input_path> <output_path> [data_page_size_bytes]\n"
      << "  Re-encodes the input Parquet file into a Parquet file using the non-standard NVCOMP\n"
      << "  encoding: nvCOMP Cascaded for fixed-width columns (raw bits for floats) and "
         "string\n"
      << "  offsets, with Snappy for string characters. A column chunk uses a dictionary page and\n"
      << "  Cascaded UInt32 codes when its cardinality is strictly below 10% of its row count.\n"
      << "  Pages have no page-level codec. Columns containing nulls are rejected.\n";
    return EXIT_FAILURE;
  }

  std::string const input_path  = argv[1];
  std::string const output_path = argv[2];

  std::size_t data_page_size_bytes = default_data_page_size_bytes;
  if (argc >= 4) {
    long long const requested = std::atoll(argv[3]);
    if (requested <= 0 || static_cast<std::size_t>(requested) > max_data_page_size_bytes) {
      std::cerr << "data_page_size_bytes must be in (0, " << max_data_page_size_bytes << "]\n";
      return EXIT_FAILURE;
    }
    data_page_size_bytes = static_cast<std::size_t>(requested);
  }

  // Device pool for the cuDF reads and the compression scratch.
  std::size_t const pool_bytes = dbcompiler::percent_of_total_device_memory(90);
  dbcompiler::CudaAsyncMemoryResource pool_mr{pool_bytes};
  rmm::mr::set_current_device_resource(pool_mr);
  rmm::device_async_resource_ref const mr{pool_mr};
  rmm::cuda_stream stream{};

  // Plan every column from the input footer. This rejects nested and unsupported columns before
  // any output is written, so the writer fails fast. `schema_elements` is the output schema
  // written to the footer of the transcoded file.
  // The vendored thrift definition is a superset of the standard one, so the standard input
  // footer deserializes with it.
  parquet_format::FileMetaData const input_footer = read_parquet_footer(input_path);
  DBCOMPILER_EXPECTS(
    !input_footer.schema.empty() && input_footer.schema.front().num_children ==
                                      static_cast<std::int32_t>(input_footer.schema.size()) - 1,
    "parquet_writer: nested schemas are not supported",
    NotImplementedError);
  auto const num_columns    = static_cast<int>(input_footer.schema.size()) - 1;
  auto const num_row_groups = static_cast<int>(input_footer.row_groups.size());

  std::vector<ColumnPlan> plans(num_columns);
  std::vector<std::string> column_names(num_columns);
  std::vector<parquet_format::SchemaElement> schema_elements;
  schema_elements.reserve(num_columns + 1);
  parquet_format::SchemaElement root;
  root.__set_name("schema");
  root.__set_num_children(num_columns);
  schema_elements.push_back(root);
  for (int col_idx = 0; col_idx < num_columns; ++col_idx) {
    parquet_format::SchemaElement const& element =
      input_footer.schema[static_cast<std::size_t>(col_idx) + 1];
    plans[col_idx]        = plan_column(element);
    column_names[col_idx] = element.name;
    schema_elements.push_back(make_schema_element(plans[col_idx], element.name));
  }

  std::cout << "input=" << input_path << "\n"
            << "output=" << output_path << " columns=" << num_columns
            << " row_groups=" << num_row_groups << " total_rows=" << input_footer.num_rows
            << " data_page_size_bytes=" << data_page_size_bytes << "\n";

  FileWriter writer(output_path);
  writer.write("PAR1", 4);

  std::vector<ColumnStats> column_stats(num_columns);
  std::vector<parquet_format::RowGroup> row_groups;
  row_groups.reserve(num_row_groups);
  std::int64_t total_rows = 0;

  for (int row_group_idx = 0; row_group_idx < num_row_groups; ++row_group_idx) {
    std::int64_t const row_group_rows = input_footer.row_groups[row_group_idx].num_rows;
    std::int64_t row_group_bytes      = 0;
    pad_to_column_chunk_alignment(writer);
    std::int64_t const row_group_first_page = writer.offset();

    // Read the whole row group onto the device in one pass; cuDF returns the columns in file
    // schema order when no projection is given.
    std::unique_ptr<cudf::table> table;
    if (row_group_rows > 0) {
      auto options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{input_path})
                       .row_groups({{row_group_idx}})
                       .build();
      table        = std::move(cudf::io::read_parquet(options, stream, mr).tbl);
      DBCOMPILER_EXPECTS(table->num_columns() == num_columns,
                         "parquet_writer: cuDF read returned an unexpected column count");
    }

    std::vector<parquet_format::ColumnChunk> column_chunks;
    column_chunks.reserve(num_columns);
    for (int col_idx = 0; col_idx < num_columns; ++col_idx) {
      ColumnPlan const& plan  = plans[col_idx];
      std::string const& name = column_names[col_idx];
      pad_to_column_chunk_alignment(writer);
      std::int64_t const col_start = writer.offset();

      if (row_group_rows == 0) {
        // Empty row group column: emit a column chunk with no pages.
        column_chunks.push_back(
          make_column_chunk(plan.physical_type, name, 0, 0, col_start, std::nullopt));
        continue;
      }

      cudf::column_view const column = table->view().column(col_idx);
      DBCOMPILER_EXPECTS(static_cast<std::int64_t>(column.size()) == row_group_rows,
                         "parquet_writer: cuDF read returned an unexpected row count");
      DBCOMPILER_EXPECTS(cudf_type_matches_plan(column.type(), plan),
                         "parquet_writer: cuDF column type does not match the planned type");
      DBCOMPILER_EXPECTS(column.null_count() == 0,
                         "parquet_writer: nullable columns are not supported",
                         NotImplementedError);

      parquet_format::ColumnChunk const column_chunk = write_column(writer,
                                                                    plan,
                                                                    name,
                                                                    column,
                                                                    data_page_size_bytes,
                                                                    cuda::stream_ref{stream},
                                                                    mr,
                                                                    column_stats[col_idx]);
      column_chunks.push_back(column_chunk);
      row_group_bytes += column_chunk.meta_data.total_compressed_size;
    }

    parquet_format::RowGroup row_group;
    row_group.__set_columns(column_chunks);
    row_group.__set_total_byte_size(row_group_bytes);
    row_group.__set_num_rows(row_group_rows);
    row_group.__set_file_offset(row_group_first_page);
    row_group.__set_ordinal(static_cast<std::int16_t>(row_group_idx));
    row_groups.push_back(row_group);
    total_rows += row_group_rows;

    std::cout << "row_group=" << row_group_idx << " rows=" << row_group_rows
              << " bytes=" << row_group_bytes << "\n";
  }

  // Pad the last column chunk's extent so every chunk's rounded-up direct-I/O read window stays
  // inside the file.
  pad_to_column_chunk_alignment(writer);
  // Assemble and append the FileMetaData footer, the footer length, and the trailing magic.
  parquet_format::FileMetaData footer;
  footer.__set_version(1);
  footer.__set_schema(schema_elements);
  footer.__set_num_rows(total_rows);
  footer.__set_row_groups(row_groups);
  footer.__set_created_by("dbcompiler nvcomp writer");
  parquet_format::KeyValue framing_version;
  framing_version.__set_key("nvcomp.framing.version");
  framing_version.__set_value(dbcompiler::io::nvcomp_framing_version);
  footer.__set_key_value_metadata({framing_version});

  std::string const footer_bytes = serialize_compact(footer);
  writer.write(footer_bytes);
  std::uint32_t const footer_len = static_cast<std::uint32_t>(footer_bytes.size());
  writer.write(&footer_len, sizeof(footer_len));
  writer.write("PAR1", 4);
  std::int64_t const total_file_bytes = writer.offset();
  writer.close();

  // Report per-column and overall results. "stored" is the encoded page bodies as written
  // (Cascaded values and offsets plus Snappy characters); ratio is source / stored.
  std::uint64_t total_source_bytes = 0;
  std::uint64_t total_stored_bytes = 0;
  std::uint64_t total_pages        = 0;
  std::cout << "\nper-column results (source -> stored):\n";
  for (int col_idx = 0; col_idx < num_columns; ++col_idx) {
    ColumnStats const& stats = column_stats[col_idx];
    total_source_bytes += stats.source_bytes;
    total_stored_bytes += stats.stored_bytes;
    total_pages += stats.pages;
    double const ratio =
      stats.stored_bytes > 0 ? static_cast<double>(stats.source_bytes) / stats.stored_bytes : 0.0;
    std::cout << "column=" << column_names[col_idx] << " type=" << plan_type_name(plans[col_idx])
              << " source=" << stats.source_bytes << " stored=" << stats.stored_bytes
              << " ratio=" << std::fixed << std::setprecision(3) << ratio
              << " pages=" << stats.pages << " dictionary_chunks=" << stats.dictionary_chunks
              << " dictionary_values=" << stats.dictionary_values << "\n";
  }

  double const total_ratio =
    total_stored_bytes > 0 ? static_cast<double>(total_source_bytes) / total_stored_bytes : 0.0;
  std::cout << "\ntotal_source_bytes=" << total_source_bytes
            << " total_stored_bytes=" << total_stored_bytes << "\n"
            << "ratio=" << std::fixed << std::setprecision(3) << total_ratio
            << " pages=" << total_pages << "\n"
            << "output_file_bytes=" << total_file_bytes << " (" << output_path << ")\n";

  return EXIT_SUCCESS;
}
