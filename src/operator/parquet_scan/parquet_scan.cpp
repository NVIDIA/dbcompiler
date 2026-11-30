/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/custom_parquet.hpp>
#include <dbcompiler/io/detail/nvcomp_options.hpp>
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/io/parquet_metadata.hpp>
#include <dbcompiler/io/parquet_page_decode.hpp>
#include <dbcompiler/io/read.hpp>
#include <dbcompiler/io/vanilla_parquet.hpp>
#include <dbcompiler/operator/parquet_scan.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <fcntl.h>
#include <nvcomp/cascaded.h>
#include <nvcomp/snappy.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

// Copies low-level nvCOMP results to the host, checks every status, and validates the decoded sizes
// against the page framing. This synchronizes `stream`.
void check_nvcomp_results(rmm::device_uvector<nvcompStatus_t> const& statuses,
                          rmm::device_uvector<std::size_t> const& actual_bytes,
                          std::vector<std::size_t> const& expected_bytes,
                          char const* what,
                          cuda::stream_ref stream)
{
  DBCOMPILER_EXPECTS(
    statuses.size() == expected_bytes.size() && actual_bytes.size() == expected_bytes.size(),
    "ParquetScanOperator: inconsistent nvCOMP result array sizes");

  std::vector<nvcompStatus_t> host_statuses(statuses.size());
  std::vector<std::size_t> host_actual_bytes(actual_bytes.size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_statuses.data(),
                                      statuses.data(),
                                      statuses.size() * sizeof(nvcompStatus_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_actual_bytes.data(),
                                      actual_bytes.data(),
                                      actual_bytes.size() * sizeof(std::size_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();

  for (std::size_t chunk_idx = 0; chunk_idx < host_statuses.size(); ++chunk_idx) {
    nvcompStatus_t const status = host_statuses[chunk_idx];
    if (status != nvcompSuccess) {
      throw NVCompError{std::string{"ParquetScanOperator: "} + what +
                        " decompression failed for chunk " + std::to_string(chunk_idx) +
                        " with status " + std::to_string(static_cast<int>(status))};
    }
    if (host_actual_bytes[chunk_idx] != expected_bytes[chunk_idx]) {
      throw LogicError{
        std::string{"ParquetScanOperator: "} + what + " chunk " + std::to_string(chunk_idx) +
        " contains " + std::to_string(host_actual_bytes[chunk_idx]) +
        " uncompressed bytes; expected " + std::to_string(expected_bytes[chunk_idx])};
    }
  }
}

// Narrows decompression of a fixed-width column's values to the Cascaded integer representation
// used by the writer.
nvcompBatchedCascadedDecompressOpts_t cascaded_decompress_opts(DataType type)
{
  switch (type.type_id()) {
    case DataType::INT32:
    case DataType::DATE: return io::detail::cascaded_decompress_opts(NVCOMP_TYPE_INT);
    case DataType::INT64:
    case DataType::DECIMAL64: return io::detail::cascaded_decompress_opts(NVCOMP_TYPE_LONGLONG);
    case DataType::FLOAT32: return io::detail::cascaded_decompress_opts(NVCOMP_TYPE_UINT);
    case DataType::FLOAT64: return io::detail::cascaded_decompress_opts(NVCOMP_TYPE_ULONGLONG);
    default:
      throw NotImplementedError{
        "ParquetScanOperator: no Cascaded representation for the column type"};
  }
}

// Accumulates one nvCOMP batched-decompression call.
struct DecodeBatch {
  std::vector<void const*> src_ptrs;
  std::vector<std::size_t> src_bytes;
  std::vector<void*> dst_ptrs;
  std::vector<std::size_t> dst_bytes;
  std::size_t max_uncompressed_chunk_bytes = 0;
  std::size_t total_uncompressed_bytes     = 0;

  void add_chunk(void const* src, std::size_t src_size, void* dst, std::size_t dst_size)
  {
    src_ptrs.push_back(src);
    src_bytes.push_back(src_size);
    dst_ptrs.push_back(dst);
    dst_bytes.push_back(dst_size);
    max_uncompressed_chunk_bytes = std::max(max_uncompressed_chunk_bytes, dst_size);
    total_uncompressed_bytes += dst_size;
  }

  [[nodiscard]] std::size_t num_chunks() const { return src_ptrs.size(); }
};

// Device-side copies of a DecodeBatch's chunk arrays, kept alive until the stream work finishes.
struct DeviceBatchArrays {
  std::unique_ptr<rmm::device_uvector<void const*>> src_ptrs;
  std::unique_ptr<rmm::device_uvector<std::size_t>> src_bytes;
  std::unique_ptr<rmm::device_uvector<void*>> dst_ptrs;
  std::unique_ptr<rmm::device_uvector<std::size_t>> dst_bytes;

  DeviceBatchArrays(DecodeBatch const& batch,
                    cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr)
    : src_ptrs(copy_to_device(batch.src_ptrs, stream, mr)),
      src_bytes(copy_to_device(batch.src_bytes, stream, mr)),
      dst_ptrs(copy_to_device(batch.dst_ptrs, stream, mr)),
      dst_bytes(copy_to_device(batch.dst_bytes, stream, mr))
  {
  }
};

// Synchronize a stream when it goes out of scope.
struct StagingReleaseBarrier {
  cuda::stream_ref stream;

  ~StagingReleaseBarrier() { static_cast<void>(cudaStreamSynchronize(stream.get())); }
};

// Decompresses the Snappy pages of `batch` and checks every result. This synchronizes `stream`.
void decompress_snappy_pages(DecodeBatch const& batch,
                             cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr)
{
  if (batch.num_chunks() == 0) { return; }
  // Raw page bodies start at any byte of the chunk, and their decompressed copies land in 8-byte
  // aligned slots.
  nvcompAlignmentRequirements_t requirements{};
  DBCOMPILER_NVCOMP_TRY(nvcompBatchedSnappyDecompressGetRequiredAlignments(
    nvcompBatchedSnappyDecompressDefaultOpts, &requirements));
  DBCOMPILER_EXPECTS(requirements.input <= 1 && requirements.output <= 8,
                     "ParquetScanOperator: this nvcomp build requires Snappy alignments the "
                     "vanilla Parquet pages do not meet",
                     NotImplementedError);

  std::size_t temp_bytes = 0;
  DBCOMPILER_NVCOMP_TRY(
    nvcompBatchedSnappyDecompressGetTempSize(batch.num_chunks(),
                                             batch.max_uncompressed_chunk_bytes,
                                             nvcompBatchedSnappyDecompressDefaultOpts,
                                             &temp_bytes,
                                             batch.total_uncompressed_bytes,
                                             stream.get()));
  rmm::device_buffer temp(temp_bytes, stream, mr);
  DeviceBatchArrays const arrays{batch, stream, mr};
  rmm::device_uvector<nvcompStatus_t> statuses(batch.num_chunks(), stream, mr);
  rmm::device_uvector<std::size_t> actual_bytes(batch.num_chunks(), stream, mr);
  DBCOMPILER_NVCOMP_TRY(nvcompBatchedSnappyDecompressAsync(arrays.src_ptrs->data(),
                                                           arrays.src_bytes->data(),
                                                           arrays.dst_bytes->data(),
                                                           actual_bytes.data(),
                                                           batch.num_chunks(),
                                                           temp.data(),
                                                           temp_bytes,
                                                           arrays.dst_ptrs->data(),
                                                           nvcompBatchedSnappyDecompressDefaultOpts,
                                                           statuses.data(),
                                                           stream.get()));
  check_nvcomp_results(statuses, actual_bytes, batch.dst_bytes, "Snappy page", stream);
}

// Decodes one column chunk of a vanilla Parquet file into an owning dense column. `chunk_dev` holds
// the chunk's bytes on the device, from its first page header on, and `layout` describes its pages.
std::unique_ptr<Column> decode_vanilla_column(std::uint8_t const* chunk_dev,
                                              io::VanillaParquetChunkLayout const& layout,
                                              io::FileColumnChunkMetadata const& col_chunk,
                                              DataType type,
                                              SizeType num_rows,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  bool const is_string      = type.type_id() == DataType::STRING;
  bool const has_dictionary = layout.dictionary_page.has_value();
  io::VanillaChunkEncoding const expected_encoding =
    has_dictionary ? io::VanillaChunkEncoding::dictionary
    : is_string    ? io::VanillaChunkEncoding::delta_length_byte_array
                   : io::VanillaChunkEncoding::delta_binary_packed;
  DBCOMPILER_EXPECTS(
    layout.encoding == expected_encoding && has_dictionary == col_chunk.has_dictionary,
    "ParquetScanOperator: the page encodings do not match the column type and the footer");
  DBCOMPILER_EXPECTS(layout.num_rows == num_rows,
                     "ParquetScanOperator: column chunk row count does not match its row group");
  DBCOMPILER_EXPECTS(layout.data_pages.size() <= std::numeric_limits<std::int32_t>::max(),
                     "ParquetScanOperator: column chunk has too many pages");
  auto const num_pages = static_cast<std::int32_t>(layout.data_pages.size());
  bool const has_chars = expected_encoding == io::VanillaChunkEncoding::delta_length_byte_array;
  DBCOMPILER_EXPECTS(
    !has_chars || col_chunk.page_num_chars.size() == layout.data_pages.size(),
    "ParquetScanOperator: the offset index and the page headers disagree on the page count");
  std::size_t const element_width = is_string ? 0 : fixed_element_size(type.type_id());

  // A page goes through Snappy when its chunk declares the codec and the page does not opt out.
  // Compressed pages decompress into 8-byte aligned slots of one scratch buffer, except the
  // dictionary page of a numeric column, which decompresses straight into the dictionary values.
  // Every other page is decoded where it lies in the chunk.
  std::size_t scratch_bytes = 0;
  auto const reserve_slot =
    [&](io::VanillaParquetPageLayout const& page) -> std::optional<std::size_t> {
    if (!col_chunk.is_snappy || !page.uses_chunk_codec) {
      DBCOMPILER_EXPECTS(page.stored_bytes == page.encoded_bytes,
                         "ParquetScanOperator: a page stored raw has different stored and encoded "
                         "sizes");
      return std::nullopt;
    }
    std::size_t const slot_offset = scratch_bytes;
    scratch_bytes += align_up(static_cast<std::size_t>(page.encoded_bytes), std::size_t{8});
    return slot_offset;
  };
  std::optional<std::size_t> dictionary_slot;
  if (has_dictionary && is_string) { dictionary_slot = reserve_slot(*layout.dictionary_page); }
  std::vector<std::optional<std::size_t>> data_slots;
  data_slots.reserve(layout.data_pages.size());
  for (io::VanillaParquetPageLayout const& page : layout.data_pages) {
    data_slots.push_back(reserve_slot(page));
  }
  rmm::device_buffer scratch(scratch_bytes, stream, mr);
  auto* const scratch_base = static_cast<std::uint8_t*>(scratch.data());

  DecodeBatch snappy_batch;
  // Returns the device address the decoder should read `page`'s encoded body from, queuing a
  // decompression first if needed. `slot` is the page's result from `reserve_slot`. A page with no
  // slot is stored raw, so its body is read in place in the chunk. For a page with a slot, this
  // adds a Snappy decompression of the stored body into that slot of `scratch` to `snappy_batch`
  // and returns the slot's address. Nothing runs on the device here, so that address holds the
  // encoded body only after `decompress_snappy_pages` runs the batch.
  auto const locate_encoded_page_body =
    [&](io::VanillaParquetPageLayout const& page,
        std::optional<std::size_t> const& slot) -> std::uint8_t const* {
    std::uint8_t const* const stored = chunk_dev + page.body_offset;
    if (!slot.has_value()) { return stored; }
    std::uint8_t* const decompressed = scratch_base + *slot;
    snappy_batch.add_chunk(stored,
                           static_cast<std::size_t>(page.stored_bytes),
                           decompressed,
                           static_cast<std::size_t>(page.encoded_bytes));
    return decompressed;
  };

  // The following loop builds one ParquetPageDescriptor per data page on the host. A descriptor is
  // the GPU decoder's work order for one page: where to read the page's encoded bytes and where in
  // the output column its values go. The main job is computing each page's output position in
  // advance. Each page's starting row and starting character is the running total of all earlier
  // pages. Once every page knows where its output starts, all pages can decode in parallel without
  // waiting on each other.
  std::vector<io::ParquetPageDescriptor> descriptors(layout.data_pages.size());
  std::int64_t first_row     = 0;
  std::int64_t num_chars     = 0;
  std::int32_t rows_per_page = 0;
  for (std::size_t page_idx = 0; page_idx < layout.data_pages.size(); ++page_idx) {
    io::VanillaParquetPageLayout const& page = layout.data_pages[page_idx];
    io::ParquetPageDescriptor& descriptor    = descriptors[page_idx];
    descriptor.body                          = locate_encoded_page_body(page, data_slots[page_idx]);
    descriptor.body_bytes                    = page.encoded_bytes;
    descriptor.first_row                     = first_row;
    descriptor.first_char                    = num_chars;
    descriptor.num_chars                     = has_chars ? col_chunk.page_num_chars[page_idx] : 0;
    descriptor.num_values                    = page.num_values;
    first_row += page.num_values;
    num_chars += descriptor.num_chars;
    rows_per_page = std::max(rows_per_page, page.num_values);
  }

  // The dictionary page is prepared in one of two ways, depending on the column type. A string
  // dictionary needs a GPU decode step, so it gets a descriptor just like a data page does. A
  // numeric dictionary's bytes are already the final dictionary values, so the code only moves them
  // into a buffer that becomes the column's data. No decode step runs on them.
  // None of this executes on the GPU right away. The Snappy jobs join the same snappy_batch as the
  // data pages, so a single nvcomp launch decompresses everything
  std::unique_ptr<rmm::device_buffer> dictionary_values;
  io::ParquetPageDescriptor dictionary_descriptor{};
  std::int32_t dictionary_size = 0;
  if (has_dictionary) {
    io::VanillaParquetPageLayout const& page = *layout.dictionary_page;
    dictionary_size                          = page.num_values;
    if (is_string) {
      DBCOMPILER_EXPECTS(page.encoded_bytes >= std::int64_t{4} * dictionary_size,
                         "ParquetScanOperator: string dictionary page is shorter than its length "
                         "prefixes");
      dictionary_descriptor.body       = locate_encoded_page_body(page, dictionary_slot);
      dictionary_descriptor.body_bytes = page.encoded_bytes;
      dictionary_descriptor.num_chars  = page.encoded_bytes - std::int64_t{4} * dictionary_size;
      dictionary_descriptor.num_values = dictionary_size;
    } else {
      std::size_t const values_bytes = static_cast<std::size_t>(dictionary_size) * element_width;
      DBCOMPILER_EXPECTS(static_cast<std::size_t>(page.encoded_bytes) == values_bytes,
                         "ParquetScanOperator: numeric dictionary page size does not match its "
                         "entries");
      dictionary_values = std::make_unique<rmm::device_buffer>(values_bytes, stream, mr);
      std::uint8_t const* const stored = chunk_dev + page.body_offset;
      if (col_chunk.is_snappy) {
        snappy_batch.add_chunk(stored,
                               static_cast<std::size_t>(page.stored_bytes),
                               dictionary_values->data(),
                               values_bytes);
      } else {
        DBCOMPILER_EXPECTS(page.stored_bytes == page.encoded_bytes,
                           "ParquetScanOperator: a page stored raw has different stored and "
                           "encoded sizes");
        DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
          dictionary_values->data(), stored, values_bytes, cudaMemcpyDeviceToDevice, stream.get()));
      }
    }
  }

  decompress_snappy_pages(snappy_batch, stream, mr);
  auto const device_descriptors = copy_to_device(descriptors, stream, mr);
  io::ParquetDecodeStatus status{stream, mr};

  if (layout.encoding == io::VanillaChunkEncoding::delta_binary_packed) {
    auto values = std::make_unique<rmm::device_buffer>(
      static_cast<std::size_t>(num_rows) * element_width, stream, mr);
    if (element_width == sizeof(std::int32_t)) {
      io::decode_delta_binary_packed_pages(device_descriptors->data(),
                                           num_pages,
                                           static_cast<std::int32_t*>(values->data()),
                                           status,
                                           stream);
    } else {
      io::decode_delta_binary_packed_pages(device_descriptors->data(),
                                           num_pages,
                                           static_cast<std::int64_t*>(values->data()),
                                           status,
                                           stream);
    }
    status.throw_if_failed(stream);
    return std::make_unique<Column>(
      type, num_rows, Buffer{std::move(values)}, Buffer{}, Buffer{}, nullptr);
  }

  if (layout.encoding == io::VanillaChunkEncoding::delta_length_byte_array) {
    ColumnContents contents = io::decode_delta_length_byte_array_column(
      device_descriptors->data(), num_pages, num_rows, num_chars, status, stream, mr);
    contents.type     = type;
    contents.num_rows = num_rows;
    return std::make_unique<Column>(std::move(contents));
  }

  rmm::device_uvector<SizeType> codes(num_rows, stream, mr);
  io::decode_dictionary_code_pages(device_descriptors->data(),
                                   num_pages,
                                   rows_per_page,
                                   dictionary_size,
                                   codes.data(),
                                   status,
                                   stream);
  std::shared_ptr<PositionList> pos_list = PositionList::from_device_uvector(std::move(codes));
  std::unique_ptr<Column> column;
  if (is_string) {
    // The string decode checks `status` before it returns, which covers the codes as well.
    std::vector<io::ParquetPageDescriptor> const dictionary_descriptors{dictionary_descriptor};
    auto const device_dictionary_descriptors = copy_to_device(dictionary_descriptors, stream, mr);
    ColumnContents contents =
      io::decode_plain_byte_array_column(device_dictionary_descriptors->data(),
                                         1,
                                         dictionary_size,
                                         dictionary_descriptor.num_chars,
                                         status,
                                         stream,
                                         mr);
    contents.type     = type;
    contents.num_rows = num_rows;
    contents.pos_list = std::move(pos_list);
    column            = std::make_unique<Column>(std::move(contents));
  } else {
    status.throw_if_failed(stream);
    column = std::make_unique<Column>(type,
                                      num_rows,
                                      Buffer{std::move(dictionary_values)},
                                      Buffer{},
                                      Buffer{},
                                      std::move(pos_list));
  }
  // The scan emits dense columns.
  column->materialize(stream, mr, MaterializationTarget{AccessClass::plain, RowLayout::dense});
  return column;
}

// Decodes one column chunk of a custom Parquet file into an owning dense column. `chunk_dev` holds
// the chunk's bytes on the device, from its first page header on, and `layout` describes its pages
// and their compressed blocks.
std::unique_ptr<Column> decode_custom_column(std::uint8_t const* chunk_dev,
                                             io::CustomParquetChunkLayout const& layout,
                                             io::FileColumnChunkMetadata const& col_chunk,
                                             DataType type,
                                             SizeType num_rows,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  bool const is_string = type.type_id() == DataType::STRING;
  // Element width of a values block: the fixed value width, or int64 offsets for strings.
  std::size_t const element_width =
    is_string ? sizeof(std::int64_t) : fixed_element_size(type.type_id());
  // The framing aligns compressed chunks relative to the column chunk start, so the staged base
  // must be at least as aligned for the guarantee to carry to the chunk device pointers.
  DBCOMPILER_EXPECTS(
    reinterpret_cast<std::uintptr_t>(chunk_dev) % io::compressed_block_payload_alignment == 0,
    "ParquetScanOperator: staged column chunk base is misaligned");
  DBCOMPILER_EXPECTS(layout.num_rows == num_rows,
                     "ParquetScanOperator: column chunk row count does not match its row group");
  bool const has_dictionary = layout.dictionary_page.has_value();
  DBCOMPILER_EXPECTS(
    has_dictionary == col_chunk.has_dictionary,
    "ParquetScanOperator: dictionary page presence does not match the footer metadata");
  SizeType const physical_num_values =
    has_dictionary ? static_cast<SizeType>(layout.dictionary_page->info.num_values) : num_rows;

  // --- Phase 1: validate the blocks and assemble the batched decode work.
  // Dense chunks take their values from the data pages. Dictionary chunks take distinct values
  // from the dictionary page and UInt32 codes from the data pages. Fixed-width values and string
  // offsets decode directly into their physical buffers. String offsets are chunk-absolute int64
  // end offsets, so page `p` lands at entries `[row_start + 1, row_start + num_values]`.
  // The schema determines the Cascaded integer representation, which narrows decompression to
  // the writer's options. Snappy characters decode directly into the packed variable-length buffer.
  nvcompAlignmentRequirements_t cascaded_requirements{};
  DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedDecompressGetRequiredAlignments(
    nvcompBatchedCascadedDecompressDefaultOpts, &cascaded_requirements));
  std::size_t const in_align = std::max<std::size_t>(cascaded_requirements.input,
                                                     nvcompCascadedRequiredDecompressionAlignment);
  DBCOMPILER_EXPECTS(io::compressed_block_payload_alignment % in_align == 0,
                     "ParquetScanOperator: this nvcomp build requires input alignment "
                     "incompatible with the custom Parquet framing",
                     NotImplementedError);
  if (is_string) {
    static_assert(nvcompSnappyRequiredDecompressionAlignment == 1);
    nvcompAlignmentRequirements_t snappy_requirements{};
    DBCOMPILER_NVCOMP_TRY(nvcompBatchedSnappyDecompressGetRequiredAlignments(
      nvcompBatchedSnappyDecompressDefaultOpts, &snappy_requirements));
    DBCOMPILER_EXPECTS(snappy_requirements.input <= 1 && snappy_requirements.output <= 1,
                       "ParquetScanOperator: this nvcomp build requires aligned Snappy chunks; "
                       "the chars decode relies on byte-aligned Snappy inputs and outputs",
                       NotImplementedError);
  }

  // Alignment the cascaded decompressor requires of its output pointers. Every cascaded page
  // destination must meet it (checked per page below).
  std::size_t const out_align = std::max<std::size_t>(cascaded_requirements.output,
                                                      nvcompCascadedRequiredDecompressionAlignment);

  DecodeBatch values_batch;  // cascaded: fixed-width values, or string offsets
  DecodeBatch chars_batch;   // Snappy: string characters
  DecodeBatch codes_batch;   // cascaded UInt32 dictionary codes
  std::size_t total_chars = 0;

  std::vector<io::CustomParquetPageLayout const*> value_pages;
  if (has_dictionary) {
    value_pages.push_back(&*layout.dictionary_page);
  } else {
    value_pages.reserve(layout.data_pages.size());
    for (io::CustomParquetPageLayout const& page : layout.data_pages) {
      value_pages.push_back(&page);
    }
  }

  std::size_t const expected_blocks_per_page = is_string ? 2 : 1;
  for (io::CustomParquetPageLayout const* page_ptr : value_pages) {
    io::CustomParquetPageLayout const& page = *page_ptr;
    DBCOMPILER_EXPECTS(
      page.blocks.size() == expected_blocks_per_page,
      "ParquetScanOperator: page compressed-block count does not match the column type");
    io::CompressedBlockHeader const& values_header = page.blocks[0].header;
    // Strings store one chunk-absolute int64 end offset per row (the leading zero is implicit).
    std::size_t const expected_values_bytes =
      static_cast<std::size_t>(page.info.num_values) * element_width;
    DBCOMPILER_EXPECTS(values_header.algorithm == io::BlockAlgorithm::cascaded &&
                         values_header.element_width == element_width &&
                         values_header.uncompressed_bytes == expected_values_bytes,
                       "ParquetScanOperator: page values block does not match the column type");
    // Direct decode requires every page destination to meet the decompressor's output alignment
    // (probing confirmed 8 bytes suffice and that chunks write exactly their uncompressed size).
    // Fixed-width pages land at element `row_start`; string offset pages land at element
    // `row_start + 1` because entry zero is implicit. The writer cuts fixed-width pages at aligned
    // value counts, so this only fires on files written with a pathological page size.
    std::size_t const dst_element_idx =
      static_cast<std::size_t>(page.row_start) + (is_string ? 1 : 0);
    DBCOMPILER_EXPECTS(
      dst_element_idx * element_width % out_align == 0,
      "ParquetScanOperator: page start row is misaligned for direct decode into the dense "
      "output; re-encode the file with page value counts that keep every page destination "
      "aligned",
      NotImplementedError);

    if (is_string) {
      io::CompressedBlockHeader const& chars_header = page.blocks[1].header;
      DBCOMPILER_EXPECTS(
        chars_header.algorithm == io::BlockAlgorithm::snappy && chars_header.element_width == 1,
        "ParquetScanOperator: page chars block is not Snappy");
      DBCOMPILER_EXPECTS(
        chars_header.uncompressed_bytes <= std::numeric_limits<std::size_t>::max() - total_chars,
        "ParquetScanOperator: string character data exceeds the host size range");
      total_chars += static_cast<std::size_t>(chars_header.uncompressed_bytes);
    }
  }

  if (has_dictionary) {
    for (io::CustomParquetPageLayout const& page : layout.data_pages) {
      DBCOMPILER_EXPECTS(page.blocks.size() == 1,
                         "ParquetScanOperator: dictionary code page must contain one block");
      io::CompressedBlockHeader const& codes_header = page.blocks[0].header;
      std::size_t const expected_code_bytes =
        static_cast<std::size_t>(page.info.num_values) * sizeof(SizeType);
      DBCOMPILER_EXPECTS(codes_header.algorithm == io::BlockAlgorithm::cascaded &&
                           codes_header.element_width == sizeof(SizeType) &&
                           codes_header.uncompressed_bytes == expected_code_bytes,
                         "ParquetScanOperator: dictionary code block is not UInt32");
      DBCOMPILER_EXPECTS(
        static_cast<std::size_t>(page.row_start) * sizeof(SizeType) % out_align == 0,
        "ParquetScanOperator: dictionary code page start is misaligned for direct decode",
        NotImplementedError);
    }
  }

  // Physical output buffers hold either all dense rows or the dictionary values. String offset
  // pages decode into `global_offsets` entries `[1, physical_num_values]`; entry zero is implicit.
  std::size_t const out_data_bytes =
    is_string ? 0 : static_cast<std::size_t>(physical_num_values) * element_width;
  std::unique_ptr<rmm::device_buffer> out_data =
    std::make_unique<rmm::device_buffer>(out_data_bytes, stream, mr);
  rmm::device_buffer chars_buf(is_string ? total_chars : 0, stream, mr);
  std::uint8_t* chars_base_ptr = static_cast<std::uint8_t*>(chars_buf.data());
  rmm::device_buffer global_offsets(
    is_string ? (static_cast<std::size_t>(physical_num_values) + 1) * sizeof(std::int64_t) : 0,
    stream,
    mr);
  std::uint8_t* global_offsets_base = static_cast<std::uint8_t*>(global_offsets.data());
  rmm::device_uvector<SizeType> codes(has_dictionary ? num_rows : 0, stream, mr);

  // Appends one block's chunks to `batch`; decoded chunks land contiguously at `dst_base`.
  auto const add_block_chunks = [&](DecodeBatch& batch,
                                    io::CustomParquetCompressedBlock const& block,
                                    std::uint8_t const* dev_body,
                                    std::uint8_t* dst_base) {
    for (std::uint32_t chunk_idx = 0; chunk_idx < block.header.num_chunks; ++chunk_idx) {
      batch.add_chunk(dev_body + block.block_offset + block.header.chunk_offsets[chunk_idx],
                      block.header.compressed_sizes[chunk_idx],
                      dst_base + static_cast<std::size_t>(chunk_idx) * block.header.chunk_bytes,
                      block.header.uncompressed_chunk_bytes(chunk_idx));
    }
  };

  std::uint8_t* out_base = static_cast<std::uint8_t*>(out_data->data());
  std::size_t char_base  = 0;  // offset of the current page's chars in the packed chars buffer
  for (io::CustomParquetPageLayout const* page_ptr : value_pages) {
    io::CustomParquetPageLayout const& page = *page_ptr;
    std::uint8_t const* dev_body            = chunk_dev + page.info.body_offset;
    if (is_string) {
      add_block_chunks(
        values_batch,
        page.blocks[0],
        dev_body,
        global_offsets_base + (static_cast<std::size_t>(page.row_start) + 1) * element_width);

      io::CustomParquetCompressedBlock const& chars_block = page.blocks[1];
      std::uint8_t* chars_page_dst =
        chars_base_ptr == nullptr ? nullptr : chars_base_ptr + char_base;
      add_block_chunks(chars_batch, chars_block, dev_body, chars_page_dst);
      char_base += static_cast<std::size_t>(chars_block.header.uncompressed_bytes);
    } else {
      add_block_chunks(values_batch,
                       page.blocks[0],
                       dev_body,
                       out_base + static_cast<std::size_t>(page.row_start) * element_width);
    }
  }
  if (has_dictionary) {
    std::uint8_t* codes_base = reinterpret_cast<std::uint8_t*>(codes.data());
    for (io::CustomParquetPageLayout const& page : layout.data_pages) {
      std::uint8_t const* dev_body = chunk_dev + page.info.body_offset;
      add_block_chunks(codes_batch,
                       page.blocks[0],
                       dev_body,
                       codes_base + static_cast<std::size_t>(page.row_start) * sizeof(SizeType));
    }
  }

  // --- Phase 2: run the device work: batched decompression, then optional dictionary gather.
  rmm::device_uvector<nvcompStatus_t> values_statuses(values_batch.num_chunks(), stream, mr);
  rmm::device_uvector<std::size_t> values_actual_bytes(values_batch.num_chunks(), stream, mr);
  std::unique_ptr<DeviceBatchArrays> values_arrays;
  rmm::device_buffer values_temp(0, stream, mr);
  if (values_batch.num_chunks() > 0) {
    nvcompBatchedCascadedDecompressOpts_t const values_decompress_opts =
      is_string ? io::detail::cascaded_decompress_opts(NVCOMP_TYPE_LONGLONG)
                : cascaded_decompress_opts(type);
    std::size_t temp_bytes = 0;
    DBCOMPILER_NVCOMP_TRY(
      nvcompBatchedCascadedDecompressGetTempSize(values_batch.num_chunks(),
                                                 values_batch.max_uncompressed_chunk_bytes,
                                                 values_decompress_opts,
                                                 &temp_bytes,
                                                 values_batch.total_uncompressed_bytes,
                                                 stream.get()));
    values_temp   = rmm::device_buffer(temp_bytes, stream, mr);
    values_arrays = std::make_unique<DeviceBatchArrays>(values_batch, stream, mr);
    DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedDecompressAsync(values_arrays->src_ptrs->data(),
                                                               values_arrays->src_bytes->data(),
                                                               values_arrays->dst_bytes->data(),
                                                               values_actual_bytes.data(),
                                                               values_batch.num_chunks(),
                                                               values_temp.data(),
                                                               temp_bytes,
                                                               values_arrays->dst_ptrs->data(),
                                                               values_decompress_opts,
                                                               values_statuses.data(),
                                                               stream.get()));
  }

  rmm::device_uvector<nvcompStatus_t> chars_statuses(chars_batch.num_chunks(), stream, mr);
  rmm::device_uvector<std::size_t> chars_actual_bytes(chars_batch.num_chunks(), stream, mr);
  std::unique_ptr<DeviceBatchArrays> chars_arrays;
  rmm::device_buffer chars_temp(0, stream, mr);
  if (chars_batch.num_chunks() > 0) {
    std::size_t temp_bytes = 0;
    DBCOMPILER_NVCOMP_TRY(
      nvcompBatchedSnappyDecompressGetTempSize(chars_batch.num_chunks(),
                                               chars_batch.max_uncompressed_chunk_bytes,
                                               nvcompBatchedSnappyDecompressDefaultOpts,
                                               &temp_bytes,
                                               chars_batch.total_uncompressed_bytes,
                                               stream.get()));
    chars_temp   = rmm::device_buffer(temp_bytes, stream, mr);
    chars_arrays = std::make_unique<DeviceBatchArrays>(chars_batch, stream, mr);
    DBCOMPILER_NVCOMP_TRY(
      nvcompBatchedSnappyDecompressAsync(chars_arrays->src_ptrs->data(),
                                         chars_arrays->src_bytes->data(),
                                         chars_arrays->dst_bytes->data(),
                                         chars_actual_bytes.data(),
                                         chars_batch.num_chunks(),
                                         chars_temp.data(),
                                         temp_bytes,
                                         chars_arrays->dst_ptrs->data(),
                                         nvcompBatchedSnappyDecompressDefaultOpts,
                                         chars_statuses.data(),
                                         stream.get()));
  }

  rmm::device_uvector<nvcompStatus_t> codes_statuses(codes_batch.num_chunks(), stream, mr);
  rmm::device_uvector<std::size_t> codes_actual_bytes(codes_batch.num_chunks(), stream, mr);
  std::unique_ptr<DeviceBatchArrays> codes_arrays;
  rmm::device_buffer codes_temp(0, stream, mr);
  if (codes_batch.num_chunks() > 0) {
    nvcompBatchedCascadedDecompressOpts_t const codes_decompress_opts =
      io::detail::cascaded_decompress_opts(NVCOMP_TYPE_UINT);
    std::size_t temp_bytes = 0;
    DBCOMPILER_NVCOMP_TRY(
      nvcompBatchedCascadedDecompressGetTempSize(codes_batch.num_chunks(),
                                                 codes_batch.max_uncompressed_chunk_bytes,
                                                 codes_decompress_opts,
                                                 &temp_bytes,
                                                 codes_batch.total_uncompressed_bytes,
                                                 stream.get()));
    codes_temp   = rmm::device_buffer(temp_bytes, stream, mr);
    codes_arrays = std::make_unique<DeviceBatchArrays>(codes_batch, stream, mr);
    DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedDecompressAsync(codes_arrays->src_ptrs->data(),
                                                               codes_arrays->src_bytes->data(),
                                                               codes_arrays->dst_bytes->data(),
                                                               codes_actual_bytes.data(),
                                                               codes_batch.num_chunks(),
                                                               codes_temp.data(),
                                                               temp_bytes,
                                                               codes_arrays->dst_ptrs->data(),
                                                               codes_decompress_opts,
                                                               codes_statuses.data(),
                                                               stream.get()));
  }

  if (is_string) {
    // The offset pages decoded end offsets into entries `[1, physical_num_values]`.
    DBCOMPILER_CUDA_TRY(
      cudaMemsetAsync(global_offsets.data(), 0, sizeof(std::int64_t), stream.get()));
  }

  // Fail loudly if any nvCOMP chunk reported a decode error.
  if (values_batch.num_chunks() > 0) {
    check_nvcomp_results(values_statuses,
                         values_actual_bytes,
                         values_batch.dst_bytes,
                         "cascaded values block",
                         stream);
  }
  if (chars_batch.num_chunks() > 0) {
    check_nvcomp_results(
      chars_statuses, chars_actual_bytes, chars_batch.dst_bytes, "Snappy chars block", stream);
  }
  if (codes_batch.num_chunks() > 0) {
    check_nvcomp_results(codes_statuses,
                         codes_actual_bytes,
                         codes_batch.dst_bytes,
                         "cascaded dictionary codes block",
                         stream);
  }

  std::shared_ptr<PositionList> pos_list =
    has_dictionary ? PositionList::from_device_uvector(std::move(codes)) : nullptr;
  std::unique_ptr<Column> column;
  if (is_string) {
    ColumnContents contents = convert_offsets_to_string_column<std::int64_t>(
      static_cast<std::int64_t const*>(global_offsets.data()),
      static_cast<char const*>(chars_buf.data()),
      physical_num_values,
      stream,
      mr);
    contents.type     = type;
    contents.num_rows = num_rows;
    contents.pos_list = std::move(pos_list);
    column            = std::make_unique<Column>(std::move(contents));
  } else {
    column = std::make_unique<Column>(
      type, num_rows, Buffer{std::move(out_data)}, Buffer{}, Buffer{}, std::move(pos_list));
  }

  // This first version exposes the same dense scan contract for both layouts. Future execution
  // paths can omit this gather and consume the dictionary values and codes directly.
  if (has_dictionary) {
    column->materialize(stream, mr, MaterializationTarget{AccessClass::plain, RowLayout::dense});
  }

  return column;
}

}  // namespace

ParquetScanOperator::ParquetScanOperator(Catalog const* catalog,
                                         std::string table_name,
                                         std::vector<SizeType> projection,
                                         rmm::host_device_async_resource_ref staging_mr,
                                         std::shared_ptr<ScanWorkQueue> work_queue,
                                         io::IOCache* cache)
  : cache_(cache), projection_(std::move(projection)), staging_mr_(staging_mr)
{
  DBCOMPILER_EXPECTS(catalog != nullptr, "ParquetScanOperator: catalog must not be null");
  DBCOMPILER_EXPECTS(!projection_.empty(), "ParquetScanOperator: projection must be non-empty");

  auto const& schema     = catalog->get_schema(table_name);
  auto const num_columns = static_cast<SizeType>(schema.size());
  column_types_.reserve(projection_.size());
  for (auto const col_idx : projection_) {
    DBCOMPILER_EXPECTS(col_idx < num_columns, "ParquetScanOperator: projection index out of range");
    column_types_.push_back(schema[col_idx].type);
  }

  work_queue_ =
    work_queue != nullptr ? std::move(work_queue) : local_scan_work_queue(*catalog, table_name);
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  host_node_ = MachineTopology::discover().host_node(GPUDeviceId{device});
  DBCOMPILER_EXPECTS(
    host_node_.has_value(), "File scan requires a known CPU NUMA home", NotImplementedError);
  if (cache_ == nullptr) {
    if (auto const config = io::io_cache_config_from_environment()) {
      private_cache_ = std::make_unique<io::IOCache>(*config, staging_mr_);
      cache_         = private_cache_.get();
    }
  }
  metadata_ = &catalog->get_file_metadata(table_name);
  for (auto const& row_group : metadata_->row_groups) {
    DBCOMPILER_EXPECTS(row_group.num_rows <= std::numeric_limits<SizeType>::max(),
                       "ParquetScanOperator: row group row count exceeds the SizeType range");
  }

  // Open every backing file once. Cache loads open their own descriptor.
  if (cache_ == nullptr) {
    file_descriptors_.reserve(metadata_->paths.size());
    for (auto const& path : metadata_->paths) {
      int const fd = ::open(path.c_str(), O_RDONLY);
      DBCOMPILER_EXPECTS(
        fd >= 0, "ParquetScanOperator: could not open a parquet file", SystemError);
      file_descriptors_.push_back(fd);
    }
  }
}

ParquetScanOperator::~ParquetScanOperator()
{
  for (int const fd : file_descriptors_) {
    ::close(fd);
  }
}

OperatorState ParquetScanOperator::execute(std::unique_ptr<Table> input,
                                           std::unique_ptr<Table>& output,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input == nullptr,
                     "ParquetScanOperator::execute: input must be null (source operator)");

  auto const claimed = work_queue_->claim();
  if (!claimed.has_value()) {
    output = nullptr;
    return OperatorState::finished;
  }
  SizeType const row_group_idx = *claimed;
  DBCOMPILER_EXPECTS(row_group_idx < metadata_->row_groups.size(),
                     "Scan queue row group exceeds file input");

  auto const num_rows = static_cast<SizeType>(metadata_->row_groups[row_group_idx].num_rows);
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(projection_.size());
  for (std::size_t proj_idx = 0; proj_idx < projection_.size(); ++proj_idx) {
    columns.push_back(decode_column(row_group_idx, proj_idx, stream, mr));
  }
  output = std::make_unique<Table>(num_rows, std::move(columns));
  return work_queue_->has_more() ? OperatorState::has_more_output : OperatorState::finished;
}

std::unique_ptr<Column> ParquetScanOperator::decode_column(SizeType row_group_idx,
                                                           std::size_t projection_idx,
                                                           cuda::stream_ref stream,
                                                           rmm::device_async_resource_ref mr)
{
  io::FileRowGroupMetadata const& row_group    = metadata_->row_groups[row_group_idx];
  SizeType const num_rows                      = static_cast<SizeType>(row_group.num_rows);
  SizeType const schema_col_idx                = projection_[projection_idx];
  io::FileColumnChunkMetadata const& col_chunk = row_group.column_chunks[schema_col_idx];
  DataType const type                          = column_types_[projection_idx];

  // Obtain the column chunk's bytes in pinned host memory, then copy them to the device in one
  // transfer. With the I/O cache enabled, the bytes come from the cache, where a hit skips the disk
  // read, and stay pinned via `cached_chunk` until this function returns. Otherwise the chunk is
  // pread into a transient staging buffer.
  //
  // Neither holder's release is ordered against `stream`: dropping the cache pin lets another
  // thread evict the entry and reuse its pinned block for a fresh disk read, and the transient
  // buffer goes back to the staging pool. Both must therefore outlive the H2D copy, which
  // `staging_barrier` below enforces on every exit path.
  std::size_t const staged_bytes = static_cast<std::size_t>(col_chunk.total_compressed_size);
  io::CachedColumnChunkHandle cached_chunk;
  rmm::device_buffer staging_buf;
  std::uint8_t const* staging = nullptr;
  if (staged_bytes > 0) {
    if (cache_ != nullptr) {
      cached_chunk = cache_->get_chunk(
        metadata_->paths[row_group.file_idx], col_chunk.file_offset, staged_bytes);
      staging = cached_chunk.data();
    } else {
      staging_buf               = rmm::device_buffer(staged_bytes, stream, staging_mr_);
      std::uint8_t* staging_dst = static_cast<std::uint8_t*>(staging_buf.data());
      io::pread_exact(
        file_descriptors_[row_group.file_idx], staging_dst, staged_bytes, col_chunk.file_offset);
      staging = staging_dst;
    }
  }

  // Declared after `cached_chunk` and `staging_buf`, so when this object is destroyed, it
  // synchronizes the stream before either is released. Everything below can throw (layout parsing,
  // validation, allocation, nvCOMP setup), and unwinding without the synchronization would free the
  // host bytes while the DMA still reads them.
  StagingReleaseBarrier const staging_barrier{stream};

  if (staged_bytes > 0) {
    DBCOMPILER_EXPECTS(pointer_memory_location(staging).numa_node_id() == host_node_,
                       "File scan staging is not on the GPU's CPU NUMA node",
                       NotImplementedError);
  }
  rmm::device_buffer raw_dev(staged_bytes, stream, mr);
  if (staged_bytes > 0) {
    DBCOMPILER_CUDA_TRY(
      cudaMemcpyAsync(raw_dev.data(), staging, staged_bytes, cudaMemcpyHostToDevice, stream.get()));
  }
  std::uint8_t const* raw_dev_base = static_cast<std::uint8_t const*>(raw_dev.data());

  // Each format walks the chunk's page headers on the host while the H2D copy above runs. A cached
  // chunk keeps the layout from its first walk, so later scans skip it.
  if (metadata_->format == io::ParquetFileFormat::vanilla) {
    std::shared_ptr<io::VanillaParquetChunkLayout const> const layout =
      cached_chunk ? cache_->vanilla_chunk_layout(cached_chunk)
                   : std::make_shared<io::VanillaParquetChunkLayout const>(
                       io::parse_vanilla_parquet_chunk_layout(staging, staged_bytes));
    return decode_vanilla_column(raw_dev_base, *layout, col_chunk, type, num_rows, stream, mr);
  }
  std::shared_ptr<io::CustomParquetChunkLayout const> const layout =
    cached_chunk ? cache_->custom_chunk_layout(cached_chunk)
                 : std::make_shared<io::CustomParquetChunkLayout const>(
                     io::parse_custom_parquet_chunk_layout(staging, staged_bytes));
  return decode_custom_column(raw_dev_base, *layout, col_chunk, type, num_rows, stream, mr);
}

}  // namespace dbcompiler
