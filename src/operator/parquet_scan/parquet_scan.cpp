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
#include <dbcompiler/operator/parquet_scan.hpp>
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
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

nvcompType_t nvcomp_type_for_width(std::size_t element_width)
{
  switch (element_width) {
    case 1: return NVCOMP_TYPE_CHAR;
    case 2: return NVCOMP_TYPE_SHORT;
    case 4: return NVCOMP_TYPE_INT;
    case 8: return NVCOMP_TYPE_LONGLONG;
    default:
      throw LogicError{"ParquetScanOperator: no nvcomp type for element width " +
                       std::to_string(element_width)};
  }
}

// Decompression options matching the cascaded compress options parquet_writer uses.
nvcompBatchedCascadedDecompressOpts_t cascaded_decompress_opts(std::size_t element_width)
{
  nvcompBatchedCascadedDecompressOpts_t opts = nvcompBatchedCascadedDecompressDefaultOpts;
  opts.algorithm_flags = static_cast<std::uint32_t>(LEGACY) | static_cast<std::uint32_t>(ANS);
  opts.type            = nvcomp_type_for_width(element_width);
  return opts;
}

// Reads exactly `bytes` bytes at `offset` from `fd`, retrying partial reads.
void pread_exact(int fd, std::uint8_t* dst, std::size_t bytes, std::int64_t offset)
{
  while (bytes > 0) {
    ssize_t const bytes_read = ::pread(fd, dst, bytes, static_cast<off_t>(offset));
    DBCOMPILER_EXPECTS(bytes_read > 0,
                       "ParquetScanOperator: pread from a parquet file failed or hit EOF",
                       SystemError);
    dst += bytes_read;
    bytes -= static_cast<std::size_t>(bytes_read);
    offset += bytes_read;
  }
}

// Copies per-chunk decompression statuses to the host and fails loudly on any error. This
// synchronizes `stream`.
void check_nvcomp_statuses(rmm::device_uvector<nvcompStatus_t> const& statuses,
                           char const* what,
                           rmm::cuda_stream_view stream)
{
  std::vector<nvcompStatus_t> host_statuses(statuses.size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_statuses.data(),
                                      statuses.data(),
                                      statuses.size() * sizeof(nvcompStatus_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();
  for (nvcompStatus_t const status : host_statuses) {
    if (status != nvcompSuccess) {
      throw NVCompError{std::string{"ParquetScanOperator: "} + what +
                        " decompression reported per-chunk status " +
                        std::to_string(static_cast<int>(status))};
    }
  }
}

// One `CompressedBlock` of a page body: its parsed framing header and where it starts.
struct BlockWork {
  io::CompressedBlockHeader header;
  std::size_t block_offset = 0;  ///< Byte offset of the block within the page body.
};

// One data page of the column chunk being decoded.
struct PageDecodeState {
  io::PageInfo info;
  SizeType row_start = 0;  ///< Index of the first row in the row group covered by this page.
  /// Page body in the raw device copy and in the pinned staging buffer.
  std::uint8_t const* dev_body  = nullptr;
  std::uint8_t const* host_body = nullptr;
  std::vector<BlockWork> blocks;
};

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
                    rmm::cuda_stream_view stream,
                    rmm::device_async_resource_ref mr)
    : src_ptrs(copy_to_device(batch.src_ptrs, stream, mr)),
      src_bytes(copy_to_device(batch.src_bytes, stream, mr)),
      dst_ptrs(copy_to_device(batch.dst_ptrs, stream, mr)),
      dst_bytes(copy_to_device(batch.dst_bytes, stream, mr))
  {
  }
};

}  // namespace

ParquetScanOperator::ParquetScanOperator(Catalog const* catalog,
                                         std::string table_name,
                                         std::vector<SizeType> projection,
                                         rmm::host_device_async_resource_ref staging_mr)
  : projection_(std::move(projection)), staging_mr_(staging_mr)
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

  metadata_ = &catalog->get_file_metadata(table_name);
  for (auto const& row_group : metadata_->row_groups) {
    DBCOMPILER_EXPECTS(row_group.num_rows <= std::numeric_limits<SizeType>::max(),
                       "ParquetScanOperator: row group row count exceeds the SizeType range");
  }

  // Open every backing file once; column chunk reads use pread at footer-recorded offsets.
  file_descriptors_.reserve(metadata_->paths.size());
  for (auto const& path : metadata_->paths) {
    int const fd = ::open(path.c_str(), O_RDONLY);
    DBCOMPILER_EXPECTS(fd >= 0, "ParquetScanOperator: could not open a parquet file", SystemError);
    file_descriptors_.push_back(fd);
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
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input == nullptr,
                     "ParquetScanOperator::execute: input must be null (source operator)");

  auto const row_group_idx  = next_row_group_.fetch_add(1, std::memory_order_relaxed);
  auto const num_row_groups = static_cast<SizeType>(metadata_->row_groups.size());
  if (row_group_idx >= num_row_groups) {
    output = nullptr;
    return OperatorState::finished;
  }

  auto const num_rows = static_cast<SizeType>(metadata_->row_groups[row_group_idx].num_rows);
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(projection_.size());
  for (std::size_t proj_idx = 0; proj_idx < projection_.size(); ++proj_idx) {
    columns.push_back(decode_column(row_group_idx, proj_idx, stream, mr));
  }
  output = std::make_unique<Table>(num_rows, std::move(columns));
  return row_group_idx + 1 < num_row_groups ? OperatorState::has_more_output
                                            : OperatorState::finished;
}

std::unique_ptr<Column> ParquetScanOperator::decode_column(SizeType row_group_idx,
                                                           std::size_t projection_idx,
                                                           rmm::cuda_stream_view stream,
                                                           rmm::device_async_resource_ref mr)
{
  io::FileRowGroupMetadata const& row_group    = metadata_->row_groups[row_group_idx];
  auto const num_rows                          = static_cast<SizeType>(row_group.num_rows);
  SizeType const schema_col_idx                = projection_[projection_idx];
  io::FileColumnChunkMetadata const& col_chunk = row_group.column_chunks[schema_col_idx];
  DataType const type                          = column_types_[projection_idx];
  bool const is_string                         = type.type_id() == DataType::STRING;
  // Element width of the page values block: the fixed value width, or int64 offsets for strings.
  std::size_t const element_width =
    is_string ? sizeof(std::int64_t) : fixed_element_size(type.type_id());
  std::size_t const num_blocks_per_page = is_string ? 2 : 1;

  // --- Phase 1: pread the row group's column chunk into a pinned staging buffer, then copy the
  // raw bytes to the device in one transfer.
  //
  // Host writes to the pinned staging buffer are not ordered by the CUDA stream, so the buffer
  // must only be freed after a sync of `stream` covering its device accesses; otherwise a later
  // allocation reusing the block could race with in-flight DMA. The final status checks below
  // establish that.
  auto const staged_bytes = static_cast<std::size_t>(col_chunk.total_compressed_size);
  rmm::device_buffer staging_buf(staged_bytes, stream, staging_mr_);
  auto* staging = static_cast<std::uint8_t*>(staging_buf.data());
  pread_exact(
    file_descriptors_[row_group.file_idx], staging, staged_bytes, col_chunk.data_page_offset);

  rmm::device_buffer raw_dev(staged_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(
    cudaMemcpyAsync(raw_dev.data(), staging, staged_bytes, cudaMemcpyHostToDevice, stream.value()));
  auto const* raw_dev_base = static_cast<std::uint8_t const*>(raw_dev.data());

  // --- Phase 2: walk the column chunk's page headers on the host.
  std::vector<io::PageInfo> const page_infos =
    io::parse_page_headers(staging, staged_bytes, col_chunk.num_values);
  std::vector<PageDecodeState> pages;
  pages.reserve(page_infos.size());
  SizeType page_row_start = 0;
  for (auto const& info : page_infos) {
    DBCOMPILER_EXPECTS(info.num_values > 0, "ParquetScanOperator: page has no values");
    PageDecodeState page;
    page.info      = info;
    page.row_start = page_row_start;
    page.host_body = staging + info.body_offset;
    page.dev_body  = raw_dev_base + info.body_offset;
    pages.push_back(page);
    page_row_start += static_cast<SizeType>(info.num_values);
  }

  // --- Phase 3: parse every page's CompressedBlock framing headers from the staging buffer.
  for (PageDecodeState& page : pages) {
    std::size_t const body_bytes = static_cast<std::size_t>(page.info.page_size);
    std::size_t block_offset     = 0;
    for (std::size_t block_idx = 0; block_idx < num_blocks_per_page; ++block_idx) {
      DBCOMPILER_EXPECTS(block_offset < body_bytes,
                         "ParquetScanOperator: page body is missing an expected block");
      page.blocks.push_back(BlockWork{
        io::parse_compressed_block_header(page.host_body + block_offset, body_bytes - block_offset),
        block_offset});
      io::CompressedBlockHeader const& header = page.blocks.back().header;
      block_offset += header.header_bytes + header.payload_bytes;
    }
  }

  // --- Phase 4: validate the blocks and assemble the batched decode work.
  // Fixed-width values and string offsets decode directly into their final buffers (the offsets are
  // chunk-absolute int64 end offsets, so page `p` lands at entries `[row_start + 1, row_start +
  // num_values]` of the global offsets).
  // Snappy chars decode straight from the page bodies into the packed varlen buffer: the Snappy
  // decompressor takes byte-aligned inputs and outputs (checked below).
  auto const in_align = [&] {
    nvcompAlignmentRequirements_t cascaded_requirements{};
    DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedDecompressGetRequiredAlignments(
      cascaded_decompress_opts(element_width), &cascaded_requirements));
    // The queried requirement is not sufficient in practice: this nvcomp build reports input
    // alignment 4 for LEGACY|ANS cascaded opts, but its internal ANS pass faults with
    // "misaligned address" unless chunks sit at the 8-byte static requirement from the headers.
    return std::max<std::size_t>(cascaded_requirements.input,
                                 nvcompCascadedRequiredDecompressionAlignment);
  }();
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
  // destination — a fixed-width page's slot in the dense output, or a string offset page's slot
  // in the int64 global offsets — must meet it (checked per page below).
  auto const out_align = [&] {
    nvcompAlignmentRequirements_t cascaded_requirements{};
    DBCOMPILER_NVCOMP_TRY(nvcompBatchedCascadedDecompressGetRequiredAlignments(
      cascaded_decompress_opts(element_width), &cascaded_requirements));
    return std::max<std::size_t>(cascaded_requirements.output,
                                 nvcompCascadedRequiredDecompressionAlignment);
  }();

  DecodeBatch values_batch;                   // cascaded: fixed-width values, or string offsets
  DecodeBatch chars_batch;                    // Snappy: string characters
  std::vector<DeviceByteCopy> repack_copies;  // compressed cascaded chunks -> aligned positions

  // Parquet stores chunks tightly packed, so later chunks may not meet nvCOMP’s required 8-byte
  // input alignment. We use a repack buffer to realign. The repack buffer is laid out on the host
  // first, then allocated in one shot.
  // TODO: Investigate whether we can change the writer to guarantee alignment.
  std::size_t repack_bytes = 0;
  std::int64_t total_chars = 0;

  for (PageDecodeState const& page : pages) {
    io::CompressedBlockHeader const& values_header = page.blocks[0].header;
    DBCOMPILER_EXPECTS(!is_string || values_header.element_width == sizeof(std::int64_t),
                       "ParquetScanOperator: string offsets block is not int64");
    // Strings store one chunk-absolute int64 end offset per row (the leading zero is implicit).
    std::size_t const expected_values_bytes =
      static_cast<std::size_t>(page.info.num_values) * element_width;
    DBCOMPILER_EXPECTS(values_header.algorithm == io::BlockAlgorithm::cascaded &&
                         values_header.element_width == element_width &&
                         values_header.uncompressed_bytes == expected_values_bytes,
                       "ParquetScanOperator: page values block does not match the column type");
    // Direct decode requires every page destination to meet the decompressor's output alignment
    // (probing confirmed 8 bytes suffice and that chunks write exactly their uncompressed size).
    // Fixed-width pages land at element `row_start` of the dense output; string offset pages land
    // at element `row_start + 1` of the int64 global offsets, which is always 8-byte aligned. The
    // writer cuts fixed-width pages at aligned value counts, so this only fires on files written
    // with a pathological page size.
    std::size_t const dst_element_idx =
      static_cast<std::size_t>(page.row_start) + (is_string ? 1 : 0);
    DBCOMPILER_EXPECTS(
      dst_element_idx * element_width % out_align == 0,
      "ParquetScanOperator: page start row is misaligned for direct decode into the dense "
      "output; re-encode the file with page value counts that keep every page destination "
      "aligned",
      NotImplementedError);
    for (std::uint32_t chunk_idx = 0; chunk_idx < values_header.num_chunks; ++chunk_idx) {
      repack_bytes = align_up(repack_bytes + values_header.compressed_sizes[chunk_idx], in_align);
    }

    if (is_string) {
      io::CompressedBlockHeader const& chars_header = page.blocks[1].header;
      DBCOMPILER_EXPECTS(
        chars_header.algorithm == io::BlockAlgorithm::snappy && chars_header.element_width == 1,
        "ParquetScanOperator: page chars block is not Snappy");
      total_chars += static_cast<std::int64_t>(chars_header.uncompressed_bytes);
    }
  }

  rmm::device_buffer repack(repack_bytes, stream, mr);
  auto* repack_base = static_cast<std::uint8_t*>(repack.data());

  // Output buffers. String offset pages decode directly into `global_offsets` entries
  // `[1, num_rows]`; entry 0 is the implicit leading zero, written before the column is built.
  std::size_t const out_data_bytes =
    is_string ? 0 : static_cast<std::size_t>(num_rows) * element_width;
  auto out_data = std::make_unique<rmm::device_buffer>(out_data_bytes, stream, mr);
  rmm::device_buffer chars_buf(is_string ? static_cast<std::size_t>(total_chars) : 0, stream, mr);
  auto* chars_base_ptr = static_cast<std::uint8_t*>(chars_buf.data());
  rmm::device_buffer global_offsets(
    is_string ? (static_cast<std::size_t>(num_rows) + 1) * sizeof(std::int64_t) : 0, stream, mr);
  auto* global_offsets_base = static_cast<std::uint8_t*>(global_offsets.data());

  std::size_t repack_cursor = 0;
  // Appends one block's chunks to `batch`; decoded chunks land contiguously at `dst_base`. When
  // `repack_input` is set, the compressed chunks (tightly packed in the file) are first copied to
  // `in_align`ed positions in the repack buffer.
  auto const add_block_chunks = [&](DecodeBatch& batch,
                                    BlockWork const& block,
                                    std::uint8_t const* dev_body,
                                    std::uint8_t* dst_base,
                                    bool repack_input) {
    std::uint8_t const* payload = dev_body + block.block_offset + block.header.header_bytes;
    std::size_t payload_cursor  = 0;
    for (std::uint32_t chunk_idx = 0; chunk_idx < block.header.num_chunks; ++chunk_idx) {
      std::size_t const compressed_size = block.header.compressed_sizes[chunk_idx];
      std::uint8_t const* src           = payload + payload_cursor;
      if (repack_input) {
        std::uint8_t* aligned_src = repack_base + repack_cursor;
        repack_cursor             = align_up(repack_cursor + compressed_size, in_align);
        repack_copies.push_back(DeviceByteCopy{src, aligned_src, compressed_size});
        src = aligned_src;
      }
      payload_cursor += compressed_size;
      batch.add_chunk(src,
                      compressed_size,
                      dst_base + static_cast<std::size_t>(chunk_idx) * block.header.chunk_bytes,
                      block.header.uncompressed_chunk_bytes(chunk_idx));
    }
  };

  auto* out_base         = static_cast<std::uint8_t*>(out_data->data());
  std::int64_t char_base = 0;  // offset of the current page's chars in the packed chars buffer
  for (PageDecodeState const& page : pages) {
    if (is_string) {
      add_block_chunks(
        values_batch,
        page.blocks[0],
        page.dev_body,
        global_offsets_base + (static_cast<std::size_t>(page.row_start) + 1) * element_width,
        true);

      BlockWork const& chars_block = page.blocks[1];
      add_block_chunks(chars_batch, chars_block, page.dev_body, chars_base_ptr + char_base, false);
      char_base += static_cast<std::int64_t>(chars_block.header.uncompressed_bytes);
    } else {
      add_block_chunks(values_batch,
                       page.blocks[0],
                       page.dev_body,
                       out_base + static_cast<std::size_t>(page.row_start) * element_width,
                       true);
    }
  }

  // --- Phase 5: run the device work: repack, batched decompression, string assembly.
  batched_memcpy(repack_copies, stream, mr);

  rmm::device_uvector<nvcompStatus_t> values_statuses(values_batch.num_chunks(), stream, mr);
  rmm::device_uvector<std::size_t> values_actual_bytes(values_batch.num_chunks(), stream, mr);
  std::unique_ptr<DeviceBatchArrays> values_arrays;
  rmm::device_buffer values_temp(0, stream, mr);
  if (values_batch.num_chunks() > 0) {
    // The LEGACY|ANS cascaded decompressor requires the queried temp buffer; passing none makes
    // the launch fail with nvcompErrorInvalidValue (and flags=0 would decode silently wrong).
    std::size_t temp_bytes = 0;
    DBCOMPILER_NVCOMP_TRY(
      nvcompBatchedCascadedDecompressGetTempSizeAsync(values_batch.num_chunks(),
                                                      values_batch.max_uncompressed_chunk_bytes,
                                                      cascaded_decompress_opts(element_width),
                                                      &temp_bytes,
                                                      values_batch.total_uncompressed_bytes));
    values_temp   = rmm::device_buffer(temp_bytes, stream, mr);
    values_arrays = std::make_unique<DeviceBatchArrays>(values_batch, stream, mr);
    DBCOMPILER_NVCOMP_TRY(
      nvcompBatchedCascadedDecompressAsync(values_arrays->src_ptrs->data(),
                                           values_arrays->src_bytes->data(),
                                           values_arrays->dst_bytes->data(),
                                           values_actual_bytes.data(),
                                           values_batch.num_chunks(),
                                           values_temp.data(),
                                           temp_bytes,
                                           values_arrays->dst_ptrs->data(),
                                           cascaded_decompress_opts(element_width),
                                           values_statuses.data(),
                                           stream.value()));
  }

  rmm::device_uvector<nvcompStatus_t> chars_statuses(chars_batch.num_chunks(), stream, mr);
  rmm::device_uvector<std::size_t> chars_actual_bytes(chars_batch.num_chunks(), stream, mr);
  std::unique_ptr<DeviceBatchArrays> chars_arrays;
  rmm::device_buffer chars_temp(0, stream, mr);
  if (chars_batch.num_chunks() > 0) {
    std::size_t temp_bytes = 0;
    DBCOMPILER_NVCOMP_TRY(
      nvcompBatchedSnappyDecompressGetTempSizeAsync(chars_batch.num_chunks(),
                                                    chars_batch.max_uncompressed_chunk_bytes,
                                                    nvcompBatchedSnappyDecompressDefaultOpts,
                                                    &temp_bytes,
                                                    chars_batch.total_uncompressed_bytes));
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
                                         stream.value()));
  }

  std::unique_ptr<Column> column;
  if (is_string) {
    // The offset pages decoded the chunk-absolute int64 end offsets into entries `[1, num_rows]`;
    // write the implicit leading zero and build the StringView column.
    DBCOMPILER_CUDA_TRY(
      cudaMemsetAsync(global_offsets.data(), 0, sizeof(std::int64_t), stream.value()));
    ColumnContents contents = convert_offsets_to_string_column<std::int64_t>(
      static_cast<std::int64_t const*>(global_offsets.data()),
      static_cast<char const*>(chars_buf.data()),
      num_rows,
      stream,
      mr);
    contents.type = type;
    column        = std::make_unique<Column>(std::move(contents));
  } else {
    column = std::make_unique<Column>(type, num_rows, Buffer{std::move(out_data)});
  }

  // Fail loudly if any nvCOMP chunk reported a decode error. The check synchronizes the stream,
  // which also makes the pinned staging buffer safe to release back to `staging_mr_` when this
  // function returns (the values check always runs because every page carries a values block).
  if (values_batch.num_chunks() > 0) {
    check_nvcomp_statuses(values_statuses, "cascaded values block", stream);
  }
  if (chars_batch.num_chunks() > 0) {
    check_nvcomp_statuses(chars_statuses, "Snappy chars block", stream);
  }

  return column;
}

}  // namespace dbcompiler
