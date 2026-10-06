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
#include <dbcompiler/io/detail/nvcomp_options.hpp>
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/io/read.hpp>
#include <dbcompiler/operator/parquet_scan.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/string_conversion.hpp>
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

// Copies low-level nvCOMP results to the host, checks every status, and validates the decoded sizes
// against the page framing. This synchronizes `stream`.
void check_nvcomp_results(rmm::device_uvector<nvcompStatus_t> const& statuses,
                          rmm::device_uvector<std::size_t> const& actual_bytes,
                          std::vector<std::size_t> const& expected_bytes,
                          char const* what,
                          rmm::cuda_stream_view stream)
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
                                      stream.value()));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_actual_bytes.data(),
                                      actual_bytes.data(),
                                      actual_bytes.size() * sizeof(std::size_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();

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
                    rmm::cuda_stream_view stream,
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
  rmm::cuda_stream_view stream;

  ~StagingReleaseBarrier() { stream.synchronize_no_throw(); }
};

}  // namespace

ParquetScanOperator::ParquetScanOperator(Catalog const* catalog,
                                         std::string table_name,
                                         std::vector<SizeType> projection,
                                         rmm::host_device_async_resource_ref staging_mr,
                                         std::optional<ScanWork> work,
                                         io::IOCache* cache)
  : cache_(cache),
    projection_(std::move(projection)),
    staging_mr_(staging_mr),
    work_{std::vector<std::shared_ptr<ScanWorkQueue>>{}}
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

  work_      = work.has_value() ? std::move(*work) : local_scan_work(*catalog, table_name);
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
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input == nullptr,
                     "ParquetScanOperator::execute: input must be null (source operator)");

  auto const claimed = work_.claim();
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
  return work_.has_more() ? OperatorState::has_more_output : OperatorState::finished;
}

std::unique_ptr<Column> ParquetScanOperator::decode_column(SizeType row_group_idx,
                                                           std::size_t projection_idx,
                                                           rmm::cuda_stream_view stream,
                                                           rmm::device_async_resource_ref mr)
{
  io::FileRowGroupMetadata const& row_group    = metadata_->row_groups[row_group_idx];
  SizeType const num_rows                      = static_cast<SizeType>(row_group.num_rows);
  SizeType const schema_col_idx                = projection_[projection_idx];
  io::FileColumnChunkMetadata const& col_chunk = row_group.column_chunks[schema_col_idx];
  DataType const type                          = column_types_[projection_idx];
  bool const is_string                         = type.type_id() == DataType::STRING;
  // Element width of a values block: the fixed value width, or int64 offsets for strings.
  std::size_t const element_width =
    is_string ? sizeof(std::int64_t) : fixed_element_size(type.type_id());

  // --- Phase 1: obtain the column chunk's bytes in pinned host memory, then copy them to the
  // device in one transfer. With the I/O cache enabled the bytes come from the cache — a hit skips
  // the disk read — and stay pinned via `cached_chunk` until this function returns. Otherwise the
  // chunk is pread into a transient staging buffer.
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
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      raw_dev.data(), staging, staged_bytes, cudaMemcpyHostToDevice, stream.value()));
  }
  std::uint8_t const* raw_dev_base = static_cast<std::uint8_t const*>(raw_dev.data());
  // The framing aligns compressed chunks relative to the column chunk start, so the staged base
  // must be at least as aligned for the guarantee to carry to the chunk device pointers.
  DBCOMPILER_EXPECTS(
    reinterpret_cast<std::uintptr_t>(raw_dev_base) % io::compressed_block_payload_alignment == 0,
    "ParquetScanOperator: staged column chunk base is misaligned");

  // --- Phase 2: get the chunk's parsed page/framing layout. The host-side walk overlaps with the
  // H2D copy above.
  std::shared_ptr<io::ParquetColumnChunkLayout const> const layout =
    cached_chunk ? cache_->chunk_layout(cached_chunk)
                 : std::make_shared<io::ParquetColumnChunkLayout const>(
                     io::parse_column_chunk_layout(staging, staged_bytes));
  DBCOMPILER_EXPECTS(layout->num_rows == num_rows,
                     "ParquetScanOperator: column chunk row count does not match its row group");
  bool const has_dictionary = layout->dictionary_page.has_value();
  DBCOMPILER_EXPECTS(
    has_dictionary == col_chunk.has_dictionary,
    "ParquetScanOperator: dictionary page presence does not match the footer metadata");
  SizeType const physical_num_values =
    has_dictionary ? static_cast<SizeType>(layout->dictionary_page->info.num_values) : num_rows;

  // --- Phase 3: validate the blocks and assemble the batched decode work.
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
                     "incompatible with the NVCOMP-parquet framing",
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

  std::vector<io::ParquetPageLayout const*> value_pages;
  if (has_dictionary) {
    value_pages.push_back(&*layout->dictionary_page);
  } else {
    value_pages.reserve(layout->pages.size());
    for (io::ParquetPageLayout const& page : layout->pages) {
      value_pages.push_back(&page);
    }
  }

  std::size_t const expected_blocks_per_page = is_string ? 2 : 1;
  for (io::ParquetPageLayout const* page_ptr : value_pages) {
    io::ParquetPageLayout const& page = *page_ptr;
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
    for (io::ParquetPageLayout const& page : layout->pages) {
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
                                    io::ParquetPageCompressedBlock const& block,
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
  for (io::ParquetPageLayout const* page_ptr : value_pages) {
    io::ParquetPageLayout const& page = *page_ptr;
    std::uint8_t const* dev_body      = raw_dev_base + page.info.body_offset;
    if (is_string) {
      add_block_chunks(
        values_batch,
        page.blocks[0],
        dev_body,
        global_offsets_base + (static_cast<std::size_t>(page.row_start) + 1) * element_width);

      io::ParquetPageCompressedBlock const& chars_block = page.blocks[1];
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
    for (io::ParquetPageLayout const& page : layout->pages) {
      std::uint8_t const* dev_body = raw_dev_base + page.info.body_offset;
      add_block_chunks(codes_batch,
                       page.blocks[0],
                       dev_body,
                       codes_base + static_cast<std::size_t>(page.row_start) * sizeof(SizeType));
    }
  }

  // --- Phase 4: run the device work: batched decompression, then optional dictionary gather.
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
                                                 stream.value()));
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
                                                               stream.value()));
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
                                               stream.value()));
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
                                                 stream.value()));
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
                                                               stream.value()));
  }

  if (is_string) {
    // The offset pages decoded end offsets into entries `[1, physical_num_values]`.
    DBCOMPILER_CUDA_TRY(
      cudaMemsetAsync(global_offsets.data(), 0, sizeof(std::int64_t), stream.value()));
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

}  // namespace dbcompiler
