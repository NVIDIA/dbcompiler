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

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/primitive/concatenate.hpp>
#include <dbcompiler/primitive/gather.cuh>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// Copies each StringView word from `source_views` to `views`, rebasing long strings' varlen
// offsets by `varlen_base`. Empty strings (a zero word) and inline short strings (<= 6 bytes)
// carry their characters in the word itself and are copied verbatim.
__global__ void copy_rebased_string_views_kernel(
  unsigned long long const* __restrict__ source_views,
  unsigned long long* __restrict__ views,
  SizeType num_rows,
  unsigned long long varlen_base)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    unsigned long long const word = source_views[row_idx];
    unsigned short const length   = string_length(word);
    views[row_idx]                = length > short_string_inline_max_len
                                      ? make_string_view(length, string_offset(word) + varlen_base)
                                      : word;
  }
}

void launch_copy_rebased_string_views(void const* source_views,
                                      void* views,
                                      SizeType num_rows,
                                      std::size_t varlen_base,
                                      rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);
  copy_rebased_string_views_kernel<<<grid_size, block_size, 0, stream.value()>>>(
    static_cast<unsigned long long const*>(source_views),
    static_cast<unsigned long long*>(views),
    num_rows,
    static_cast<unsigned long long>(varlen_base));
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

// Gathers `num_rows` fixed-width elements of `width` bytes from `src` through `indices` into
// `dst`, dispatching on the supported element widths to resolve a column's position list.
void gather_fixed_width(void const* src,
                        SizeType const* indices,
                        void* dst,
                        SizeType num_rows,
                        std::size_t width,
                        rmm::cuda_stream_view stream)
{
  detail::PlainPositionReader const positions{indices};
  switch (width) {
    case 1:
      detail::launch_gather<std::uint8_t>(
        detail::PlainValueReader<std::uint8_t>{static_cast<std::uint8_t const*>(src)},
        positions,
        static_cast<std::uint8_t*>(dst),
        num_rows,
        stream);
      break;
    case 4:
      detail::launch_gather<std::uint32_t>(
        detail::PlainValueReader<std::uint32_t>{static_cast<std::uint32_t const*>(src)},
        positions,
        static_cast<std::uint32_t*>(dst),
        num_rows,
        stream);
      break;
    case 8:
      detail::launch_gather<std::uint64_t>(
        detail::PlainValueReader<std::uint64_t>{static_cast<std::uint64_t const*>(src)},
        positions,
        static_cast<std::uint64_t*>(dst),
        num_rows,
        stream);
      break;
    default:
      throw NotImplementedError{
        "concatenate: unsupported fixed-width element size for position-list gather"};
  }
}

// Returns whether `column` already satisfies the per-column output contract, so a lone input's
// column can move into the result unchanged. Empty buffers pass the ownership tests.
bool is_canonical_column(Column const& column)
{
  if (column.pos_list() != nullptr || column.is_data_compressed()) { return false; }
  if (column.data_size() > 0 && !column.owns_data()) { return false; }
  if (column.varlen_size() > 0 && !column.owns_varlen()) { return false; }
  if (column.has_validity_mask() && !column.owns_validity()) { return false; }
  return true;
}

// Where each input chunk's rows landed in the output buffers, recorded for the string varlen
// pass.
struct ChunkPlacement {
  Column const* column;
  std::byte* data_dst;
  uint8_t* validity_dst;  // nullptr when the output column has no materialized mask.
  SizeType num_rows;
};

// Builds one canonical output column by appending each chunk's rows in input order.
std::unique_ptr<Column> materialize_column(std::vector<Column const*> const& chunks,
                                           SizeType total_rows,
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr)
{
  DataType const type     = chunks[0]->type();
  std::size_t const width = fixed_element_size(type.type_id());
  bool const is_string    = type.type_id() == DataType::STRING;

  bool output_has_mask = false;
  for (Column const* chunk : chunks) {
    output_has_mask |= chunk->has_validity_mask();
  }

  auto output_data =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(total_rows) * width, stream, mr);
  std::unique_ptr<rmm::device_buffer> output_validity;
  if (output_has_mask) {
    output_validity =
      std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(total_rows), stream, mr);
  }

  // First pass: place each chunk's fixed-width values and validity at its output row range.
  std::vector<ChunkPlacement> placements;
  placements.reserve(chunks.size());
  SizeType data_offset = 0;  // Logical rows written so far (also the validity byte offset).
  for (Column const* chunk : chunks) {
    SizeType const chunk_rows = chunk->num_rows();
    if (chunk_rows == 0) { continue; }

    bool const has_pos_list = chunk->pos_list() != nullptr;
    SizeType const* indices = has_pos_list ? chunk->pos_list()->indices() : nullptr;

    // Values: gather through the position list if present, or copy the contiguous chunk if not.
    // A STRING chunk's words are written by the varlen pass below, fused with compaction or
    // offset rebasing.
    std::byte* data_dst =
      static_cast<std::byte*>(output_data->data()) + static_cast<std::size_t>(data_offset) * width;
    if (!is_string) {
      if (has_pos_list) {
        gather_fixed_width(chunk->data(), indices, data_dst, chunk_rows, width, stream);
      } else {
        DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(data_dst,
                                            chunk->data(),
                                            static_cast<std::size_t>(chunk_rows) * width,
                                            cudaMemcpyDeviceToDevice,
                                            stream.value()));
      }
    }

    // Validity: only when the output mask is materialized. A chunk that has its own mask is
    // copied or gathered; a chunk without one is filled all-valid.
    uint8_t* validity_dst = nullptr;
    if (output_has_mask) {
      validity_dst = static_cast<uint8_t*>(output_validity->data()) + data_offset;
      if (chunk->has_validity_mask()) {
        if (has_pos_list) {
          detail::launch_gather<std::uint8_t>(
            detail::PlainValueReader<std::uint8_t>{
              static_cast<std::uint8_t const*>(chunk->validity())},
            detail::PlainPositionReader{indices},
            validity_dst,
            chunk_rows,
            stream);
        } else {
          DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(validity_dst,
                                              chunk->validity(),
                                              static_cast<std::size_t>(chunk_rows),
                                              cudaMemcpyDeviceToDevice,
                                              stream.value()));
        }
      } else {
        DBCOMPILER_CUDA_TRY(
          cudaMemsetAsync(validity_dst, 1, static_cast<std::size_t>(chunk_rows), stream.value()));
      }
    }

    placements.push_back({chunk, data_dst, validity_dst, chunk_rows});
    data_offset += chunk_rows;
  }

  // Second pass (STRING only): write each placed chunk's words together with the varlen bytes
  // they reference, straight to their final locations.
  std::unique_ptr<rmm::device_buffer> output_varlen;
  if (is_string && !placements.empty()) {
    // Compact chunks whose rows indirect through a position list. Dense borrowed chunks may
    // reference only part of their varlen heap (for example, after row slicing), but copying that
    // heap wholesale avoids compaction planning, a device-to-host size readback, and scattered
    // payload writes. Unreferenced bytes are harmless because StringView offsets remain valid.
    std::vector<bool> compact_flags(placements.size());
    std::size_t num_compact = 0;
    for (std::size_t placement_idx = 0; placement_idx < placements.size(); ++placement_idx) {
      Column const* chunk          = placements[placement_idx].column;
      compact_flags[placement_idx] = chunk->pos_list() != nullptr;
      if (compact_flags[placement_idx]) { ++num_compact; }
    }

    // Plan every compacted chunk, then size all of them with a single readback.
    std::vector<rmm::device_uvector<unsigned long long>> plans;
    plans.reserve(num_compact);
    rmm::device_uvector<unsigned long long> chunk_totals(num_compact, stream, mr);
    std::vector<unsigned long long> host_totals(num_compact);
    if (num_compact > 0) {
      DBCOMPILER_CUDA_TRY(cudaMemsetAsync(
        chunk_totals.data(), 0, num_compact * sizeof(unsigned long long), stream.value()));
      for (std::size_t placement_idx = 0; placement_idx < placements.size(); ++placement_idx) {
        if (!compact_flags[placement_idx]) { continue; }
        ChunkPlacement const& placement = placements[placement_idx];
        Column const* chunk             = placement.column;
        SizeType const* indices = chunk->pos_list() ? chunk->pos_list()->indices() : nullptr;
        plans.push_back(plan_compact_varlen(chunk->data(),
                                            indices,
                                            placement.num_rows,
                                            placement.validity_dst,
                                            chunk_totals.data() + plans.size(),
                                            stream,
                                            mr));
      }
      DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_totals.data(),
                                          chunk_totals.data(),
                                          num_compact * sizeof(unsigned long long),
                                          cudaMemcpyDeviceToHost,
                                          stream.value()));
      DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value()));
    }

    // Assign each chunk a 4-byte aligned region of the output varlen: the scatter moves payload
    // as 4-byte words, and every long-string offset must stay aligned. Compacted sizes are sums
    // of aligned lengths; a whole chunk's size may not be aligned, so the next region rounds up.
    std::vector<std::size_t> chunk_bases(placements.size());
    std::vector<std::size_t> chunk_sizes(placements.size());
    std::size_t total_varlen = 0;
    std::size_t compact_idx  = 0;
    for (std::size_t placement_idx = 0; placement_idx < placements.size(); ++placement_idx) {
      total_varlen               = (total_varlen + 3) & ~std::size_t{3};
      chunk_bases[placement_idx] = total_varlen;
      chunk_sizes[placement_idx] = compact_flags[placement_idx]
                                     ? static_cast<std::size_t>(host_totals[compact_idx++])
                                     : placements[placement_idx].column->varlen_size();
      total_varlen += chunk_sizes[placement_idx];
    }
    if (total_varlen > 0) {
      output_varlen = std::make_unique<rmm::device_buffer>(total_varlen, stream, mr);
    }

    std::byte* varlen_dst =
      output_varlen != nullptr ? static_cast<std::byte*>(output_varlen->data()) : nullptr;
    compact_idx = 0;
    for (std::size_t placement_idx = 0; placement_idx < placements.size(); ++placement_idx) {
      ChunkPlacement const& placement = placements[placement_idx];
      Column const* chunk             = placement.column;
      if (compact_flags[placement_idx]) {
        SizeType const* indices = chunk->pos_list() ? chunk->pos_list()->indices() : nullptr;
        scatter_compact_varlen(chunk->data(),
                               indices,
                               placement.data_dst,
                               placement.num_rows,
                               placement.validity_dst,
                               chunk->varlen(),
                               varlen_dst,
                               chunk_bases[placement_idx],
                               plans[compact_idx],
                               stream);
        ++compact_idx;
        continue;
      }
      if (chunk_sizes[placement_idx] > 0) {
        DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(varlen_dst + chunk_bases[placement_idx],
                                            chunk->varlen(),
                                            chunk_sizes[placement_idx],
                                            cudaMemcpyDeviceToDevice,
                                            stream.value()));
      }
      // A chunk at the base of the buffer keeps its offsets and needs only the plain word copy.
      if (chunk_bases[placement_idx] > 0) {
        launch_copy_rebased_string_views(chunk->data(),
                                         placement.data_dst,
                                         placement.num_rows,
                                         chunk_bases[placement_idx],
                                         stream);
      } else {
        DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(placement.data_dst,
                                            chunk->data(),
                                            static_cast<std::size_t>(placement.num_rows) * width,
                                            cudaMemcpyDeviceToDevice,
                                            stream.value()));
      }
    }
  }

  ColumnContents contents{type,
                          total_rows,
                          Buffer{std::move(output_data)},
                          output_varlen ? Buffer{std::move(output_varlen)} : Buffer{},
                          /*pos_list=*/nullptr,
                          output_validity ? Buffer{std::move(output_validity)} : Buffer{}};
  return std::make_unique<Column>(std::move(contents));
}

}  // namespace

std::unique_ptr<Table> concatenate(std::vector<std::unique_ptr<Table>> tables,
                                   rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr)
{
  // Empty input: an empty table with no columns.
  if (tables.empty()) { return std::make_unique<Table>(0, std::vector<std::unique_ptr<Column>>{}); }

  // Validate column counts, types, and encodings, and accumulate the total logical row count.
  SizeType const num_cols = tables[0]->num_columns();
  SizeType total_rows     = 0;
  for (auto const& table : tables) {
    DBCOMPILER_EXPECTS(table->num_columns() == num_cols,
                       "concatenate: all tables must have the same number of columns");
    for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
      Column const* column = table->column(col_idx);
      DBCOMPILER_EXPECTS(column->type() == tables[0]->column(col_idx)->type(),
                         "concatenate: column types must match across tables");
      // The materialization below reads each contributing chunk's data buffer as dense elements
      // and builds the output without a codec header, so appending a compressed chunk would read
      // past its packed payload and silently corrupt the result. Zero-row chunks contribute no
      // reads and are exempt, so schema-preserving empty chunks still pass through.
      if (table->num_rows() > 0) {
        DBCOMPILER_EXPECTS(!column->is_data_compressed(),
                           "concatenate: compressed input columns are not supported",
                           NotImplementedError);
        std::shared_ptr<PositionList> const& pos_list = column->pos_list();
        DBCOMPILER_EXPECTS(pos_list == nullptr || !pos_list->is_compressed(),
                           "concatenate: compressed input position lists are not supported",
                           NotImplementedError);
      }
    }
    // Guard the running sum against SizeType overflow before it under-sizes any allocation.
    DBCOMPILER_EXPECTS(table->num_rows() <= std::numeric_limits<SizeType>::max() - total_rows,
                       "concatenate: total row count exceeds SizeType range");
    total_rows += table->num_rows();
  }

  // A lone input moves through column by column: a column already in the canonical output form
  // keeps its buffers untouched, and only columns that violate the contract are rebuilt.
  if (tables.size() == 1) {
    std::vector<std::unique_ptr<Column>> input_columns = tables[0]->release();
    std::vector<std::unique_ptr<Column>> output_columns;
    output_columns.reserve(input_columns.size());
    bool rebuilt_any = false;
    try {
      for (std::unique_ptr<Column>& input_column : input_columns) {
        if (is_canonical_column(*input_column)) {
          output_columns.push_back(std::move(input_column));
          continue;
        }
        output_columns.push_back(materialize_column(
          std::vector<Column const*>{input_column.get()}, total_rows, stream, mr));
        rebuilt_any = true;
      }
    } catch (...) {
      // A prior column may already have queued reads from input_columns. Preserve the original
      // failure, but drain those reads before unwinding destroys their inputs.
      try {
        DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value()));
      } catch (...) {
      }
      throw;
    }
    // Rebuilt columns read the violating input columns asynchronously on `stream`, and those
    // columns are freed when `input_columns` goes out of scope. Synchronize while they are still
    // alive.
    if (rebuilt_any) { DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value())); }
    return std::make_unique<Table>(total_rows, std::move(output_columns));
  }

  // Multiple chunks: materialize each column by appending every chunk's rows in input order.
  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(num_cols);
  std::vector<Column const*> chunk_columns(tables.size());
  try {
    for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
      for (std::size_t table_idx = 0; table_idx < tables.size(); ++table_idx) {
        chunk_columns[table_idx] = tables[table_idx]->column(col_idx);
      }
      output_columns.push_back(materialize_column(chunk_columns, total_rows, stream, mr));
    }
  } catch (...) {
    // Keep every input alive until reads submitted for earlier columns have finished.
    try {
      DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value()));
    } catch (...) {
    }
    throw;
  }

  // All reads above are enqueued on `stream` against the input buffers, but the consumed `tables`
  // are freed when this function returns. RMM deallocation is ordered on each buffer's own stream,
  // which may differ from `stream`. Synchronize here, while the inputs are still alive, to make the
  // input frees safe regardless of their stream.
  DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value()));

  return std::make_unique<Table>(total_rows, std::move(output_columns));
}

}  // namespace dbcompiler
