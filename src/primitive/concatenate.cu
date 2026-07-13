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
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// Rebases each long string's varlen offset by `varlen_base`, run after the chunk's varlen bytes
// are appended at that base in the contiguous output buffer. Empty strings (a zero word) and
// inline short strings (<= 6 bytes) carry their characters in the word itself and are untouched.
__global__ void adjust_string_offsets_kernel(unsigned long long* __restrict__ views,
                                             SizeType num_rows,
                                             unsigned long long varlen_base)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    unsigned long long const word = views[row_idx];
    unsigned short const length   = string_length(word);
    if (length > short_string_inline_max_len) {
      views[row_idx] = make_string_view(length, string_offset(word) + varlen_base);
    }
  }
}

void launch_adjust_string_offsets(void* views,
                                  SizeType num_rows,
                                  std::size_t varlen_base,
                                  rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);
  adjust_string_offsets_kernel<<<grid_size, block_size, 0, stream.value()>>>(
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
  switch (width) {
    case 1:
      detail::launch_gather<uint8_t>(
        static_cast<uint8_t const*>(src), indices, static_cast<uint8_t*>(dst), num_rows, stream);
      break;
    case 4:
      detail::launch_gather<uint32_t>(
        static_cast<uint32_t const*>(src), indices, static_cast<uint32_t*>(dst), num_rows, stream);
      break;
    case 8:
      detail::launch_gather<uint64_t>(
        static_cast<uint64_t const*>(src), indices, static_cast<uint64_t*>(dst), num_rows, stream);
      break;
    default:
      throw NotImplementedError{
        "concatenate: unsupported fixed-width element size for position-list gather"};
  }
}

}  // namespace

std::unique_ptr<Table> concatenate(std::vector<std::unique_ptr<Table>> tables,
                                   rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr)
{
  // Empty input: an empty table with no columns.
  if (tables.empty()) { return std::make_unique<Table>(0, std::vector<std::unique_ptr<Column>>{}); }

  // Single input fast path: move the table through unchanged, zero-copy. This preserves its
  // ownership state and any position list on its columns.
  if (tables.size() == 1) { return std::move(tables[0]); }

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
        DBCOMPILER_EXPECTS(column->data_compression() == Compression::NONE,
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

  // Materialize each column by appending every chunk's rows in input order. A zero-row result
  // (every input empty) flows through this loop unchanged: each column allocates an empty data
  // buffer, no chunk contributes, and no validity mask is materialized.
  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(num_cols);
  for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
    DataType const type     = tables[0]->column(col_idx)->type();
    std::size_t const width = fixed_element_size(type.type_id());
    bool const is_string    = type.type_id() == DataType::STRING;

    // Calculate the total varlen bytes and whether any chunk carries a materialized validity mask.
    std::size_t total_varlen = 0;
    bool output_has_mask     = false;
    for (auto const& table : tables) {
      Column const* col = table->column(col_idx);
      total_varlen += col->varlen_size();
      output_has_mask |= col->has_validity_mask();
    }

    // Allocate the output buffers.
    auto output_data = std::make_unique<rmm::device_buffer>(
      static_cast<std::size_t>(total_rows) * width, stream, mr);

    std::unique_ptr<rmm::device_buffer> output_varlen;
    if (is_string && total_varlen > 0) {
      output_varlen = std::make_unique<rmm::device_buffer>(total_varlen, stream, mr);
    }

    std::unique_ptr<rmm::device_buffer> output_validity;
    if (output_has_mask) {
      output_validity =
        std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(total_rows), stream, mr);
    }

    SizeType data_offset   = 0;  // Logical rows written so far (also the validity byte offset).
    std::size_t var_offset = 0;  // Varlen bytes written so far.
    for (auto const& table : tables) {
      Column const* col         = table->column(col_idx);
      SizeType const chunk_rows = col->num_rows();
      if (chunk_rows == 0) { continue; }

      bool const has_pos_list = col->pos_list() != nullptr;
      SizeType const* indices = has_pos_list ? col->pos_list()->indices() : nullptr;

      // Data: gather through the position list if present, or copy the contiguous chunk if not.
      std::byte* data_dst = static_cast<std::byte*>(output_data->data()) +
                            static_cast<std::size_t>(data_offset) * width;
      if (has_pos_list) {
        gather_fixed_width(col->data(), indices, data_dst, chunk_rows, width, stream);
      } else {
        DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(data_dst,
                                            col->data(),
                                            static_cast<std::size_t>(chunk_rows) * width,
                                            cudaMemcpyDeviceToDevice,
                                            stream.value()));
      }

      // Varlen (strings): copy the whole chunk varlen, then rebase its long-string offsets. The
      // gathered StringView words still reference the source's varlen, which is copied unchanged.
      // FIXME: Consider gathering the varlen if the position list is much shorter than the number
      // of rows.
      if (is_string && col->varlen_size() > 0) {
        std::byte* var_dst = static_cast<std::byte*>(output_varlen->data()) + var_offset;
        DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
          var_dst, col->varlen(), col->varlen_size(), cudaMemcpyDeviceToDevice, stream.value()));
        if (var_offset > 0) {
          launch_adjust_string_offsets(data_dst, chunk_rows, var_offset, stream);
        }
        var_offset += col->varlen_size();
      }

      // Validity: only when the output mask is materialized. A chunk that has its own mask is
      // copied or gathered; a chunk without one is filled all-valid.
      if (output_has_mask) {
        uint8_t* validity_dst = static_cast<uint8_t*>(output_validity->data()) + data_offset;
        if (col->has_validity_mask()) {
          if (has_pos_list) {
            detail::launch_gather<uint8_t>(static_cast<uint8_t const*>(col->validity()),
                                           indices,
                                           validity_dst,
                                           chunk_rows,
                                           stream);
          } else {
            DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(validity_dst,
                                                col->validity(),
                                                static_cast<std::size_t>(chunk_rows),
                                                cudaMemcpyDeviceToDevice,
                                                stream.value()));
          }
        } else {
          DBCOMPILER_CUDA_TRY(
            cudaMemsetAsync(validity_dst, 1, static_cast<std::size_t>(chunk_rows), stream.value()));
        }
      }

      data_offset += chunk_rows;
    }

    ColumnContents contents{type,
                            total_rows,
                            Buffer{std::move(output_data)},
                            output_varlen ? Buffer{std::move(output_varlen)} : Buffer{},
                            /*pos_list=*/nullptr,
                            output_validity ? Buffer{std::move(output_validity)} : Buffer{}};
    output_columns.push_back(std::make_unique<Column>(std::move(contents)));
  }

  // All reads above are enqueued on `stream` against the input buffers, but the consumed `tables`
  // are freed when this function returns. RMM deallocation is ordered on each buffer's own stream,
  // which may differ from `stream`. Synchronize here, while the inputs are still alive, to make the
  // input frees safe regardless of their stream.
  DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value()));

  return std::make_unique<Table>(total_rows, std::move(output_columns));
}

}  // namespace dbcompiler
