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

#include "varlen_gather.hpp"

#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/nvrtc/table.cuh>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <memory>

namespace dbcompiler::groupby {

namespace {

constexpr int block_size    = 128;
constexpr int max_grid_size = 10000;

__global__ void compact_varlen_plan_kernel(unsigned long long const* string_views,
                                           SizeType num_rows,
                                           unsigned long long* block_offsets,
                                           unsigned long long* total_output_size)
{
  using BlockReduce = cub::BlockReduce<unsigned long long, block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  unsigned long long thread_total = 0;
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    unsigned long long const word = string_views[row_idx];
    unsigned short const length   = string_length(word);
    if (length > short_string_inline_max_len) { thread_total += align_varlen_size(length); }
  }

  unsigned long long const block_total = BlockReduce(reduce_storage).Sum(thread_total);
  if (threadIdx.x == 0) {
    unsigned long long const prev = atomicAdd(total_output_size, block_total);
    block_offsets[blockIdx.x]     = prev;
  }
}

__global__ void compact_varlen_scatter_kernel(unsigned long long* string_views,
                                              SizeType num_rows,
                                              char const* source_varlen,
                                              char* output_varlen,
                                              unsigned long long const* block_offsets)
{
  using BlockScan = cub::BlockScan<unsigned long long, block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ unsigned long long block_write_offset;

  if (threadIdx.x == 0) { block_write_offset = block_offsets[blockIdx.x]; }
  __syncthreads();

  for (SizeType base_row_idx = blockIdx.x * blockDim.x; base_row_idx < num_rows;
       base_row_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_row_idx + threadIdx.x;

    unsigned long long contribution = 0;
    unsigned long long word         = 0;
    unsigned short length           = 0;
    if (row_idx < num_rows) {
      word   = string_views[row_idx];
      length = string_length(word);
      if (length > short_string_inline_max_len) { contribution = align_varlen_size(length); }
    }

    unsigned long long thread_prefix;
    unsigned long long block_aggregate;
    BlockScan(scan_storage).ExclusiveSum(contribution, thread_prefix, block_aggregate);

    if (contribution > 0) {
      unsigned long long const new_offset = block_write_offset + thread_prefix;
      unsigned long long const old_offset = string_offset(word);
      auto const* src_words = reinterpret_cast<unsigned int const*>(source_varlen + old_offset);
      auto* dst_words       = reinterpret_cast<unsigned int*>(output_varlen + new_offset);
      // We can copy in words instead of bytes because the source and destination are 4-byte
      // aligned.
      unsigned int const num_words = static_cast<unsigned int>(contribution) / 4;
      for (unsigned int word_idx = 0; word_idx < num_words; ++word_idx) {
        dst_words[word_idx] = src_words[word_idx];
      }
      string_views[row_idx] = make_string_view(length, new_offset);
    }

    // Ensure every thread has finished reading block_write_offset above before thread 0 advances
    // it for the next tile. cub::BlockScan::ExclusiveSum imposes no trailing barrier, so without
    // this sync thread 0's update can race the current tile's reads.
    __syncthreads();

    if (threadIdx.x == 0) { block_write_offset += block_aggregate; }
    __syncthreads();
  }
}

__device__ inline unsigned long long make_gather_long_ref(unsigned short length,
                                                          uint16_t chunk_idx,
                                                          SizeType row_idx)
{
  return static_cast<unsigned long long>(length) |
         (static_cast<unsigned long long>(chunk_idx) << 16) |
         (static_cast<unsigned long long>(row_idx) << 32);
}

__device__ inline uint16_t gather_long_ref_chunk(unsigned long long gather_ref)
{ return static_cast<uint16_t>((gather_ref >> 16) & 0xFFFFu); }

__device__ inline SizeType gather_long_ref_row(unsigned long long gather_ref)
{ return static_cast<SizeType>(gather_ref >> 32); }

// First pass for global string gather. aggregate_extract leaves output_views as compact source-row
// references: [15:0] chunk_idx, [63:16] source row. The source column is not encoded in the view;
// the caller supplies its resolved data slot, which every chunk shares because the chunks all have
// the same schema. Short strings are finalized in place. Long strings are rewritten to a temporary
// long-ref that carries the length plus the same source row reference, and each block reserves its
// contribution in output_varlen.
__global__ void gather_string_plan_kernel(ColumnLayout const* chunk_layouts,
                                          unsigned int data_slot,
                                          unsigned long long* output_views,
                                          SizeType num_rows,
                                          unsigned long long* block_offsets,
                                          unsigned long long* total_output_size)
{
  using BlockReduce = cub::BlockReduce<unsigned long long, block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  unsigned long long thread_total = 0;
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    unsigned long long const ref = output_views[row_idx];
    uint16_t const chunk_idx     = static_cast<uint16_t>(ref & 0xFFFFu);
    SizeType const src_row_idx   = static_cast<SizeType>(ref >> 16);
    auto const* source_views =
      static_cast<unsigned long long const*>(slot_ptr(&chunk_layouts[chunk_idx], data_slot));
    unsigned long long const word = source_views[src_row_idx];
    unsigned short const length   = string_length(word);
    if (length <= short_string_inline_max_len) {
      output_views[row_idx] = word;
    } else {
      thread_total += align_varlen_size(length);
      output_views[row_idx] = make_gather_long_ref(length, chunk_idx, src_row_idx);
    }
  }

  unsigned long long const block_total = BlockReduce(reduce_storage).Sum(thread_total);
  if (threadIdx.x == 0) {
    unsigned long long const prev = atomicAdd(total_output_size, block_total);
    block_offsets[blockIdx.x]     = prev;
  }
}

// Second pass for global string gather. Long refs produced by the plan kernel are copied into the
// newly allocated output varlen buffer using a block-local scan, then output_views are rewritten to
// ordinary StringView words whose offsets point into that new buffer. Short strings were already
// finalized by the plan kernel and make zero contribution here.
__global__ void gather_string_scatter_kernel(ColumnLayout const* chunk_layouts,
                                             unsigned int data_slot,
                                             unsigned int varlen_slot,
                                             unsigned long long* output_views,
                                             SizeType num_rows,
                                             char* output_varlen,
                                             unsigned long long const* block_offsets)
{
  using BlockScan = cub::BlockScan<unsigned long long, block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ unsigned long long block_write_offset;

  if (threadIdx.x == 0) { block_write_offset = block_offsets[blockIdx.x]; }
  __syncthreads();

  for (SizeType base_row_idx = blockIdx.x * blockDim.x; base_row_idx < num_rows;
       base_row_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_row_idx + threadIdx.x;

    unsigned long long contribution = 0;
    unsigned long long old_offset   = 0;
    unsigned short length           = 0;
    char const* source_varlen       = nullptr;
    if (row_idx < num_rows) {
      unsigned long long const gather_ref = output_views[row_idx];
      length                              = string_length(gather_ref);
      if (length > short_string_inline_max_len) {
        uint16_t const chunk_idx          = gather_long_ref_chunk(gather_ref);
        SizeType const src_row_idx        = gather_long_ref_row(gather_ref);
        ColumnLayout const* source_layout = &chunk_layouts[chunk_idx];
        auto const* source_views =
          static_cast<unsigned long long const*>(slot_ptr(source_layout, data_slot));
        unsigned long long const source_word = source_views[src_row_idx];

        contribution  = align_varlen_size(length);
        old_offset    = string_offset(source_word);
        source_varlen = static_cast<char const*>(slot_ptr(source_layout, varlen_slot));
      }
    }

    unsigned long long thread_prefix;
    unsigned long long block_aggregate;
    BlockScan(scan_storage).ExclusiveSum(contribution, thread_prefix, block_aggregate);

    if (contribution > 0) {
      unsigned long long const new_offset = block_write_offset + thread_prefix;
      auto const* src_words = reinterpret_cast<unsigned int const*>(source_varlen + old_offset);
      auto* dst_words       = reinterpret_cast<unsigned int*>(output_varlen + new_offset);
      unsigned int const num_words = static_cast<unsigned int>(contribution) / 4;
      for (unsigned int word_idx = 0; word_idx < num_words; ++word_idx) {
        dst_words[word_idx] = src_words[word_idx];
      }
      output_views[row_idx] = make_string_view(length, new_offset);
    }

    // Ensure every thread has finished reading block_write_offset above before thread 0 advances
    // it for the next tile. cub::BlockScan::ExclusiveSum imposes no trailing barrier, so without
    // this sync thread 0's update can race the current tile's reads.
    __syncthreads();

    if (threadIdx.x == 0) { block_write_offset += block_aggregate; }
    __syncthreads();
  }
}

}  // namespace

std::unique_ptr<rmm::device_buffer> compact_varlen(void* string_views,
                                                   SizeType num_rows,
                                                   void const* source_varlen,
                                                   cudaStream_t stream,
                                                   rmm::device_async_resource_ref mr)
{
  // Materializing the compacted varlen buffer takes two passes because its final size is not
  // known until every surviving long string has been measured.
  //
  // Pass 1 (compact_varlen_plan_kernel): each block sums the 4-byte-aligned size of its long
  // strings, then atomically adds that subtotal to total_output_size. The value the atomic
  // returns is that block's base offset into the output buffer, stored in block_offsets. After
  // the launch, total_output_size holds the full compacted size.
  //
  // The host reads that size, returns early when no row has out-of-line bytes, and otherwise
  // allocates the output buffer.
  //
  // Pass 2 (compact_varlen_scatter_kernel): each block re-walks the same rows in the same
  // order and uses a block-local prefix scan to place each long string within the region its
  // base offset reserved, copies the bytes, and rewrites the StringView word to point at the
  // new offset. Short strings are stored inline in the word and are left untouched.

  if (num_rows == 0 || source_varlen == nullptr) { return nullptr; }
  rmm::cuda_stream_view const cuda_stream{stream};
  SizeType const grid_size = std::min(divide_round_up(num_rows, static_cast<SizeType>(block_size)),
                                      static_cast<SizeType>(max_grid_size));

  rmm::device_uvector<unsigned long long> block_offsets(grid_size, cuda_stream, mr);
  rmm::device_scalar<unsigned long long> total_output_size(0, cuda_stream, mr);

  compact_varlen_plan_kernel<<<grid_size, block_size, 0, stream>>>(
    static_cast<unsigned long long const*>(string_views),
    num_rows,
    block_offsets.data(),
    total_output_size.data());

  std::size_t const compacted_size = static_cast<std::size_t>(total_output_size.value(cuda_stream));
  if (compacted_size == 0) { return nullptr; }

  auto output_varlen = std::make_unique<rmm::device_buffer>(compacted_size, cuda_stream, mr);
  compact_varlen_scatter_kernel<<<grid_size, block_size, 0, stream>>>(
    static_cast<unsigned long long*>(string_views),
    num_rows,
    static_cast<char const*>(source_varlen),
    static_cast<char*>(output_varlen->data()),
    block_offsets.data());

  return output_varlen;
}

std::unique_ptr<rmm::device_buffer> gather_varlen(ColumnLayout const* chunk_layouts,
                                                  unsigned int data_slot,
                                                  unsigned int varlen_slot,
                                                  void* output_views,
                                                  SizeType num_rows,
                                                  cudaStream_t stream,
                                                  rmm::device_async_resource_ref mr)
{
  // Like compact_varlen, materializing the output varlen buffer takes two passes because its
  // size is not known until every gathered long string has been measured. The twist is that the
  // bytes do not live in output_views: each entry arrives as a compact (chunk, row) reference,
  // resolved through chunk_layouts at the source column's data and varlen slots.
  //
  // Pass 1 (gather_string_plan_kernel): each row dereferences its reference to the source
  // StringView. Short strings are self-contained and are finalized into output_views in place;
  // long strings are rewritten to a temporary ref carrying the length plus the same (chunk, row)
  // source location. Each block sums the 4-byte-aligned size of its long strings, atomically adds
  // that subtotal to total_output_size, and stores the returned base offset in block_offsets.
  //
  // The host reads that size, returns early when no row has out-of-line bytes, and otherwise
  // allocates the output buffer.
  //
  // Pass 2 (gather_string_scatter_kernel): each block re-walks the same rows in the same order
  // and uses a block-local prefix scan to place each long string within the region its base
  // offset reserved, copies the source bytes, and rewrites output_views to a StringView word that
  // points at the new offset. Short strings were finalized in pass 1 and are skipped.

  if (num_rows == 0) { return nullptr; }
  rmm::cuda_stream_view const cuda_stream{stream};
  SizeType const grid_size = std::min(divide_round_up(num_rows, static_cast<SizeType>(block_size)),
                                      static_cast<SizeType>(max_grid_size));

  rmm::device_uvector<unsigned long long> block_offsets(grid_size, cuda_stream, mr);
  rmm::device_scalar<unsigned long long> total_output_size(0, cuda_stream, mr);

  gather_string_plan_kernel<<<grid_size, block_size, 0, stream>>>(
    chunk_layouts,
    data_slot,
    static_cast<unsigned long long*>(output_views),
    num_rows,
    block_offsets.data(),
    total_output_size.data());

  std::size_t const gathered_size = static_cast<std::size_t>(total_output_size.value(cuda_stream));
  if (gathered_size == 0) { return nullptr; }

  auto output_varlen = std::make_unique<rmm::device_buffer>(gathered_size, cuda_stream, mr);
  gather_string_scatter_kernel<<<grid_size, block_size, 0, stream>>>(
    chunk_layouts,
    data_slot,
    varlen_slot,
    static_cast<unsigned long long*>(output_views),
    num_rows,
    static_cast<char*>(output_varlen->data()),
    block_offsets.data());

  return output_varlen;
}

}  // namespace dbcompiler::groupby
