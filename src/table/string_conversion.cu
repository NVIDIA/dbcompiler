/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>

#include <array>
#include <cstdint>
#include <limits>

namespace dbcompiler {

namespace {

constexpr int block_size    = 128;
constexpr int max_grid_size = 10000;

// Replaces `data` with its exclusive prefix sum, taking the scan's temporary storage from `mr`.
template <typename T>
void exclusive_sum_in_place(T* data,
                            std::size_t count,
                            cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  auto const num_items      = static_cast<std::int64_t>(count);
  std::size_t storage_bytes = 0;
  DBCOMPILER_CUDA_TRY(
    cub::DeviceScan::ExclusiveSum(nullptr, storage_bytes, data, data, num_items, stream.get()));
  rmm::device_buffer storage(storage_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    storage.data(), storage_bytes, data, data, num_items, stream.get()));
}

// The plan and scatter kernels below must use the same grid, the same per-block row ranges, and the
// same null/inline/long classification, so the scatter's per-block BlockScan re-derives exactly the
// offsets the plan's per-block totals reserved.
//
// `gathers_rows` selects whether words are read through `indices` (a position-list-backed
// selection) or densely.

template <bool gathers_rows>
__global__ void compact_varlen_plan_kernel(unsigned long long const* source_views,
                                           SizeType const* __restrict__ indices,
                                           SizeType num_rows,
                                           uint8_t const* __restrict__ validity,
                                           unsigned long long* __restrict__ block_offsets,
                                           unsigned long long* __restrict__ total_output_size)
{
  using BlockReduce = cub::BlockReduce<unsigned long long, block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  unsigned long long thread_total = 0;
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    if (validity != nullptr && validity[row_idx] == 0) { continue; }
    SizeType const source_row_idx = gathers_rows ? indices[row_idx] : row_idx;
    unsigned short const length   = string_length(source_views[source_row_idx]);
    if (length > short_string_inline_max_len) { thread_total += align_varlen_size(length); }
  }

  unsigned long long const block_total = BlockReduce(reduce_storage).Sum(thread_total);
  if (threadIdx.x == 0) {
    unsigned long long const previous_total = atomicAdd(total_output_size, block_total);
    block_offsets[blockIdx.x]               = previous_total;
  }
}

// Copies the `length` bytes a StringView points at into a fresh 4-byte aligned varlen slot, as
// whole words, and zero-fills the slot's padding tail.
//
// A view produced by a string column starts 4-byte aligned, but a substring view produced by a
// computed projection may start at any byte inside its source string. Both are read with aligned
// 32-bit loads: the source is addressed from the aligned word containing its first byte, and when
// that byte is not word-aligned each output word is the funnel shift of two consecutive source
// words. The next source word is loaded only when the remaining bytes reach into it, and those
// bytes lie inside the source string, so no load reads past the string's own padded slot. The tail
// mask both clears bytes the source string carried after the substring's end and writes the zero
// padding the string helpers rely on.
__device__ inline void copy_view_bytes_to_varlen(char const* source_varlen,
                                                 unsigned long long source_offset,
                                                 unsigned int length,
                                                 unsigned int* destination_words)
{
  unsigned int const misalignment = static_cast<unsigned int>(source_offset & 3ull);
  auto const* source_words =
    reinterpret_cast<unsigned int const*>(source_varlen + (source_offset - misalignment));
  unsigned int const shift_bits = 8u * misalignment;
  unsigned int const num_words  = (length + 3u) / 4u;
  for (unsigned int word_idx = 0; word_idx < num_words; ++word_idx) {
    unsigned int const remaining = length - 4u * word_idx;
    unsigned int word            = source_words[word_idx];
    if (shift_bits != 0u) {
      bool const needs_next_word = remaining + misalignment > 4u;
      unsigned int const next    = needs_next_word ? source_words[word_idx + 1] : 0u;
      word                       = __funnelshift_r(word, next, shift_bits);
    }
    if (remaining < 4u) { word &= (1u << (8u * remaining)) - 1u; }
    destination_words[word_idx] = word;
  }
}

template <bool gathers_rows>
__global__ void compact_varlen_scatter_kernel(unsigned long long const* source_views,
                                              SizeType const* __restrict__ indices,
                                              unsigned long long* output_views,
                                              SizeType num_rows,
                                              uint8_t const* __restrict__ validity,
                                              char const* source_varlen,
                                              char* output_varlen,
                                              unsigned long long varlen_base,
                                              unsigned long long const* __restrict__ block_offsets)
{
  using BlockScan = cub::BlockScan<unsigned long long, block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ unsigned long long block_write_offset;

  if (threadIdx.x == 0) { block_write_offset = block_offsets[blockIdx.x]; }
  __syncthreads();

  for (SizeType base_row_idx = blockIdx.x * blockDim.x; base_row_idx < num_rows;
       base_row_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_row_idx + threadIdx.x;

    bool valid                      = false;
    unsigned long long contribution = 0;
    unsigned long long word         = 0;
    unsigned short length           = 0;
    if (row_idx < num_rows) {
      valid = validity == nullptr || validity[row_idx] != 0;
      if (valid) {
        SizeType const source_row_idx = gathers_rows ? indices[row_idx] : row_idx;
        word                          = source_views[source_row_idx];
        length                        = string_length(word);
        if (length > short_string_inline_max_len) { contribution = align_varlen_size(length); }
      }
    }

    unsigned long long thread_prefix;
    unsigned long long block_aggregate;
    BlockScan(scan_storage).ExclusiveSum(contribution, thread_prefix, block_aggregate);

    if (row_idx < num_rows) {
      if (contribution > 0) {
        unsigned long long const new_offset = varlen_base + block_write_offset + thread_prefix;
        copy_view_bytes_to_varlen(source_varlen,
                                  string_offset(word),
                                  length,
                                  reinterpret_cast<unsigned int*>(output_varlen + new_offset));
        output_views[row_idx] = make_string_view(length, new_offset);
      } else {
        // Write 0 for null rows and the source word for empty and inline strings.
        output_views[row_idx] = valid ? word : 0;
      }
    }

    // BlockScan has no trailing barrier. Finish every read of the current tile's base before
    // thread 0 advances it for the next tile.
    __syncthreads();
    if (threadIdx.x == 0) { block_write_offset += block_aggregate; }
    __syncthreads();
  }
}

// A StringView word stores the length in 16 bits, so it describes at most this many bytes.
constexpr std::int64_t max_string_view_length = std::numeric_limits<unsigned short>::max();

// offsets_plan_kernel and offsets_scatter_kernel are launched with the same grid and iterate
// rows with the same block-strided tile mapping, so the per-block varlen totals recorded by the
// plan kernel are exactly the bytes the scatter kernel consumes per block. Any change to the
// row-to-block mapping must be made to both kernels together.
//
// The plan kernel also sets `*has_invalid_length` when a length is negative or does not fit a
// StringView. The host checks the flag before the scatter runs, so the scatter only ever sees
// lengths in range.

template <typename OffsetType>
__global__ void offsets_plan_kernel(OffsetType const* offsets,
                                    SizeType num_rows,
                                    unsigned long long* block_varlen_sizes,
                                    unsigned long long* has_invalid_length)
{
  using BlockReduce = cub::BlockReduce<unsigned long long, block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  unsigned long long block_total = 0;
  bool thread_has_invalid_length = false;

  for (SizeType base_row_idx = blockIdx.x * blockDim.x; base_row_idx < num_rows;
       base_row_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_row_idx + threadIdx.x;

    unsigned long long contribution = 0;
    if (row_idx < num_rows) {
      OffsetType const length = offsets[row_idx + 1] - offsets[row_idx];
      if (length < 0 || length > max_string_view_length) {
        thread_has_invalid_length = true;
      } else if (length > short_string_inline_max_len) {
        contribution = align_varlen_size(length);
      }
    }

    unsigned long long tile_total = BlockReduce(reduce_storage).Sum(contribution);
    if (threadIdx.x == 0) { block_total += tile_total; }
    __syncthreads();
  }

  if (threadIdx.x == 0) { block_varlen_sizes[blockIdx.x] = block_total; }
  // Racing stores all write the same value, so no atomic is needed.
  if (thread_has_invalid_length) { *has_invalid_length = 1; }
}

// Copies one string into the varlen buffer with 4-byte word stores: the destination is 4-byte
// aligned by construction (align_varlen_size), so the payload is written as full words assembled
// from the unaligned source. The final partial word zero-fills the 0-3 padding bytes so wide
// aligned loads over the padded tail see deterministic bytes (see docs/strings.md "Varlen buffer
// alignment").
__device__ inline void copy_string_to_varlen(char const* src,
                                             char* dst,
                                             unsigned int length,
                                             unsigned long long aligned_len)
{
  auto* dst_words                   = reinterpret_cast<unsigned int*>(dst);
  unsigned int const num_full_words = length / 4;
  for (unsigned int word_idx = 0; word_idx < num_full_words; ++word_idx) {
    // FIXME: memcpy would copy one byte at a time. Could we use a wider load?
    unsigned int word;
    memcpy(&word, src + word_idx * 4ull, sizeof(unsigned int));
    dst_words[word_idx] = word;
  }
  if (num_full_words * 4ull < aligned_len) {
    unsigned int word = 0;
    for (unsigned int byte_idx = num_full_words * 4; byte_idx < length; ++byte_idx) {
      word |= static_cast<unsigned int>(static_cast<unsigned char>(src[byte_idx]))
              << (8 * (byte_idx % 4));
    }
    dst_words[num_full_words] = word;
  }
}

template <typename OffsetType>
__global__ void offsets_scatter_kernel(OffsetType const* offsets,
                                       char const* chars,
                                       SizeType num_rows,
                                       unsigned long long const* block_varlen_offsets,
                                       unsigned long long* output_views,
                                       char* output_varlen)
{
  using BlockScan = cub::BlockScan<unsigned long long, block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;

  // Every thread keeps its own copy of the block's varlen cursor; ExclusiveSum returns the same
  // tile aggregate to all threads, so the copies advance in lockstep without a broadcast.
  unsigned long long block_write_offset = block_varlen_offsets[blockIdx.x];

  for (SizeType base_row_idx = blockIdx.x * blockDim.x; base_row_idx < num_rows;
       base_row_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_row_idx + threadIdx.x;

    unsigned long long char_start = 0;
    unsigned int length           = 0;
    if (row_idx < num_rows) {
      char_start = static_cast<unsigned long long>(offsets[row_idx]);
      length     = static_cast<unsigned int>(offsets[row_idx + 1] - offsets[row_idx]);
    }
    unsigned long long const aligned_len =
      length > short_string_inline_max_len ? align_varlen_size(length) : 0;

    unsigned long long row_varlen_offset = 0;
    unsigned long long tile_total        = 0;
    BlockScan(scan_storage).ExclusiveSum(aligned_len, row_varlen_offset, tile_total);

    if (row_idx < num_rows) {
      if (length == 0) {
        output_views[row_idx] = 0;
      } else if (length <= short_string_inline_max_len) {
        auto const short_len    = static_cast<unsigned short>(length);
        unsigned long long word = 0;
        memcpy(reinterpret_cast<char*>(&word), &short_len, sizeof(unsigned short));
        memcpy(reinterpret_cast<char*>(&word) + 2, chars + char_start, length);
        output_views[row_idx] = word;
      } else {
        unsigned long long const write_offset = block_write_offset + row_varlen_offset;
        copy_string_to_varlen(
          chars + char_start, output_varlen + write_offset, length, aligned_len);
        output_views[row_idx] = make_string_view(static_cast<unsigned short>(length), write_offset);
      }
    }

    block_write_offset += tile_total;
    __syncthreads();
  }
}

// dbcompiler StringViews -> offsets + chars  (reverse direction).

template <typename OffsetType>
__global__ void views_to_lengths_kernel(unsigned long long const* views,
                                        SizeType num_rows,
                                        OffsetType* lengths)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    lengths[row_idx] = static_cast<OffsetType>(string_length(views[row_idx]));
  }
}

template <typename OffsetType>
__global__ void views_to_chars_scatter_kernel(unsigned long long const* views,
                                              char const* varlen,
                                              SizeType num_rows,
                                              OffsetType const* offsets,
                                              char* chars)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    unsigned long long const word = views[row_idx];
    auto const length             = string_length(word);
    if (length == 0) { continue; }

    char const* src;
    if (length <= short_string_inline_max_len) {
      src = reinterpret_cast<char const*>(&views[row_idx]) + 2;
    } else {
      src = varlen + string_offset(word);
    }
    // FIXME: Copy one char at a time is inefficient for long strings.
    memcpy(chars + offsets[row_idx], src, length);
  }
}

}  // namespace

rmm::device_uvector<unsigned long long> plan_compact_varlen(void const* source_views,
                                                            SizeType const* indices,
                                                            SizeType num_rows,
                                                            void const* validity,
                                                            unsigned long long* total_size,
                                                            cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr)
{
  SizeType const grid_size = std::min(divide_round_up(num_rows, static_cast<SizeType>(block_size)),
                                      static_cast<SizeType>(max_grid_size));
  rmm::device_uvector<unsigned long long> block_offsets(grid_size, stream, mr);
  if (num_rows == 0) { return block_offsets; }

  auto const* views       = static_cast<unsigned long long const*>(source_views);
  auto const* valid_bytes = static_cast<uint8_t const*>(validity);
  if (indices != nullptr) {
    compact_varlen_plan_kernel<true><<<grid_size, block_size, 0, stream.get()>>>(
      views, indices, num_rows, valid_bytes, block_offsets.data(), total_size);
  } else {
    compact_varlen_plan_kernel<false><<<grid_size, block_size, 0, stream.get()>>>(
      views, nullptr, num_rows, valid_bytes, block_offsets.data(), total_size);
  }
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
  return block_offsets;
}

void scatter_compact_varlen(void const* source_views,
                            SizeType const* indices,
                            void* output_views,
                            SizeType num_rows,
                            void const* validity,
                            void const* source_varlen,
                            void* output_varlen,
                            std::size_t varlen_base,
                            rmm::device_uvector<unsigned long long> const& block_offsets,
                            cuda::stream_ref stream)
{
  if (num_rows == 0) { return; }
  // Relaunch with the plan's grid so each block re-derives the offsets its plan pass reserved.
  auto const grid_size = static_cast<SizeType>(block_offsets.size());

  auto const* views_in    = static_cast<unsigned long long const*>(source_views);
  auto* views_out         = static_cast<unsigned long long*>(output_views);
  auto const* valid_bytes = static_cast<uint8_t const*>(validity);
  auto const* varlen_in   = static_cast<char const*>(source_varlen);
  auto* varlen_out        = static_cast<char*>(output_varlen);
  auto const base         = static_cast<unsigned long long>(varlen_base);
  if (indices != nullptr) {
    compact_varlen_scatter_kernel<true>
      <<<grid_size, block_size, 0, stream.get()>>>(views_in,
                                                   indices,
                                                   views_out,
                                                   num_rows,
                                                   valid_bytes,
                                                   varlen_in,
                                                   varlen_out,
                                                   base,
                                                   block_offsets.data());
  } else {
    compact_varlen_scatter_kernel<false>
      <<<grid_size, block_size, 0, stream.get()>>>(views_in,
                                                   nullptr,
                                                   views_out,
                                                   num_rows,
                                                   valid_bytes,
                                                   varlen_in,
                                                   varlen_out,
                                                   base,
                                                   block_offsets.data());
  }
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

std::unique_ptr<rmm::device_buffer> compact_string_varlen(void* string_views,
                                                          SizeType num_rows,
                                                          void const* source_varlen,
                                                          void const* validity,
                                                          cuda::stream_ref stream,
                                                          rmm::device_async_resource_ref mr)
{
  if (num_rows == 0 || source_varlen == nullptr) { return nullptr; }

  rmm::device_scalar<unsigned long long> total_output_size =
    zeroed_device_scalar<unsigned long long>(stream, mr);
  rmm::device_uvector<unsigned long long> block_offsets = plan_compact_varlen(
    string_views, /*indices=*/nullptr, num_rows, validity, total_output_size.data(), stream, mr);

  std::size_t const compacted_size = static_cast<std::size_t>(total_output_size.value(stream));
  std::unique_ptr<rmm::device_buffer> output_varlen;
  if (compacted_size > 0) {
    output_varlen = std::make_unique<rmm::device_buffer>(compacted_size, stream, mr);
  }
  // The scatter runs even when no varlen as it canonicalizes every word in place, zeroing null
  // rows' words.
  scatter_compact_varlen(string_views,
                         /*indices=*/nullptr,
                         string_views,
                         num_rows,
                         validity,
                         source_varlen,
                         output_varlen ? output_varlen->data() : nullptr,
                         /*varlen_base=*/0,
                         block_offsets,
                         stream);
  return output_varlen;
}

// offsets + chars -> dbcompiler StringViews.
// High-level algorithm (two GPU passes plus a small scan):
// 1) offsets_plan_kernel computes each string length and reduces the aligned bytes needed for
//    long strings (> 6 chars) into one varlen total per thread block.
// 2) An exclusive scan over the per-block totals yields each block's base offset into the varlen
//    buffer; the trailing element receives the grand total used to size the allocation.
// 3) offsets_scatter_kernel relaunches with the same grid, so each block owns the varlen range
//    its plan-pass total reserved. Within each tile a BlockScan assigns rows their exact write
//    positions:
//    - empty strings become zero views,
//    - short strings are packed inline into the 64-bit view word,
//    - long strings copy bytes into varlen and store (length, offset) in the view word.

template <typename OffsetType>
ColumnContents convert_offsets_to_string_column(OffsetType const* d_offsets,
                                                char const* d_chars,
                                                SizeType num_rows,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  auto data = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(num_rows) * fixed_element_size(DataType::STRING), stream, mr);
  if (num_rows == 0) {
    return {DataType{DataType::STRING}, 0, Buffer{std::move(data)}, Buffer{}, nullptr, Buffer{}};
  }

  auto const grid_size =
    static_cast<int>(std::min(divide_round_up(num_rows, static_cast<SizeType>(block_size)),
                              static_cast<SizeType>(max_grid_size)));

  // Per-block varlen totals from the plan pass, scanned in place into per-block base offsets.
  // Two trailing elements follow the per-block totals and are zeroed up front. The exclusive scan
  // writes the grand total into the first. The second lies outside the scan and receives the plan
  // kernel's invalid-length flag. One copy then reads both, so the check adds no extra wait.
  rmm::device_uvector<unsigned long long> block_varlen_offsets(
    static_cast<std::size_t>(grid_size) + 2, stream, mr);
  unsigned long long* const plan_summary = block_varlen_offsets.data() + grid_size;
  DBCOMPILER_CUDA_TRY(
    cudaMemsetAsync(plan_summary, 0, 2 * sizeof(unsigned long long), stream.get()));

  offsets_plan_kernel<<<grid_size, block_size, 0, stream.get()>>>(
    d_offsets, num_rows, block_varlen_offsets.data(), plan_summary + 1);

  exclusive_sum_in_place(
    block_varlen_offsets.data(), static_cast<std::size_t>(grid_size) + 1, stream, mr);

  std::array<unsigned long long, 2> host_plan_summary{};
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_plan_summary.data(),
                                      plan_summary,
                                      sizeof(host_plan_summary),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();
  DBCOMPILER_EXPECTS(host_plan_summary[1] == 0,
                     "convert_offsets_to_string_column: a string length is negative or exceeds "
                     "the 65535 bytes a StringView holds");
  auto const varlen_bytes = static_cast<std::size_t>(host_plan_summary[0]);

  std::unique_ptr<rmm::device_buffer> varlen;
  if (varlen_bytes > 0) { varlen = std::make_unique<rmm::device_buffer>(varlen_bytes, stream, mr); }

  offsets_scatter_kernel<<<grid_size, block_size, 0, stream.get()>>>(
    d_offsets,
    d_chars,
    num_rows,
    block_varlen_offsets.data(),
    static_cast<unsigned long long*>(data->data()),
    varlen ? static_cast<char*>(varlen->data()) : nullptr);

  Buffer varlen_buffer = varlen ? Buffer{std::move(varlen)} : Buffer{};
  return {DataType{DataType::STRING},
          num_rows,
          Buffer{std::move(data)},
          std::move(varlen_buffer),
          nullptr,
          Buffer{}};
}

template ColumnContents convert_offsets_to_string_column<int32_t>(
  int32_t const*, char const*, SizeType, cuda::stream_ref, rmm::device_async_resource_ref);
template ColumnContents convert_offsets_to_string_column<int64_t>(
  int64_t const*, char const*, SizeType, cuda::stream_ref, rmm::device_async_resource_ref);

// dbcompiler StringViews -> offsets + chars.

template <typename OffsetType>
OffsetCharsBuffers convert_string_column_to_offsets(unsigned long long const* d_views,
                                                    char const* d_varlen,
                                                    SizeType num_rows,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  if (num_rows == 0) {
    return {std::make_unique<rmm::device_buffer>(sizeof(OffsetType), stream, mr),
            std::make_unique<rmm::device_buffer>(0, stream, mr),
            0};
  }

  auto const num_offsets = static_cast<std::size_t>(num_rows) + 1;
  auto offsets_buf =
    std::make_unique<rmm::device_buffer>(num_offsets * sizeof(OffsetType), stream, mr);
  auto* offsets_ptr = static_cast<OffsetType*>(offsets_buf->data());

  auto const grid_size =
    static_cast<int>(std::min(divide_round_up(num_rows, static_cast<SizeType>(block_size)),
                              static_cast<SizeType>(max_grid_size)));

  // Pass 1: compute string lengths into offsets[0..N-1].
  // Zero the sentinel at offsets[N] so the exclusive scan produces a correct total.
  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(offsets_ptr + num_rows, 0, sizeof(OffsetType), stream.get()));
  views_to_lengths_kernel<<<grid_size, block_size, 0, stream.get()>>>(
    d_views, num_rows, offsets_ptr);

  // Exclusive scan to produce cumulative offsets[0..N].
  exclusive_sum_in_place(offsets_ptr, num_offsets, stream, mr);

  // Read offsets[N] to get total chars size.
  OffsetType total_chars = 0;
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(&total_chars,
                                      offsets_ptr + num_rows,
                                      sizeof(OffsetType),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  auto chars_buf =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(total_chars), stream, mr);

  // Pass 2: scatter string chars.
  if (total_chars > 0) {
    views_to_chars_scatter_kernel<<<grid_size, block_size, 0, stream.get()>>>(
      d_views, d_varlen, num_rows, offsets_ptr, static_cast<char*>(chars_buf->data()));
  }

  return {std::move(offsets_buf), std::move(chars_buf), static_cast<std::size_t>(total_chars)};
}

template OffsetCharsBuffers convert_string_column_to_offsets<int32_t>(
  unsigned long long const*,
  char const*,
  SizeType,
  cuda::stream_ref,
  rmm::device_async_resource_ref);
template OffsetCharsBuffers convert_string_column_to_offsets<int64_t>(
  unsigned long long const*,
  char const*,
  SizeType,
  cuda::stream_ref,
  rmm::device_async_resource_ref);

}  // namespace dbcompiler
