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
#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>

#include <cub/block/block_reduce.cuh>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

namespace dbcompiler {

namespace {

constexpr int block_size    = 128;
constexpr int max_grid_size = 10000;

template <typename OffsetType>
__global__ void offsets_plan_kernel(OffsetType const* offsets,
                                    SizeType num_rows,
                                    unsigned long long* total_varlen_size)
{
  using BlockReduce = cub::BlockReduce<unsigned long long, block_size>;
  __shared__ typename BlockReduce::TempStorage reduce_storage;

  unsigned long long block_total = 0;

  for (SizeType base_row_idx = blockIdx.x * blockDim.x; base_row_idx < num_rows;
       base_row_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_row_idx + threadIdx.x;

    unsigned long long contribution = 0;
    if (row_idx < num_rows) {
      OffsetType const length = offsets[row_idx + 1] - offsets[row_idx];
      if (length > short_string_inline_max_len) { contribution = align_varlen_size(length); }
    }

    unsigned long long tile_total = BlockReduce(reduce_storage).Sum(contribution);
    if (threadIdx.x == 0) { block_total += tile_total; }
    __syncthreads();
  }

  if (threadIdx.x == 0) { atomicAdd(total_varlen_size, block_total); }
}

template <typename OffsetType>
__global__ void offsets_scatter_kernel(OffsetType const* offsets,
                                       char const* chars,
                                       SizeType num_rows,
                                       unsigned long long* output_views,
                                       char* output_varlen,
                                       unsigned long long* varlen_write_pos)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    auto const char_start = static_cast<unsigned long long>(offsets[row_idx]);
    auto const length     = static_cast<unsigned short>(offsets[row_idx + 1] - offsets[row_idx]);

    if (length == 0) {
      output_views[row_idx] = 0;
    } else if (length <= short_string_inline_max_len) {
      unsigned long long word = 0;
      memcpy(reinterpret_cast<char*>(&word), &length, sizeof(unsigned short));
      memcpy(reinterpret_cast<char*>(&word) + 2, chars + char_start, length);
      output_views[row_idx] = word;
    } else {
      auto const aligned_len = align_varlen_size(length);
      // FIXME: atomicAdd on each thread would bring many atomic contentions.
      unsigned long long new_offset = atomicAdd(varlen_write_pos, aligned_len);
      // FIXME: Copy one char at a time is inefficient for long strings.
      memcpy(output_varlen + new_offset, chars + char_start, length);
      // Zero the 0-3 padding bytes so wide aligned loads over the padded tail see deterministic
      // bytes (see docs/strings.md "Varlen buffer alignment"). Use unsigned long long for the
      // loop bound: aligned_len can be 65536 for length >= 65533, which wraps to 0 if narrowed
      // to unsigned short.
      for (unsigned long long pad_idx = length; pad_idx < aligned_len; ++pad_idx) {
        output_varlen[new_offset + pad_idx] = 0;
      }
      output_views[row_idx] = make_string_view(length, new_offset);
    }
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

// offsets + chars -> dbcompiler StringViews.
// High-level algorithm (two GPU passes):
// 1) offsets_plan_kernel scans offsets, computes each string length, and sums aligned bytes
//    needed only for long strings (> 6 chars) to size the output varlen buffer.
// 2) offsets_scatter_kernel materializes output views and payload:
//    - empty strings become zero views,
//    - short strings are packed inline into the 64-bit view word,
//    - long strings reserve aligned space via atomicAdd, copy bytes into varlen, and store
//      (length, offset) in the view word.

template <typename OffsetType>
ColumnContents convert_offsets_to_string_column(OffsetType const* d_offsets,
                                                char const* d_chars,
                                                SizeType num_rows,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  auto data = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(num_rows) * fixed_element_size(DataType::STRING), stream, mr);
  if (num_rows == 0) {
    return {DataType{DataType::STRING}, 0, std::move(data), Buffer{}, nullptr, Buffer{}};
  }

  auto const grid_size =
    static_cast<int>(std::min(divide_round_up(num_rows, static_cast<SizeType>(block_size)),
                              static_cast<SizeType>(max_grid_size)));

  rmm::device_scalar<unsigned long long> total_varlen_size(0, stream, mr);

  offsets_plan_kernel<<<grid_size, block_size, 0, stream.value()>>>(
    d_offsets, num_rows, total_varlen_size.data());

  auto const varlen_bytes = static_cast<std::size_t>(total_varlen_size.value(stream));

  std::unique_ptr<rmm::device_buffer> varlen;
  if (varlen_bytes > 0) { varlen = std::make_unique<rmm::device_buffer>(varlen_bytes, stream, mr); }

  // Reuse the scalar for the second pass.
  total_varlen_size.set_value_to_zero_async(stream);

  offsets_scatter_kernel<<<grid_size, block_size, 0, stream.value()>>>(
    d_offsets,
    d_chars,
    num_rows,
    static_cast<unsigned long long*>(data->data()),
    varlen ? static_cast<char*>(varlen->data()) : nullptr,
    total_varlen_size.data());

  Buffer varlen_buffer = varlen ? Buffer{std::move(varlen)} : Buffer{};
  return {DataType{DataType::STRING},
          num_rows,
          std::move(data),
          std::move(varlen_buffer),
          nullptr,
          Buffer{}};
}

template ColumnContents convert_offsets_to_string_column<int32_t>(
  int32_t const*, char const*, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);
template ColumnContents convert_offsets_to_string_column<int64_t>(
  int64_t const*, char const*, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);

// dbcompiler StringViews -> offsets + chars.

template <typename OffsetType>
OffsetCharsBuffers convert_string_column_to_offsets(unsigned long long const* d_views,
                                                    char const* d_varlen,
                                                    SizeType num_rows,
                                                    rmm::cuda_stream_view stream,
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
  DBCOMPILER_CUDA_TRY(
    cudaMemsetAsync(offsets_ptr + num_rows, 0, sizeof(OffsetType), stream.value()));
  views_to_lengths_kernel<<<grid_size, block_size, 0, stream.value()>>>(
    d_views, num_rows, offsets_ptr);

  // Exclusive scan to produce cumulative offsets[0..N].
  thrust::exclusive_scan(thrust::cuda::par_nosync.on(stream.value()),
                         offsets_ptr,
                         offsets_ptr + num_offsets,
                         offsets_ptr);

  // Read offsets[N] to get total chars size.
  OffsetType total_chars = 0;
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(&total_chars,
                                      offsets_ptr + num_rows,
                                      sizeof(OffsetType),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value()));

  auto chars_buf =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(total_chars), stream, mr);

  // Pass 2: scatter string chars.
  if (total_chars > 0) {
    views_to_chars_scatter_kernel<<<grid_size, block_size, 0, stream.value()>>>(
      d_views, d_varlen, num_rows, offsets_ptr, static_cast<char*>(chars_buf->data()));
  }

  return {std::move(offsets_buf), std::move(chars_buf), static_cast<std::size_t>(total_chars)};
}

template OffsetCharsBuffers convert_string_column_to_offsets<int32_t>(
  unsigned long long const*,
  char const*,
  SizeType,
  rmm::cuda_stream_view,
  rmm::device_async_resource_ref);

}  // namespace dbcompiler
