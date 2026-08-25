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

#include <dbcompiler/compression/for_bitpack.hpp>
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>

namespace dbcompiler {
namespace {

constexpr int encode_block_size = 256;
constexpr int decode_block_size = 128;
// Grid-stride cap: enough blocks to keep every SM fed without launching one per row on huge
// columns.
constexpr uint32_t encode_max_grid = 65535;

// Bit-packs each value's `value - min` delta into the column's packed words at bit `row *
// bit_width` (LSB-first). The region is pre-zeroed, so disjoint deltas that share a word are merged
// with atomicOr. Grid-strided over all rows; `bit_width == 0` is handled by the caller (no launch).
template <typename T>
__global__ void pack_kernel(
  uint32_t* packed, T const* values, SizeType num_rows, T min_val, uint32_t bit_width)
{
  using Unsigned = std::make_unsigned_t<T>;
  // A delta (<= bit_width bits) shifted left by <= 31 bits spans bit_in_word + bit_width bits: <=
  // 63 for the 32-bit codec (fits unsigned long long), <= 95 for the 64-bit codec (needs __int128).
  using Wide = std::conditional_t<sizeof(T) <= 4, unsigned long long, unsigned __int128>;

  std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t row_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row_idx < static_cast<std::size_t>(num_rows);
       row_idx += stride) {
    Unsigned const delta = static_cast<Unsigned>(values[row_idx]) - static_cast<Unsigned>(min_val);
    unsigned long long const bit_start = static_cast<unsigned long long>(row_idx) * bit_width;
    std::size_t const word_idx         = static_cast<std::size_t>(bit_start >> 5);
    uint32_t const bit_in_word         = static_cast<uint32_t>(bit_start & 31ull);
    Wide const shifted                 = static_cast<Wide>(delta) << bit_in_word;
    uint32_t const total_bits          = bit_in_word + bit_width;
    for (uint32_t chunk_idx = 0; chunk_idx * 32u < total_bits; ++chunk_idx) {
      uint32_t const chunk = static_cast<uint32_t>(shifted >> (32u * chunk_idx));
      if (chunk != 0u) { atomicOr(packed + word_idx + chunk_idx, chunk); }
    }
  }
}

// Reuses the point decoder used by generated reads.
template <typename T>
__global__ void decode_kernel(T* __restrict__ values,
                              void const* __restrict__ payload,
                              long long min_val,
                              unsigned int bit_width,
                              SizeType num_rows)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += static_cast<SizeType>(blockDim.x) * gridDim.x) {
    unsigned int const idx = static_cast<unsigned int>(row_idx);
    if constexpr (sizeof(T) == 8) {
      values[row_idx] = static_cast<T>(decode_for_bitpack_i64(payload, min_val, bit_width, idx));
    } else {
      values[row_idx] = static_cast<T>(decode_for_bitpack_i32(payload, min_val, bit_width, idx));
    }
  }
}

}  // namespace

template <typename T>
EncodedSequence encode_for_bitpack(T const* d_values,
                                   SizeType num_rows,
                                   rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(num_rows > 0, "encode_for_bitpack: num_rows must be positive");

  using Unsigned = std::make_unsigned_t<T>;

  // Whole-column reference and width: reduce the column min/max on the device (the results are
  // returned to the host, which sizes the blob and derives the bit width). The reduction identities
  // are the type extrema, so the result is correct for any value distribution.
  T const min_val = thrust::reduce(thrust::cuda::par_nosync.on(stream.value()),
                                   d_values,
                                   d_values + num_rows,
                                   std::numeric_limits<T>::max(),
                                   thrust::minimum<T>{});
  T const max_val = thrust::reduce(thrust::cuda::par_nosync.on(stream.value()),
                                   d_values,
                                   d_values + num_rows,
                                   std::numeric_limits<T>::lowest(),
                                   thrust::maximum<T>{});

  Unsigned const delta_range = static_cast<Unsigned>(max_val) - static_cast<Unsigned>(min_val);
  uint32_t const bit_width   = static_cast<uint32_t>(std::bit_width(delta_range));

  unsigned long long const packed_bits = static_cast<unsigned long long>(num_rows) * bit_width;
  std::size_t const packed_words       = static_cast<std::size_t>((packed_bits + 31ull) / 32ull);
  // Pad the tail by 16 B so the 64-bit unpack's 3-word read of the final value stays in bounds.
  std::size_t const total_blob_bytes = packed_words * 4 + 16;

  auto blob = std::make_unique<rmm::device_buffer>(total_blob_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(blob->data(), 0, total_blob_bytes, stream.value()));

  if (bit_width != 0u) {
    uint32_t* const packed   = static_cast<uint32_t*>(blob->data());
    uint32_t const grid_size = static_cast<uint32_t>(std::min<std::size_t>(
      divide_round_up<std::size_t>(num_rows, encode_block_size), encode_max_grid));
    pack_kernel<T><<<grid_size, encode_block_size, 0, stream.value()>>>(
      packed, d_values, num_rows, min_val, bit_width);
  }
  stream.synchronize();
  // The int32 codec stores its min sign-extended into the int64 metadata field.
  return make_leaf_sequence(
    for_bitpack_spec(),
    Buffer{std::move(blob)},
    CompressionMetadata{
      .packed = {.min_val = static_cast<long long>(min_val), .bit_width = bit_width}});
}

template EncodedSequence encode_for_bitpack<int32_t>(int32_t const*,
                                                     SizeType,
                                                     rmm::cuda_stream_view,
                                                     rmm::device_async_resource_ref);
template EncodedSequence encode_for_bitpack<int64_t>(int64_t const*,
                                                     SizeType,
                                                     rmm::cuda_stream_view,
                                                     rmm::device_async_resource_ref);

template <typename T>
Buffer decode_for_bitpack(void const* payload,
                          FixedWidthMetadata metadata,
                          SizeType num_rows,
                          rmm::cuda_stream_view stream,
                          rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(payload != nullptr, "decode_for_bitpack: payload must not be null");
  DBCOMPILER_EXPECTS(num_rows > 0, "decode_for_bitpack: num_rows must be positive");
  DBCOMPILER_EXPECTS(metadata.bit_width <= 8 * sizeof(T),
                     "decode_for_bitpack: bit_width is wider than the element type");

  auto decoded = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(num_rows) * sizeof(T), stream, mr);
  uint32_t const grid_size = static_cast<uint32_t>(std::min<std::size_t>(
    divide_round_up<std::size_t>(num_rows, decode_block_size), encode_max_grid));
  decode_kernel<T><<<grid_size, decode_block_size, 0, stream.value()>>>(
    static_cast<T*>(decoded->data()), payload, metadata.min_val, metadata.bit_width, num_rows);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  return Buffer{std::move(decoded)};
}

template Buffer decode_for_bitpack<int32_t>(
  void const*, FixedWidthMetadata, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);
template Buffer decode_for_bitpack<int64_t>(
  void const*, FixedWidthMetadata, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);
// Position-list indices, which `PositionList::decode_indices` restores through the 32-bit unpack.
template Buffer decode_for_bitpack<SizeType>(
  void const*, FixedWidthMetadata, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);

Buffer decode_for_bitpack(void const* payload,
                          FixedWidthMetadata metadata,
                          DataType type,
                          SizeType num_rows,
                          rmm::cuda_stream_view stream,
                          rmm::device_async_resource_ref mr)
{
  switch (type.type_id()) {
    case DataType::INT32:
    case DataType::DATE:
      return decode_for_bitpack<int32_t>(payload, metadata, num_rows, stream, mr);
    case DataType::INT64:
    case DataType::DECIMAL64:
      return decode_for_bitpack<int64_t>(payload, metadata, num_rows, stream, mr);
    default: throw NotImplementedError{"decode_for_bitpack: this column type is not FOR-bitpacked"};
  }
}

}  // namespace dbcompiler
