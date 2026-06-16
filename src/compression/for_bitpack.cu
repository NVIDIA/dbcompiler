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
#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace dbcompiler {
namespace {

constexpr int encode_block_size = 256;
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

}  // namespace

template <typename T>
std::unique_ptr<rmm::device_buffer> encode_for_bitpack(T const* d_values,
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
  std::size_t const total_blob_bytes = for_bitpack_packed_byte_offset + packed_words * 4 + 16;

  auto blob = std::make_unique<rmm::device_buffer>(total_blob_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(blob->data(), 0, total_blob_bytes, stream.value()));

  // Build the 16 B header on the host and copy it in: uint32 num_rows, uint32 bit_width, int64 min
  // (the int32 codec stores its min sign-extended into the int64 field).
  std::array<unsigned char, for_bitpack_header_bytes> header{};
  uint32_t const num_rows_u32 = static_cast<uint32_t>(num_rows);
  int64_t const min_i64       = static_cast<int64_t>(min_val);
  std::memcpy(header.data(), &num_rows_u32, sizeof(uint32_t));
  std::memcpy(header.data() + for_bitpack_bit_width_offset, &bit_width, sizeof(uint32_t));
  std::memcpy(header.data() + for_bitpack_min_val_offset, &min_i64, sizeof(int64_t));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    blob->data(), header.data(), header.size(), cudaMemcpyHostToDevice, stream.value()));

  if (bit_width != 0u) {
    uint32_t* const packed = reinterpret_cast<uint32_t*>(static_cast<unsigned char*>(blob->data()) +
                                                         for_bitpack_packed_byte_offset);
    uint32_t const grid_size = static_cast<uint32_t>(std::min<std::size_t>(
      divide_round_up<std::size_t>(num_rows, encode_block_size), encode_max_grid));
    pack_kernel<T><<<grid_size, encode_block_size, 0, stream.value()>>>(
      packed, d_values, num_rows, min_val, bit_width);
  }
  stream.synchronize();
  return blob;
}

template std::unique_ptr<rmm::device_buffer> encode_for_bitpack<int32_t>(
  int32_t const*, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);
template std::unique_ptr<rmm::device_buffer> encode_for_bitpack<int64_t>(
  int64_t const*, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);

}  // namespace dbcompiler
