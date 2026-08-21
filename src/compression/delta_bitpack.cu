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

#include <dbcompiler/compression/delta_bitpack.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>

#include <cub/device/device_scan.cuh>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

namespace dbcompiler {
namespace {

constexpr int encode_block_size = 256;
// Blocks grid-stride over any tiles beyond this launch-size cap.
constexpr uint32_t encode_max_grid = 65535;

// A full-width field may start 31 bits into a word, so shifting it requires a type wider than `T`.
template <typename T>
using DeltaWindow = std::conditional_t<sizeof(T) <= 4, unsigned long long, unsigned __int128>;

/// Returns the number of significant bits in `value`, or zero when `value` is zero.
__device__ inline unsigned int magnitude_bits(unsigned long long value)
{ return value == 0ull ? 0u : static_cast<unsigned int>(64 - __clzll(value)); }

/// Returns the low `width` bits of `value`.
template <typename Unsigned>
__device__ inline Unsigned low_bits(Unsigned value, unsigned int width)
{
  if (width >= 8 * sizeof(Unsigned)) { return value; }
  return static_cast<Unsigned>(value & static_cast<Unsigned>((Unsigned{1} << width) - Unsigned{1}));
}

/// Computes a delta without signed overflow.
template <typename T>
__device__ inline std::make_unsigned_t<T> adjacent_delta(T previous, T current)
{
  using Unsigned = std::make_unsigned_t<T>;
  return static_cast<Unsigned>(static_cast<Unsigned>(current) - static_cast<Unsigned>(previous));
}

// Returns the minimum field width for one delta. Signed deltas use their shortest two's-complement
// representation; unsigned deltas use their significant-bit count.
template <typename T>
struct DeltaFieldWidth {
  T const* values;

  __device__ unsigned int operator()(SizeType delta_idx) const
  {
    using Unsigned       = std::make_unsigned_t<T>;
    Unsigned const delta = adjacent_delta(values[delta_idx], values[delta_idx + 1]);
    if (delta == Unsigned{0}) { return 0u; }
    if constexpr (std::is_signed_v<T>) {
      T const signed_delta     = static_cast<T>(delta);
      Unsigned const magnitude = signed_delta < 0 ? static_cast<Unsigned>(~signed_delta) : delta;
      return magnitude_bits(magnitude) + 1u;
    } else {
      return magnitude_bits(delta);
    }
  }
};

// Each block packs a tile into shared memory. Fields that share a staged word are merged with
// atomic OR; complete words are then written to global memory. A 256-field tile is word-aligned for
// every field width, so no global word is shared by two tiles. Blocks grid-stride over tiles;
// zero-width input does not launch this kernel.
//
// Field `i` begins at bit `i * bit_width` in the LSB-first payload.
template <typename T>
__global__ void pack_kernel(uint32_t* packed,
                            T const* values,
                            SizeType num_deltas,
                            unsigned int bit_width)
{
  using Wide = DeltaWindow<T>;
  static_assert(encode_block_size % 32 == 0,
                "a tile must cover a whole number of payload words at every field width");

  constexpr unsigned int max_staged_words = encode_block_size * 8 * sizeof(T) / 32;
  __shared__ uint32_t staged[max_staged_words];

  std::size_t const tile_stride = static_cast<std::size_t>(gridDim.x) * encode_block_size;
  for (std::size_t tile_start = static_cast<std::size_t>(blockIdx.x) * encode_block_size;
       tile_start < static_cast<std::size_t>(num_deltas);
       tile_start += tile_stride) {
    std::size_t const tile_end         = tile_start + encode_block_size < num_deltas
                                           ? tile_start + encode_block_size
                                           : static_cast<std::size_t>(num_deltas);
    unsigned long long const first_bit = static_cast<unsigned long long>(tile_start) * bit_width;
    std::size_t const first_word       = static_cast<std::size_t>(first_bit >> 5);
    unsigned int const num_words =
      divide_round_up(static_cast<unsigned int>(tile_end - tile_start) * bit_width, 32u);

    for (unsigned int word_idx = threadIdx.x; word_idx < num_words; word_idx += encode_block_size) {
      staged[word_idx] = 0u;
    }
    __syncthreads();

    std::size_t const delta_idx = tile_start + threadIdx.x;
    if (delta_idx < static_cast<std::size_t>(num_deltas)) {
      // Mask sign-extended deltas before shifting so they cannot overwrite adjacent fields.
      auto const field =
        low_bits(adjacent_delta(values[delta_idx], values[delta_idx + 1]), bit_width);
      unsigned int const local_bit = static_cast<unsigned int>(
        static_cast<unsigned long long>(delta_idx) * bit_width - first_bit);
      unsigned int const word_idx    = local_bit >> 5;
      unsigned int const bit_in_word = local_bit & 31u;
      Wide const shifted             = static_cast<Wide>(field) << bit_in_word;
      unsigned int const total_bits  = bit_in_word + bit_width;
      for (unsigned int chunk_idx = 0; chunk_idx * 32u < total_bits; ++chunk_idx) {
        uint32_t const chunk = static_cast<uint32_t>(shifted >> (32u * chunk_idx));
        if (chunk != 0u) { atomicOr(staged + word_idx + chunk_idx, chunk); }
      }
    }
    __syncthreads();

    for (unsigned int word_idx = threadIdx.x; word_idx < num_words; word_idx += encode_block_size) {
      packed[first_word + word_idx] = staged[word_idx];
    }
    // Do not clear shared memory for the next tile until every store above has read it.
    __syncthreads();
  }
}

// Presents `[base, delta...]` directly to the prefix sum, avoiding an intermediate unpacked
// buffer. Each delta is extracted from a fixed-size window; the tail pad makes the final over-read
// safe.
template <typename T>
struct DeltaElement {
  using Unsigned = std::make_unsigned_t<T>;

  uint32_t const* packed;
  Unsigned base;
  unsigned int bit_width;

  __device__ Unsigned operator()(SizeType idx) const
  {
    if (idx == 0) { return base; }
    using Wide = DeltaWindow<T>;

    unsigned long long const bit_start = static_cast<unsigned long long>(idx - 1) * bit_width;
    std::size_t const word_idx         = static_cast<std::size_t>(bit_start >> 5);
    unsigned int const bit_in_word     = static_cast<unsigned int>(bit_start & 31ull);
    Wide window                        = 0;
    for (unsigned int chunk_idx = 0; chunk_idx < sizeof(Wide) / 4; ++chunk_idx) {
      window |= static_cast<Wide>(packed[word_idx + chunk_idx]) << (32u * chunk_idx);
    }
    Unsigned const field = low_bits(static_cast<Unsigned>(window >> bit_in_word), bit_width);
    if constexpr (std::is_signed_v<T>) {
      // Sign-extend a partial-width two's-complement field.
      if (bit_width != 0 && bit_width < 8 * sizeof(Unsigned)) {
        Unsigned const sign_bit = static_cast<Unsigned>(Unsigned{1} << (bit_width - 1));
        return static_cast<Unsigned>((field ^ sign_bit) - sign_bit);
      }
    }
    return field;
  }
};

}  // namespace

template <typename T>
EncodedSequence encode_delta_bitpack(T const* d_values,
                                     SizeType count,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(count > 0, "encode_delta_bitpack: count must be positive");

  using Unsigned = std::make_unsigned_t<T>;

  // The payload uses the widest minimum field width. Constant and single-element sequences reduce
  // to zero.
  SizeType const num_deltas = count - 1;
  unsigned int const bit_width =
    thrust::transform_reduce(thrust::cuda::par_nosync.on(stream.value()),
                             thrust::counting_iterator<SizeType>{0},
                             thrust::counting_iterator<SizeType>{num_deltas},
                             DeltaFieldWidth<T>{d_values},
                             0u,
                             thrust::maximum<unsigned int>{});

  // Enqueue the base transfer before packing; the final synchronization completes both operations.
  T base = 0;
  DBCOMPILER_CUDA_TRY(
    cudaMemcpyAsync(&base, d_values, sizeof(T), cudaMemcpyDeviceToHost, stream.value()));

  std::size_t const payload_bytes = delta_bitpack_payload_bytes(count, bit_width);
  auto payload                    = std::make_unique<rmm::device_buffer>(payload_bytes, stream, mr);

  // The kernel writes every packed word, including unused bits in the last one. Only the decoder's
  // over-read pad needs clearing; for a zero-width payload, this is the entire allocation.
  std::size_t const packed_bytes = payload_bytes - delta_bitpack_tail_pad;
  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(static_cast<std::byte*>(payload->data()) + packed_bytes,
                                      0,
                                      delta_bitpack_tail_pad,
                                      stream.value()));

  if (bit_width != 0u) {
    uint32_t const grid_size = static_cast<uint32_t>(std::min<std::size_t>(
      divide_round_up<std::size_t>(num_deltas, encode_block_size), encode_max_grid));
    pack_kernel<T><<<grid_size, encode_block_size, 0, stream.value()>>>(
      static_cast<uint32_t*>(payload->data()), d_values, num_deltas, bit_width);
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
  }
  stream.synchronize();

  return make_leaf_sequence(
    delta_bitpack_spec(),
    Buffer{std::move(payload)},
    CompressionMetadata{.delta_bitpack = {.base_value_bits = static_cast<unsigned long long>(
                                            static_cast<Unsigned>(base)),
                                          .bit_width  = bit_width,
                                          .num_values = static_cast<unsigned int>(count)}});
}

template EncodedSequence encode_delta_bitpack<int32_t>(int32_t const*,
                                                       SizeType,
                                                       rmm::cuda_stream_view,
                                                       rmm::device_async_resource_ref);
template EncodedSequence encode_delta_bitpack<int64_t>(int64_t const*,
                                                       SizeType,
                                                       rmm::cuda_stream_view,
                                                       rmm::device_async_resource_ref);
template EncodedSequence encode_delta_bitpack<SizeType>(SizeType const*,
                                                        SizeType,
                                                        rmm::cuda_stream_view,
                                                        rmm::device_async_resource_ref);

template <typename T>
Buffer decode_delta_bitpack(void const* payload,
                            DeltaBitpackMetadata metadata,
                            SizeType count,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(payload != nullptr, "decode_delta_bitpack: payload must not be null");
  DBCOMPILER_EXPECTS(count > 0, "decode_delta_bitpack: count must be positive");
  DBCOMPILER_EXPECTS(metadata.bit_width <= 8 * sizeof(T),
                     "decode_delta_bitpack: bit_width is wider than the element type");

  using Unsigned = std::make_unsigned_t<T>;

  // An unsigned inclusive sum of `[base, delta...]` reconstructs the original bit patterns without
  // signed overflow.
  auto const elements =
    thrust::make_transform_iterator(thrust::counting_iterator<SizeType>{0},
                                    DeltaElement<T>{static_cast<uint32_t const*>(payload),
                                                    static_cast<Unsigned>(metadata.base_value_bits),
                                                    metadata.bit_width});

  auto decoded = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(count) * sizeof(T) + delta_bitpack_tail_pad, stream, mr);
  auto* const out = static_cast<Unsigned*>(decoded->data());

  // Query CUB's temporary-storage size, then run the scan.
  std::size_t temp_bytes = 0;
  DBCOMPILER_CUDA_TRY(
    cub::DeviceScan::InclusiveSum(nullptr, temp_bytes, elements, out, count, stream.value()));
  rmm::device_buffer temp(temp_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(
    cub::DeviceScan::InclusiveSum(temp.data(), temp_bytes, elements, out, count, stream.value()));

  return Buffer{std::move(decoded)};
}

template Buffer decode_delta_bitpack<int32_t>(void const*,
                                              DeltaBitpackMetadata,
                                              SizeType,
                                              rmm::cuda_stream_view,
                                              rmm::device_async_resource_ref);
template Buffer decode_delta_bitpack<int64_t>(void const*,
                                              DeltaBitpackMetadata,
                                              SizeType,
                                              rmm::cuda_stream_view,
                                              rmm::device_async_resource_ref);
template Buffer decode_delta_bitpack<SizeType>(void const*,
                                               DeltaBitpackMetadata,
                                               SizeType,
                                               rmm::cuda_stream_view,
                                               rmm::device_async_resource_ref);

Buffer decode_delta_bitpack(void const* payload,
                            DeltaBitpackMetadata metadata,
                            DataType type,
                            SizeType count,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr)
{
  switch (type.type_id()) {
    case DataType::INT32:
    case DataType::DATE: return decode_delta_bitpack<int32_t>(payload, metadata, count, stream, mr);
    case DataType::INT64:
    case DataType::DECIMAL64:
      return decode_delta_bitpack<int64_t>(payload, metadata, count, stream, mr);
    default:
      throw NotImplementedError{"decode_delta_bitpack: this column type is not delta-bitpacked"};
  }
}

}  // namespace dbcompiler
