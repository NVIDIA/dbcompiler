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

#include <dbcompiler/compression/linear.hpp>
#include <dbcompiler/compression/linear_device.cuh>
#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace dbcompiler {
namespace {

constexpr int encode_block_size            = 256;
constexpr int decode_block_size            = 128;
constexpr uint32_t max_grid_size           = 65535;
constexpr std::int64_t slope_search_radius = 8;

bool slope_is_safe(std::int64_t slope,
                   SizeType num_rows,
                   std::int64_t column_min,
                   std::int64_t column_max)
{
  constexpr __int128 int64_min = std::numeric_limits<std::int64_t>::min();
  constexpr __int128 int64_max = std::numeric_limits<std::int64_t>::max();

  __int128 const last_reference =
    static_cast<__int128>(slope) * (static_cast<__int128>(num_rows) - 1);
  if (last_reference < int64_min || last_reference > int64_max) { return false; }
  __int128 const reference_min = std::min<__int128>(0, last_reference);
  __int128 const reference_max = std::max<__int128>(0, last_reference);
  __int128 const residual_min  = static_cast<__int128>(column_min) - reference_max;
  __int128 const residual_max  = static_cast<__int128>(column_max) - reference_min;
  return residual_min >= int64_min && residual_max <= int64_max;
}

template <typename T>
struct Residual {
  T const* values;
  long long slope;
  __device__ long long operator()(SizeType idx) const
  { return static_cast<long long>(values[idx]) - slope * static_cast<long long>(idx); }
};

struct Candidate {
  std::int64_t slope     = 0;
  std::int64_t intercept = 0;
  unsigned int bit_width = 0;
};

template <typename T>
__global__ void pack_residual_kernel(uint32_t* packed,
                                     T const* values,
                                     SizeType num_rows,
                                     long long slope,
                                     long long intercept,
                                     uint32_t bit_width)
{
  using Wide = unsigned __int128;

  std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < static_cast<std::size_t>(num_rows);
       idx += stride) {
    unsigned long long const reference =
      static_cast<unsigned long long>(slope) * static_cast<unsigned long long>(idx) +
      static_cast<unsigned long long>(intercept);
    unsigned long long const residual =
      static_cast<unsigned long long>(static_cast<long long>(values[idx])) - reference;

    unsigned long long const bit_start = static_cast<unsigned long long>(idx) * bit_width;
    std::size_t const word_idx         = static_cast<std::size_t>(bit_start >> 5);
    uint32_t const bit_in_word         = static_cast<uint32_t>(bit_start & 31ull);
    Wide const shifted                 = static_cast<Wide>(residual) << bit_in_word;
    uint32_t const total_bits          = bit_in_word + bit_width;
    for (uint32_t chunk_idx = 0; chunk_idx * 32u < total_bits; ++chunk_idx) {
      uint32_t const chunk = static_cast<uint32_t>(shifted >> (32u * chunk_idx));
      if (chunk != 0u) { atomicOr(packed + word_idx + chunk_idx, chunk); }
    }
  }
}

template <typename T>
T element_at(T const* d_values, SizeType idx, rmm::cuda_stream_view stream)
{
  T value{};
  DBCOMPILER_CUDA_TRY(
    cudaMemcpyAsync(&value, d_values + idx, sizeof(T), cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();
  return value;
}

template <typename T>
__global__ void decode_kernel(T* __restrict__ values,
                              void const* __restrict__ payload,
                              long long slope,
                              long long intercept,
                              unsigned int bit_width,
                              SizeType num_rows)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += static_cast<SizeType>(blockDim.x) * gridDim.x) {
    unsigned int const idx = static_cast<unsigned int>(row_idx);
    if constexpr (sizeof(T) == 8) {
      values[row_idx] =
        static_cast<T>(decode_linear_i64(payload, slope, intercept, bit_width, idx, idx));
    } else {
      values[row_idx] =
        static_cast<T>(decode_linear_i32(payload, slope, intercept, bit_width, idx, idx));
    }
  }
}

std::vector<std::int64_t> candidate_slopes(std::int64_t first_value,
                                           std::int64_t last_value,
                                           SizeType num_rows)
{
  std::vector<std::int64_t> slopes{0};
  if (num_rows > 1) {
    double const trend = (static_cast<double>(last_value) - static_cast<double>(first_value)) /
                         static_cast<double>(num_rows - 1);
    double const trend_limit =
      static_cast<double>(std::numeric_limits<std::int64_t>::max()) / static_cast<double>(num_rows);
    std::int64_t const trend_slope =
      static_cast<std::int64_t>(std::llround(std::clamp(trend, -trend_limit, trend_limit)));
    for (std::int64_t offset = -slope_search_radius; offset <= slope_search_radius; ++offset) {
      slopes.push_back(trend_slope + offset);
    }
  }
  std::sort(slopes.begin(), slopes.end());
  slopes.erase(std::unique(slopes.begin(), slopes.end()), slopes.end());
  return slopes;
}

}  // namespace

template <typename T>
EncodedSequence encode_linear(T const* d_values,
                              SizeType num_rows,
                              rmm::cuda_stream_view stream,
                              rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(num_rows > 0, "encode_linear: num_rows must be positive");

  T const column_min = thrust::reduce(thrust::cuda::par_nosync.on(stream.value()),
                                      d_values,
                                      d_values + num_rows,
                                      std::numeric_limits<T>::max(),
                                      thrust::minimum<T>{});
  T const column_max = thrust::reduce(thrust::cuda::par_nosync.on(stream.value()),
                                      d_values,
                                      d_values + num_rows,
                                      std::numeric_limits<T>::lowest(),
                                      thrust::maximum<T>{});

  Candidate best;
  bool found = false;
  for (std::int64_t const slope :
       candidate_slopes(static_cast<std::int64_t>(element_at(d_values, 0, stream)),
                        static_cast<std::int64_t>(element_at(d_values, num_rows - 1, stream)),
                        num_rows)) {
    if (!slope_is_safe(slope,
                       num_rows,
                       static_cast<std::int64_t>(column_min),
                       static_cast<std::int64_t>(column_max))) {
      continue;
    }
    auto const residuals =
      thrust::make_transform_iterator(thrust::make_counting_iterator(SizeType{0}),
                                      Residual<T>{d_values, static_cast<long long>(slope)});
    long long const residual_min = thrust::reduce(rmm::exec_policy(stream, mr),
                                                  residuals,
                                                  residuals + num_rows,
                                                  std::numeric_limits<long long>::max(),
                                                  thrust::minimum<long long>{});
    long long const residual_max = thrust::reduce(rmm::exec_policy(stream, mr),
                                                  residuals,
                                                  residuals + num_rows,
                                                  std::numeric_limits<long long>::lowest(),
                                                  thrust::maximum<long long>{});
    std::uint64_t const range =
      static_cast<std::uint64_t>(residual_max) - static_cast<std::uint64_t>(residual_min);
    unsigned int const bit_width = static_cast<unsigned int>(std::bit_width(range));
    if (bit_width > 8 * sizeof(T)) { continue; }
    if (found && !(bit_width < best.bit_width ||
                   (bit_width == best.bit_width && std::abs(slope) < std::abs(best.slope)))) {
      continue;
    }
    found = true;
    best  = Candidate{
      .slope = slope, .intercept = static_cast<std::int64_t>(residual_min), .bit_width = bit_width};
  }
  DBCOMPILER_EXPECTS(found, "encode_linear: no representable a*index + b line for this sequence");

  std::size_t const total_blob_bytes = linear_payload_bytes(num_rows, best.bit_width);
  auto blob = std::make_unique<rmm::device_buffer>(total_blob_bytes, stream, mr);
  // The packing kernel ORs each residual into place, so the words it touches must start at zero.
  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(blob->data(), 0, total_blob_bytes, stream.value()));

  if (best.bit_width != 0u) {
    uint32_t* const packed   = static_cast<uint32_t*>(blob->data());
    uint32_t const grid_size = static_cast<uint32_t>(std::min<std::size_t>(
      divide_round_up<std::size_t>(num_rows, encode_block_size), max_grid_size));
    pack_residual_kernel<T>
      <<<grid_size, encode_block_size, 0, stream.value()>>>(packed,
                                                            d_values,
                                                            num_rows,
                                                            static_cast<long long>(best.slope),
                                                            static_cast<long long>(best.intercept),
                                                            best.bit_width);
  }
  stream.synchronize();
  return make_leaf_sequence(
    linear_spec(),
    Buffer{std::move(blob)},
    CompressionMetadata{.linear = {.intercept = static_cast<long long>(best.intercept),
                                   .bit_width = best.bit_width,
                                   .slope     = static_cast<long long>(best.slope)}});
}

template EncodedSequence encode_linear<int32_t>(int32_t const*,
                                                SizeType,
                                                rmm::cuda_stream_view,
                                                rmm::device_async_resource_ref);
template EncodedSequence encode_linear<int64_t>(int64_t const*,
                                                SizeType,
                                                rmm::cuda_stream_view,
                                                rmm::device_async_resource_ref);

template <typename T>
Buffer decode_linear(void const* payload,
                     LinearMetadata metadata,
                     SizeType num_rows,
                     rmm::cuda_stream_view stream,
                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(payload != nullptr, "decode_linear: payload must not be null");
  DBCOMPILER_EXPECTS(num_rows > 0, "decode_linear: num_rows must be positive");
  DBCOMPILER_EXPECTS(metadata.bit_width <= 8 * sizeof(T),
                     "decode_linear: bit_width is wider than the element type");

  auto decoded = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(num_rows) * sizeof(T), stream, mr);
  uint32_t const grid_size = static_cast<uint32_t>(std::min<std::size_t>(
    divide_round_up<std::size_t>(num_rows, decode_block_size), max_grid_size));
  decode_kernel<T>
    <<<grid_size, decode_block_size, 0, stream.value()>>>(static_cast<T*>(decoded->data()),
                                                          payload,
                                                          metadata.slope,
                                                          metadata.intercept,
                                                          metadata.bit_width,
                                                          num_rows);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  return Buffer{std::move(decoded)};
}

template Buffer decode_linear<int32_t>(
  void const*, LinearMetadata, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);
template Buffer decode_linear<int64_t>(
  void const*, LinearMetadata, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);

Buffer decode_linear(void const* payload,
                     LinearMetadata metadata,
                     DataType type,
                     SizeType num_rows,
                     rmm::cuda_stream_view stream,
                     rmm::device_async_resource_ref mr)
{
  switch (type.type_id()) {
    case DataType::INT32:
    case DataType::DATE: return decode_linear<int32_t>(payload, metadata, num_rows, stream, mr);
    case DataType::INT64:
    case DataType::DECIMAL64:
      return decode_linear<int64_t>(payload, metadata, num_rows, stream, mr);
    default: throw NotImplementedError{"decode_linear: this column type is not LINEAR-encoded"};
  }
}

}  // namespace dbcompiler
