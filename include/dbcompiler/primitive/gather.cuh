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

#pragma once

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/compression/for_bitpack_decode.hpp>
#include <dbcompiler/compression/linear_decode.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/cuda_stream_view.hpp>

namespace dbcompiler::detail {

template <typename T>
struct PlainValueReader {
  T const* values;

  __device__ T operator()(SizeType row_idx) const { return values[row_idx]; }
};

template <typename T>
struct ForBitpackValueReader {
  void const* payload;
  FixedWidthMetadata metadata;

  __device__ T operator()(SizeType row_idx) const
  {
    if constexpr (sizeof(T) == 8) {
      return static_cast<T>(
        decode_for_bitpack_i64(payload, metadata.min_val, metadata.bit_width, row_idx));
    } else {
      return static_cast<T>(
        decode_for_bitpack_i32(payload, metadata.min_val, metadata.bit_width, row_idx));
    }
  }
};

template <typename T>
struct LinearValueReader {
  void const* payload;
  LinearMetadata metadata;

  __device__ T operator()(SizeType row_idx) const
  {
    if constexpr (sizeof(T) == 8) {
      return static_cast<T>(decode_linear_i64(
        payload, metadata.slope, metadata.intercept, metadata.bit_width, row_idx, row_idx));
    } else {
      return static_cast<T>(decode_linear_i32(
        payload, metadata.slope, metadata.intercept, metadata.bit_width, row_idx, row_idx));
    }
  }
};

/// Reads one value with device-side dispatch for a random-access codec.
/// Supports plain, FOR_BITPACK, and LINEAR. One-byte values must be plain.
/// Unsupported codecs for wider values trap on the device.
template <typename Value>
struct EncodedValueReader {
  void const* data;
  CodecKind kind;
  CompressionMetadata metadata;

  __device__ Value operator()(SizeType row_idx) const
  {
    if constexpr (sizeof(Value) == 1) {
      return PlainValueReader<Value>{static_cast<Value const*>(data)}(row_idx);
    } else {
      switch (kind) {
        case CodecKind::plain:
          return PlainValueReader<Value>{static_cast<Value const*>(data)}(row_idx);
        case CodecKind::for_bitpack:
          return ForBitpackValueReader<Value>{data, metadata.packed}(row_idx);
        case CodecKind::linear: return LinearValueReader<Value>{data, metadata.linear}(row_idx);
        default: __trap(); return Value{};
      }
    }
  }
};

struct PlainPositionReader {
  SizeType const* indices;

  __device__ SizeType operator()(SizeType row_idx) const { return indices[row_idx]; }
};

struct ForBitpackPositionReader {
  void const* payload;
  FixedWidthMetadata metadata;

  __device__ SizeType operator()(SizeType row_idx) const
  {
    return static_cast<SizeType>(
      decode_for_bitpack_i32(payload, metadata.min_val, metadata.bit_width, row_idx));
  }
};

struct LinearPositionReader {
  void const* payload;
  LinearMetadata metadata;

  __device__ SizeType operator()(SizeType row_idx) const
  {
    return static_cast<SizeType>(decode_linear_i32(
      payload, metadata.slope, metadata.intercept, metadata.bit_width, row_idx, row_idx));
  }
};

template <typename T, typename ValueReader, typename PositionReader>
__global__ void gather_kernel(ValueReader values,
                              PositionReader positions,
                              T* __restrict__ output,
                              SizeType num_rows)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    output[row_idx] = values(positions(row_idx));
  }
}

template <typename T, typename ValueReader, typename PositionReader>
void launch_gather(ValueReader values,
                   PositionReader positions,
                   T* output,
                   SizeType num_rows,
                   rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);
  gather_kernel<T>
    <<<grid_size, block_size, 0, stream.value()>>>(values, positions, output, num_rows);
}

}  // namespace dbcompiler::detail
