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

#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/compression/linear_device.cuh>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/cuda_stream_view.hpp>

namespace dbcompiler::detail {

/**
 * @brief Grid-stride gather kernel: `output[row_idx] = input[indices[row_idx]]`.
 *
 * @tparam T Element type copied per row.
 *
 * @param[in]  input   Source array indexed by `indices`.
 * @param[in]  indices Gather map with `num_rows` entries.
 * @param[out] output  Destination array of `num_rows` entries.
 * @param[in]  num_rows Number of elements to gather.
 */
template <typename T>
__global__ void gather_kernel(T const* __restrict__ input,
                              SizeType const* __restrict__ indices,
                              T* __restrict__ output,
                              SizeType num_rows)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    output[row_idx] = input[indices[row_idx]];
  }
}

/**
 * @brief Launches `gather_kernel<T>` with the standard grid/block configuration.
 *
 * A no-op when `num_rows` is zero. All work is enqueued on `stream`.
 *
 * @tparam T Element type copied per row.
 *
 * @param[in]  input    Source array indexed by `indices`.
 * @param[in]  indices  Gather map with `num_rows` entries.
 * @param[out] output   Destination array of `num_rows` entries.
 * @param[in]  num_rows Number of elements to gather.
 * @param[in]  stream   CUDA stream the kernel is launched on.
 */
template <typename T>
void launch_gather(T const* input,
                   SizeType const* indices,
                   T* output,
                   SizeType num_rows,
                   rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);
  gather_kernel<T><<<grid_size, block_size, 0, stream.value()>>>(input, indices, output, num_rows);
}

/**
 * @brief Grid-stride gather kernel whose input data is FOR-bitpacked.
 *
 * `packed_data` points to the bitpacked payload. Each output row decodes the value at
 * `indices[row_idx]`.
 *
 * @tparam T Decoded element type. Must be 4 or 8 bytes wide.
 */
template <typename T>
__global__ void gather_decode_bitpacked_data_kernel(void const* __restrict__ packed_data,
                                                    long long min_val,
                                                    unsigned int bit_width,
                                                    SizeType const* __restrict__ indices,
                                                    T* __restrict__ output,
                                                    SizeType num_rows)
{
  static_assert(sizeof(T) == 4 || sizeof(T) == 8,
                "FOR-bitpack decode supports only 32-bit and 64-bit element types");
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    SizeType const index = indices[row_idx];
    if constexpr (sizeof(T) == 8) {
      output[row_idx] =
        static_cast<T>(decode_for_bitpack_i64(packed_data, min_val, bit_width, index));
    } else {
      output[row_idx] =
        static_cast<T>(decode_for_bitpack_i32(packed_data, min_val, bit_width, index));
    }
  }
}

/**
 * @brief Launches `gather_decode_bitpacked_data_kernel<T>` with one thread per row.
 */
template <typename T>
void launch_gather_decode_bitpacked_data(void const* packed_data,
                                         long long min_val,
                                         unsigned int bit_width,
                                         SizeType const* indices,
                                         T* output,
                                         SizeType num_rows,
                                         rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);
  gather_decode_bitpacked_data_kernel<T><<<grid_size, block_size, 0, stream.value()>>>(
    packed_data, min_val, bit_width, indices, output, num_rows);
}

template <typename T>
__global__ void gather_decode_linear_data_kernel(void const* __restrict__ payload,
                                                 long long slope,
                                                 long long intercept,
                                                 unsigned int bit_width,
                                                 SizeType const* __restrict__ indices,
                                                 T* __restrict__ output,
                                                 SizeType num_rows)
{
  static_assert(sizeof(T) == 4 || sizeof(T) == 8,
                "LINEAR decode supports only 32-bit and 64-bit element types");
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    SizeType const index = indices[row_idx];
    if constexpr (sizeof(T) == 8) {
      output[row_idx] =
        static_cast<T>(decode_linear_i64(payload, slope, intercept, bit_width, index, index));
    } else {
      output[row_idx] =
        static_cast<T>(decode_linear_i32(payload, slope, intercept, bit_width, index, index));
    }
  }
}

template <typename T>
void launch_gather_decode_linear_data(void const* payload,
                                      LinearMetadata const& params,
                                      SizeType const* indices,
                                      T* output,
                                      SizeType num_rows,
                                      rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);
  gather_decode_linear_data_kernel<T><<<grid_size, block_size, 0, stream.value()>>>(
    payload, params.slope, params.intercept, params.bit_width, indices, output, num_rows);
}

/**
 * @brief Grid-stride gather kernel whose indices are FOR-bitpacked.
 *
 * `bitpacked_indices` points to the bitpacked payload after the header.
 */
template <typename T>
__global__ void gather_bitpacked_indices_kernel(T const* __restrict__ input,
                                                void const* __restrict__ bitpacked_indices,
                                                long long min_val,
                                                unsigned int bit_width,
                                                T* __restrict__ output,
                                                SizeType num_rows)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    SizeType const index =
      static_cast<SizeType>(decode_for_bitpack_i32(bitpacked_indices, min_val, bit_width, row_idx));
    output[row_idx] = input[index];
  }
}

/**
 * @brief Launches `gather_bitpacked_indices_kernel<T>` with one thread per row.
 */
template <typename T>
void launch_gather_bitpacked_indices(T const* input,
                                     void const* bitpacked_indices,
                                     long long min_val,
                                     unsigned int bit_width,
                                     T* output,
                                     SizeType num_rows,
                                     rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);
  gather_bitpacked_indices_kernel<T><<<grid_size, block_size, 0, stream.value()>>>(
    input, bitpacked_indices, min_val, bit_width, output, num_rows);
}

}  // namespace dbcompiler::detail
