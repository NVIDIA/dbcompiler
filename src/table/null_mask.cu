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
#include <dbcompiler/table/null_mask.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <thrust/count.h>
#include <thrust/execution_policy.h>

namespace dbcompiler {
namespace {

constexpr int block_size      = 128;
constexpr uint32_t word_width = 32;

__global__ void pack_validity_kernel(int8_t const* __restrict__ validity,
                                     uint32_t* __restrict__ bitmask,
                                     uint32_t num_rows)
{
  for (auto word_idx = blockIdx.x * blockDim.x + threadIdx.x;; word_idx += blockDim.x * gridDim.x) {
    auto const row_base = word_idx * word_width;
    if (row_base >= num_rows) { break; }

    uint32_t word        = 0;
    auto const row_limit = min(row_base + word_width, num_rows);
    for (auto row_idx = row_base; row_idx < row_limit; ++row_idx) {
      if (validity[row_idx] != 0) { word |= (1u << (row_idx - row_base)); }
    }
    bitmask[word_idx] = word;
  }
}

__global__ void unpack_bitmask_kernel(uint32_t const* __restrict__ bitmask,
                                      int8_t* __restrict__ validity,
                                      uint32_t num_rows)
{
  for (auto row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    auto const word_idx = row_idx / word_width;
    auto const bit_idx  = row_idx % word_width;
    validity[row_idx]   = static_cast<int8_t>((bitmask[word_idx] >> bit_idx) & 1u);
  }
}

template <typename T>
__global__ void fill_sentinel_kernel(T* __restrict__ data,
                                     int8_t const* __restrict__ validity,
                                     T sentinel,
                                     uint32_t num_rows)
{
  for (auto row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    if (validity[row_idx] == 0) { data[row_idx] = sentinel; }
  }
}

}  // namespace

std::unique_ptr<rmm::device_buffer> pack_validity_to_bitmask(void const* d_validity,
                                                             SizeType num_rows,
                                                             rmm::cuda_stream_view stream,
                                                             rmm::mr::device_memory_resource* mr)
{
  auto const num_words    = divide_round_up(num_rows, word_width);
  auto const bitmask_size = static_cast<std::size_t>(num_words) * sizeof(uint32_t);

  auto d_bitmask = std::make_unique<rmm::device_buffer>(bitmask_size, stream, mr);
  if (num_rows == 0) { return d_bitmask; }

  auto const grid_size = static_cast<int>(divide_round_up(num_words, block_size));
  pack_validity_kernel<<<grid_size, block_size, 0, stream.value()>>>(
    static_cast<int8_t const*>(d_validity), static_cast<uint32_t*>(d_bitmask->data()), num_rows);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  return d_bitmask;
}

std::unique_ptr<rmm::device_buffer> unpack_bitmask_to_validity(void const* d_bitmask,
                                                               SizeType num_rows,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::mr::device_memory_resource* mr)
{
  auto d_validity =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows), stream, mr);
  if (num_rows == 0) { return d_validity; }

  auto const grid_size = static_cast<int>(divide_round_up(num_rows, block_size));
  unpack_bitmask_kernel<<<grid_size, block_size, 0, stream.value()>>>(
    static_cast<uint32_t const*>(d_bitmask), static_cast<int8_t*>(d_validity->data()), num_rows);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  return d_validity;
}

SizeType count_nulls(void const* d_validity, SizeType num_rows, rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return 0; }
  auto const* validity = static_cast<int8_t const*>(d_validity);
  auto null_count =
    thrust::count(thrust::cuda::par.on(stream.value()), validity, validity + num_rows, int8_t{0});
  return static_cast<SizeType>(null_count);
}

void fill_sentinels(void* d_data,
                    void const* d_validity,
                    SizeType num_rows,
                    DataType::TypeId type_id,
                    rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  auto const grid_size = static_cast<int>(divide_round_up(num_rows, block_size));
  auto const* validity = static_cast<int8_t const*>(d_validity);

  switch (type_id) {
    case DataType::BOOL: {
      fill_sentinel_kernel<<<grid_size, block_size, 0, stream.value()>>>(
        static_cast<uint8_t*>(d_data), validity, bool_null_sentinel, num_rows);
      break;
    }
    case DataType::INT32:
    case DataType::DATE: {
      fill_sentinel_kernel<<<grid_size, block_size, 0, stream.value()>>>(
        static_cast<int32_t*>(d_data), validity, int32_null_sentinel, num_rows);
      break;
    }
    case DataType::INT64:
    case DataType::DECIMAL64: {
      fill_sentinel_kernel<<<grid_size, block_size, 0, stream.value()>>>(
        static_cast<int64_t*>(d_data), validity, int64_null_sentinel, num_rows);
      break;
    }
    case DataType::FLOAT32: {
      fill_sentinel_kernel<<<grid_size, block_size, 0, stream.value()>>>(
        static_cast<float*>(d_data), validity, float32_null_sentinel, num_rows);
      break;
    }
    case DataType::FLOAT64: {
      fill_sentinel_kernel<<<grid_size, block_size, 0, stream.value()>>>(
        static_cast<double*>(d_data), validity, float64_null_sentinel, num_rows);
      break;
    }
    case DataType::STRING: {
      fill_sentinel_kernel<<<grid_size, block_size, 0, stream.value()>>>(
        static_cast<uint64_t*>(d_data), validity, uint64_t{0}, num_rows);
      break;
    }
  }
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

}  // namespace dbcompiler
