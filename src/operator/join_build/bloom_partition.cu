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

#include "bloom_partition.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_radix_sort.cuh>

#include <cstddef>

namespace dbcompiler {
namespace {

__global__ void bloom_insert_hashes_kernel(uint32_t const* hashes,
                                           SizeType num_rows,
                                           uint32_t* bloom_filter,
                                           SizeType num_words)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += gridDim.x * blockDim.x) {
    bloom_filter_insert(bloom_filter, num_words, hashes[row_idx]);
  }
}

}  // namespace

void build_partitioned_bloom_filter(uint32_t const* hashes,
                                    SizeType num_rows,
                                    uint32_t* bloom_filter,
                                    SizeType num_words,
                                    cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr)
{
  if (num_rows == 0) { return; }
  DBCOMPILER_EXPECTS(num_words > 0, "Bloom filter must contain at least one word");
  rmm::device_uvector<uint32_t> sorted_hashes(num_rows, stream, mr);
  std::size_t temp_bytes = 0;
  // Group hashes by their high eight bits before the random atomic insertions.
  DBCOMPILER_CUDA_TRY(cub::DeviceRadixSort::SortKeys(
    nullptr, temp_bytes, hashes, sorted_hashes.data(), num_rows, 24, 32, stream.get()));
  rmm::device_buffer temporary(temp_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cub::DeviceRadixSort::SortKeys(
    temporary.data(), temp_bytes, hashes, sorted_hashes.data(), num_rows, 24, 32, stream.get()));

  SizeType constexpr block_size = 256;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);
  bloom_insert_hashes_kernel<<<grid_size, block_size, 0, stream.get()>>>(
    sorted_hashes.data(), num_rows, bloom_filter, num_words);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

}  // namespace dbcompiler
