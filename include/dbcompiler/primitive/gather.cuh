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

}  // namespace dbcompiler::detail
