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
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/random.hpp>

#include <cstdint>

namespace dbcompiler {

namespace {

constexpr int block_size      = 128;
constexpr uint64_t fnv_offset = 14695981039346656037ULL;
constexpr uint64_t fnv_prime  = 1099511628211ULL;

__global__ void generate_uniform_int32_kernel(int32_t* out,
                                              SizeType num_rows,
                                              int32_t max_value,
                                              uint64_t seed)
{
  for (SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += blockDim.x * gridDim.x) {
    uint64_t hash = fnv_offset;
    hash          = (hash ^ (static_cast<uint64_t>(row_idx) + seed)) * fnv_prime;
    hash          = (hash ^ (hash >> 33)) * fnv_prime;
    out[row_idx]  = static_cast<int32_t>(hash % static_cast<uint64_t>(max_value));
  }
}

}  // namespace

void generate_uniform_int32(
  int32_t* out, SizeType num_rows, int32_t max_value, uint64_t seed, rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  DBCOMPILER_EXPECTS(max_value > 0, "generate_uniform_int32: max_value must be positive");

  SizeType const grid_size = divide_round_up(num_rows, block_size);
  generate_uniform_int32_kernel<<<grid_size, block_size, 0, stream.value()>>>(
    out, num_rows, max_value, seed);
  DBCOMPILER_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace dbcompiler
