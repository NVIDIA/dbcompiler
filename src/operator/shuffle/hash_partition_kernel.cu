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

#include "../tma_preload.cuh"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda/barrier>
#include <cuda/ptx>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dbcompiler {

extern "C" __device__ uint32_t row_hash(ColumnLayout const* cols,
                                        void const* shared_base,
                                        SizeType local_idx,
                                        SizeType global_idx);

extern "C" __global__ void hash_partition_kernel(__grid_constant__ const ColumnLayout columns,
                                                 SizeType num_rows,
                                                 SizeType tile_rows,
                                                 SizeType num_partitions,
                                                 SizeType* partition_ids,
                                                 SizeType* row_indices)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
  if (threadIdx.x == 0) {
    init(&barrier, blockDim.x);
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }
  __syncthreads();

  SizeType const num_tiles = divide_round_up(num_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);
    cuda::barrier<cuda::thread_scope_block>::arrival_token token =
      stage_tile(barrier, tile_buffer, columns, tile_start_row, tile_num_rows);
    barrier.wait(std::move(token));

    for (SizeType local_row = threadIdx.x; local_row < tile_num_rows; local_row += blockDim.x) {
      SizeType const global_row = tile_start_row + local_row;
      uint32_t const hash       = row_hash(&columns, tile_buffer, local_row, global_row);
      partition_ids[global_row] = static_cast<SizeType>(hash % num_partitions);
      row_indices[global_row]   = global_row;
    }
    __syncthreads();
  }
}

}  // namespace dbcompiler
