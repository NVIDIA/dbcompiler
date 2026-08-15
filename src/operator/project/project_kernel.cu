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

#include <cstddef>
#include <utility>

namespace dbcompiler {

/// Query-specific row evaluator linked into this precompiled traversal kernel.
extern "C" __device__ void project_row(ColumnLayout const* columns,
                                       void const* shared_base,
                                       SizeType local_idx,
                                       SizeType global_idx,
                                       void* const* output_columns);

extern "C" __global__ void project_kernel(__grid_constant__ ColumnLayout const columns,
                                          SizeType num_rows,
                                          SizeType tile_rows,
                                          void* const* output_columns,
                                          SizeType preload_enabled)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  if (preload_enabled) {
    if (threadIdx.x == 0) {
      init(&bar, blockDim.x);
      cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();
  }

  SizeType const num_tiles = divide_round_up(num_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);
    if (preload_enabled) {
      cuda::barrier<cuda::thread_scope_block>::arrival_token token =
        stage_tile(bar, tile_buffer, columns, tile_start_row, tile_num_rows);
      bar.wait(std::move(token));
    }

    for (SizeType local_idx = threadIdx.x; local_idx < tile_num_rows; local_idx += blockDim.x) {
      SizeType const global_idx = tile_start_row + local_idx;
      project_row(&columns, tile_buffer, local_idx, global_idx, output_columns);
    }
    __syncthreads();
  }
}

}  // namespace dbcompiler
