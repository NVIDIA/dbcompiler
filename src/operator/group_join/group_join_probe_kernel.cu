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

#include "../join_common/distinct_probe.cuh"
#include "../join_common/join_config.hpp"
#include "../tma_preload.cuh"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cuda/barrier>
#include <cuda/ptx>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dbcompiler {

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* probe_cols,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx);

/**
 * @brief Probes unique build keys and folds each matched probe row into its build-row state.
 */
extern "C" __global__ void group_join_probe_kernel(__grid_constant__ const ColumnLayout probe_cols,
                                                   SizeType num_probe_rows,
                                                   SizeType tile_rows,
                                                   hash_map::Slot const* slots,
                                                   SizeType capacity,
                                                   __grid_constant__ const ColumnLayout build_cols,
                                                   void* aggregate_states,
                                                   SizeType aggregate_state_size,
                                                   uint32_t const* bloom_filter,
                                                   SizeType bloom_num_words,
                                                   SizeType preload_enabled)
{
  extern __shared__ __align__(16) std::byte tile_buffer[];

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  if (preload_enabled != 0) {
    if (threadIdx.x == 0) {
      init(&bar, blockDim.x);
      cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();
  }

  auto* state_bytes        = static_cast<std::byte*>(aggregate_states);
  SizeType const num_tiles = divide_round_up(num_probe_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_probe_rows - tile_start_row);
    if (preload_enabled != 0) {
      cuda::barrier<cuda::thread_scope_block>::arrival_token token =
        stage_tile(bar, tile_buffer, probe_cols, tile_start_row, tile_num_rows);
      bar.wait(std::move(token));
    }

    for (SizeType local_idx = threadIdx.x; local_idx < tile_num_rows; local_idx += blockDim.x) {
      SizeType const global_idx = tile_start_row + local_idx;
      join_common::DistinctProbeResult const result =
        join_common::find_distinct_build_row(&probe_cols,
                                             tile_buffer,
                                             local_idx,
                                             global_idx,
                                             slots,
                                             capacity,
                                             &build_cols,
                                             bloom_filter,
                                             bloom_num_words,
                                             /*missing_build_row=*/0);
      if (result.matched) {
        std::byte* state =
          state_bytes + static_cast<std::size_t>(result.build_row_idx) * aggregate_state_size;
        aggregate_update(state, &probe_cols, tile_buffer, local_idx, global_idx);
      }
    }
    if (preload_enabled != 0) { __syncthreads(); }
  }
}

}  // namespace dbcompiler
