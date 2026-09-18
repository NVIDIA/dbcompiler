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

#include "../groupby_common/packed_table.cuh"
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

extern "C" __device__ uint32_t row_hash(ColumnLayout const* cols,
                                        void const* shared_base,
                                        SizeType local_idx,
                                        SizeType global_idx);
extern "C" __device__ uint64_t row_pack(ColumnLayout const* cols,
                                        void const* shared_base,
                                        SizeType local_idx,
                                        SizeType global_idx);

__device__ __forceinline__ int64_t find_preaggregated_group_count(void const* slot_storage,
                                                                  SizeType capacity,
                                                                  SizeType state_size,
                                                                  uint32_t hash,
                                                                  uint64_t packed_key)
{
  std::size_t const slot_size = global_groupby_internal::packed_slot_size(state_size);
  auto const* slot_bytes      = static_cast<std::byte const*>(slot_storage);

  if (packed_key == global_groupby_internal::packed_key_sentinel) {
    std::byte const* slot = slot_bytes + static_cast<std::size_t>(capacity) * slot_size;
    uint64_t const stored = reinterpret_cast<hash_map::Slot const*>(slot)->packed_key;
    return stored == global_groupby_internal::packed_key_sentinel
             ? 0
             : *reinterpret_cast<int64_t const*>(slot +
                                                 global_groupby_internal::packed_state_offset);
  }

  SizeType slot_idx    = static_cast<SizeType>(hash % capacity);
  SizeType probe_count = 0;
  while (true) {
    std::byte const* slot = slot_bytes + static_cast<std::size_t>(slot_idx) * slot_size;
    uint64_t const stored = reinterpret_cast<hash_map::Slot const*>(slot)->packed_key;
    if (stored == global_groupby_internal::packed_key_sentinel) { return 0; }
    if (stored == packed_key) {
      return *reinterpret_cast<int64_t const*>(slot + global_groupby_internal::packed_state_offset);
    }

    slot_idx = global_groupby_internal::next_slot_index(slot_idx, probe_count, capacity, slot_size);
    ++probe_count;
  }
}

/**
 * @brief Probes a packed COUNT aggregation and emits zero for missing preserved keys.
 */
extern "C" __global__ void preaggregated_group_join_probe_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  SizeType num_probe_rows,
  SizeType tile_rows,
  void const* slot_storage,
  SizeType capacity,
  SizeType state_size,
  int64_t* output_counts,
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
      uint32_t const hash       = row_hash(&probe_cols, tile_buffer, local_idx, global_idx);
      uint64_t const packed_key = row_pack(&probe_cols, tile_buffer, local_idx, global_idx);
      output_counts[global_idx] =
        find_preaggregated_group_count(slot_storage, capacity, state_size, hash, packed_key);
    }
    if (preload_enabled != 0) { __syncthreads(); }
  }
}

}  // namespace dbcompiler
