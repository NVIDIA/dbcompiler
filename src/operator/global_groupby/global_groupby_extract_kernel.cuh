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

// TODO: This file looks almost identical to local_groupby_extract_kernel.cu. Could we refactor?

#include "global_groupby_config.hpp"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cub/block/block_scan.cuh>

#include <cstddef>
#include <cstdint>

namespace dbcompiler {

// The representative row is always read from global memory `input_cols` at `input_global_idx`.
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             SizeType input_global_idx,
                                             void const* state,
                                             void* const* output_cols,
                                             SizeType output_row_idx,
                                             uint16_t chunk_idx);
#if KV_TOGETHER
extern "C" __device__ void row_unpack(uint64_t packed_key,
                                      void* const* output_cols,
                                      SizeType output_row_idx);
#endif

extern "C" __global__ void global_groupby_extract_kernel(hash_map::Slot const* slots,
                                                         SizeType capacity,
                                                         void const* slot_storage,
                                                         SizeType agg_state_size,
                                                         ColumnLayout const* chunk_layouts,
                                                         void* const* output_cols,
                                                         SizeType* output_count)
{
  using BlockScan = cub::BlockScan<SizeType, global_groupby_internal::block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ SizeType block_offset;

  auto const* slot_bytes = static_cast<std::byte const*>(slot_storage);
#if KV_TOGETHER
  constexpr uint64_t packed_key_sentinel = 0xFFFF'FFFF'FFFF'FFFFull;
  SizeType const slot_storage_capacity   = capacity + 1;
#else
  SizeType const slot_storage_capacity = capacity;
#endif

  std::size_t const grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t base_slot_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x;
       base_slot_idx < slot_storage_capacity;
       base_slot_idx += grid_stride) {
    std::size_t const slot_idx = base_slot_idx + threadIdx.x;

    bool is_occupied = false;
    hash_map::Slot slot{};
    if (slot_idx < slot_storage_capacity) {
#if KV_TOGETHER
      std::size_t const slot_stride =
        sizeof(hash_map::Slot) + align_up(agg_state_size, sizeof(hash_map::Slot));
      slot        = *reinterpret_cast<hash_map::Slot const*>(slot_bytes + slot_stride * slot_idx);
      is_occupied = slot.packed_key != packed_key_sentinel;
#else
      slot        = slots[slot_idx];
      is_occupied = (slot.row_idx != hash_map::empty_slot.row_idx);
#endif
    }

    SizeType thread_prefix;
    SizeType block_aggregate;
    BlockScan(scan_storage)
      .ExclusiveSum(static_cast<SizeType>(is_occupied), thread_prefix, block_aggregate);

    if (threadIdx.x == 0) { block_offset = atomicAdd(output_count, block_aggregate); }
    __syncthreads();

    if (is_occupied) {
      SizeType const output_row_idx = block_offset + thread_prefix;

#if KV_TOGETHER
      std::size_t const slot_stride =
        sizeof(hash_map::Slot) + align_up(agg_state_size, sizeof(hash_map::Slot));
      void const* state = slot_bytes + slot_idx * slot_stride + sizeof(hash_map::Slot);

      uint64_t const packed_key = slot_idx == capacity ? packed_key_sentinel : slot.packed_key;
      row_unpack(packed_key, output_cols, output_row_idx);
      aggregate_extract(nullptr, 0u, state, output_cols, output_row_idx, 0u);
#else
      void const* state = slot_bytes + static_cast<std::size_t>(slot_idx) * agg_state_size;
      aggregate_extract(&chunk_layouts[slot.chunk_idx],
                        slot.row_idx,
                        state,
                        output_cols,
                        output_row_idx,
                        slot.chunk_idx);
#endif
    }

    __syncthreads();
  }
}

}  // namespace dbcompiler
