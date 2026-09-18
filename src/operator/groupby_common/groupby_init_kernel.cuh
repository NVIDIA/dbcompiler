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

#include "packed_table.cuh"

#include <dbcompiler/types.hpp>

#include <cstddef>
#include <cstdint>

namespace dbcompiler {

extern "C" __device__ void aggregate_init(void* state);

// Shared by both the local and global groupby operators: initializing each slot's aggregate state
// is identical for both and does not depend on the input data layout.
extern "C" __global__ void groupby_init_kernel(void* slot_storage,
                                               SizeType capacity,
                                               SizeType agg_state_size)
{
  std::size_t slot_stride;
#if KV_TOGETHER
  slot_stride = global_groupby_internal::packed_slot_size(agg_state_size);
#else
  slot_stride = agg_state_size;
#endif

  auto* slot_bytes              = static_cast<std::byte*>(slot_storage);
  std::size_t const grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t slot_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       slot_idx < capacity;
       slot_idx += grid_stride) {
    std::byte* slot_base = slot_bytes + slot_idx * slot_stride;
#if KV_TOGETHER
    *reinterpret_cast<uint64_t*>(slot_base) = global_groupby_internal::packed_key_sentinel;
    aggregate_init(slot_base + global_groupby_internal::packed_state_offset);
#else
    aggregate_init(slot_base);
#endif
  }
}

}  // namespace dbcompiler
