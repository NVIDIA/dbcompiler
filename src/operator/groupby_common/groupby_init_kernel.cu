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

#include <dbcompiler/types.hpp>

#include <cstddef>

namespace dbcompiler {

extern "C" __device__ void aggregate_init(void* state);

// Shared by both the local and global groupby operators: initializing the per-slot aggregate
// state is identical for both and does not depend on the input data layout.
extern "C" __global__ void groupby_init_kernel(void* agg_states,
                                               SizeType capacity,
                                               SizeType agg_state_size)
{
  auto* states = static_cast<std::byte*>(agg_states);
  for (SizeType slot_idx = blockIdx.x * blockDim.x + threadIdx.x; slot_idx < capacity;
       slot_idx += gridDim.x * blockDim.x) {
    aggregate_init(states + static_cast<std::size_t>(slot_idx) * agg_state_size);
  }
}

}  // namespace dbcompiler
