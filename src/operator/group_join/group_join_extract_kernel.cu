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

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <cstddef>
#include <cstdint>

namespace dbcompiler {

extern "C" __device__ void aggregate_extract(ColumnLayout const* build_cols,
                                             SizeType build_row_idx,
                                             void const* state,
                                             void* const* output_cols,
                                             SizeType output_row_idx,
                                             uint16_t chunk_idx);

/**
 * @brief Emits one grouped result for every row of the preserved build table.
 */
extern "C" __global__ void group_join_extract_kernel(__grid_constant__ const ColumnLayout
                                                       build_cols,
                                                     SizeType num_build_rows,
                                                     void const* aggregate_states,
                                                     SizeType aggregate_state_size,
                                                     void* const* output_cols)
{
  auto const* state_bytes  = static_cast<std::byte const*>(aggregate_states);
  std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t build_row_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       build_row_idx < num_build_rows;
       build_row_idx += stride) {
    void const* state = state_bytes + build_row_idx * aggregate_state_size;
    aggregate_extract(&build_cols,
                      static_cast<SizeType>(build_row_idx),
                      state,
                      output_cols,
                      static_cast<SizeType>(build_row_idx),
                      /*chunk_idx=*/0);
  }
}

}  // namespace dbcompiler
