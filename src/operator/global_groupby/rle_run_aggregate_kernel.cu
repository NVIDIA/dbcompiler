/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <cstddef>

namespace dbcompiler {

// The generated function owns its query-sized private state and writes one complete output row.
// Its input layout and aggregate expressions are specialized by LLVM before runtime linking.
extern "C" __device__ void aggregate_run(ColumnLayout const* input_cols,
                                         SizeType run_idx,
                                         void* const* output_cols);

extern "C" __global__ void rle_run_aggregate_kernel(__grid_constant__ const ColumnLayout input_cols,
                                                    SizeType num_runs,
                                                    void* const* output_cols)
{
  std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t run_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       run_idx < num_runs;
       run_idx += stride) {
    aggregate_run(&input_cols, static_cast<SizeType>(run_idx), output_cols);
  }
}

}  // namespace dbcompiler
