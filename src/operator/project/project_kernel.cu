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

namespace dbcompiler {

/// Query-specific row evaluator linked into this precompiled traversal kernel.
extern "C" __device__ void project_row(ColumnLayout const* columns,
                                       void const* shared_base,
                                       SizeType local_idx,
                                       SizeType global_idx,
                                       void* const* output_columns);

extern "C" __global__ void project_kernel(__grid_constant__ ColumnLayout const columns,
                                          SizeType num_rows,
                                          void* const* output_columns)
{
  SizeType const start_row  = blockIdx.x * blockDim.x + threadIdx.x;
  SizeType const row_stride = blockDim.x * gridDim.x;
  for (SizeType row_idx = start_row; row_idx < num_rows; row_idx += row_stride) {
    project_row(&columns,
                /*shared_base=*/nullptr,
                /*local_idx=*/row_idx,
                /*global_idx=*/row_idx,
                output_columns);
  }
}

}  // namespace dbcompiler
