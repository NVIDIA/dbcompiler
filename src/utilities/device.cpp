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

#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <cuda_runtime.h>

namespace dbcompiler {

int max_shared_memory_per_sm()
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  int shared_memory = 0;
  DBCOMPILER_CUDA_TRY(
    cudaDeviceGetAttribute(&shared_memory, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
  return shared_memory;
}

int max_shared_memory_per_block_optin()
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  int shared_memory = 0;
  DBCOMPILER_CUDA_TRY(
    cudaDeviceGetAttribute(&shared_memory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  return shared_memory;
}

int dynamic_shared_budget(CUfunction function, int block_size, int& static_shared)
{
  int max_blocks_per_sm = 0;
  DBCOMPILER_CU_TRY(
    cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, function, block_size, 0));
  if (max_blocks_per_sm <= 0) { return 0; }

  int const shared_budget_per_block = max_shared_memory_per_sm() / max_blocks_per_sm;
  static_shared                     = 0;
  DBCOMPILER_CU_TRY(
    cuFuncGetAttribute(&static_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function));

  return shared_budget_per_block - static_shared;
}

}  // namespace dbcompiler
