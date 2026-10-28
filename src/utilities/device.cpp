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
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <cuda_runtime.h>

#include <cmath>

namespace dbcompiler {

CUDADeviceGuard::CUDADeviceGuard(GPUDeviceId device)
{
  int device_count = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));
  DBCOMPILER_EXPECTS(device.value >= 0 && device.value < device_count, "Invalid CUDA device ID");
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&previous_device_));
  cudaError_t const status = cudaSetDevice(device.value);
  if (status != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    static_cast<void>(cudaSetDevice(previous_device_));
    DBCOMPILER_CUDA_TRY(status);
  }
}

CUDADeviceGuard::~CUDADeviceGuard() noexcept { static_cast<void>(cudaSetDevice(previous_device_)); }

GPUDeviceId stream_device(cuda::stream_ref stream)
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaStreamGetDevice(stream.get(), &device));
  return GPUDeviceId{device};
}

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

int dynamic_shared_budget(CUfunction function,
                          int block_size,
                          int& static_shared,
                          double occupancy_floor)
{
  int max_blocks_per_sm = 0;
  DBCOMPILER_CU_TRY(
    cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, function, block_size, 0));
  if (max_blocks_per_sm <= 0) { return 0; }

  // cudaDevAttrMaxThreadsPerMultiProcessor returns the max number of threads based on full
  // occupancy. 1536 for GPUs with 48 warps per SM, and 2048 for GPUs with 64 warps per SM.
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  int max_threads_per_sm = 0;
  DBCOMPILER_CUDA_TRY(
    cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));

  int target_blocks = static_cast<int>(
    std::ceil(occupancy_floor * static_cast<double>(max_threads_per_sm) / block_size));
  if (target_blocks > max_blocks_per_sm) { target_blocks = max_blocks_per_sm; }
  if (target_blocks < 1) { target_blocks = 1; }

  int const shared_budget_per_block = max_shared_memory_per_sm() / target_blocks;
  static_shared                     = 0;
  DBCOMPILER_CU_TRY(
    cuFuncGetAttribute(&static_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function));

  return shared_budget_per_block - static_shared;
}

int set_max_dynamic_shared_memory(CUfunction function)
{
  int static_shared = 0;
  DBCOMPILER_CU_TRY(
    cuFuncGetAttribute(&static_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function));
  // The opt-in limit caps total per-block shared memory, so the dynamic ceiling is the opt-in
  // minus the kernel's static shared usage.
  int const max_dynamic_shared = max_shared_memory_per_block_optin() - static_shared;
  if (max_dynamic_shared <= 0) { return 0; }
  DBCOMPILER_CU_TRY(cuFuncSetAttribute(
    function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, max_dynamic_shared));
  return max_dynamic_shared;
}

int set_max_dynamic_shared_memory(DeviceKernel& kernel)
{
  int static_shared = 0;
  DBCOMPILER_CU_TRY(
    cuFuncGetAttribute(&static_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel.get()));
  int const max_dynamic_shared = max_shared_memory_per_block_optin() - static_shared;
  if (max_dynamic_shared <= 0) { return 0; }
  kernel.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, max_dynamic_shared);
  return max_dynamic_shared;
}

}  // namespace dbcompiler
