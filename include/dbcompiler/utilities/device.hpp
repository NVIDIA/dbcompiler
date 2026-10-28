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

#pragma once

#include <dbcompiler/runtime/memory_location.hpp>

#include <cuda.h>
#include <cuda/stream_ref>

namespace dbcompiler {

class DeviceKernel;

/**
 * @brief Selects and initializes a CUDA device, restoring the caller's device on destruction.
 *
 * Invalid IDs and CUDA selection failures throw. Selection is explicit even when cudaGetDevice
 * already reports the requested ID, so a fresh worker also gets a current CUDA context.
 */
class CUDADeviceGuard {
 public:
  explicit CUDADeviceGuard(GPUDeviceId device);
  ~CUDADeviceGuard() noexcept;
  CUDADeviceGuard(CUDADeviceGuard const&)            = delete;
  CUDADeviceGuard& operator=(CUDADeviceGuard const&) = delete;

 private:
  int previous_device_ = 0;
};

/**
 * @brief Returns the GPU that runs work enqueued on `stream`.
 *
 * A default stream belongs to the calling thread's current GPU.
 *
 * @throw CUDAError if CUDA cannot identify the stream.
 */
[[nodiscard]] GPUDeviceId stream_device(cuda::stream_ref stream);

/**
 * @brief Returns the maximum shared memory available per streaming multiprocessor.
 *
 * Queries the currently active CUDA device.
 *
 * @return Shared memory per SM, in bytes.
 */
[[nodiscard]] int max_shared_memory_per_sm();

/**
 * @brief Returns the opt-in maximum shared memory available to a single block.
 *
 * Queries the currently active CUDA device. Kernels that need more than the default dynamic
 * shared-memory limit can use this value with CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.
 *
 * @return Opt-in shared memory limit per block, in bytes.
 */
[[nodiscard]] int max_shared_memory_per_block_optin();

/**
 * @brief Computes the maximum dynamic shared-memory budget for an absolute occupancy floor.
 *
 * `occupancy_floor` is the absolute SM occupancy `ceil(occupancy_floor * max_warps_per_sm /
 * warps_per_block)` resident blocks, clamped to the most blocks the kernel can keep resident with
 * zero dynamic shared memory (its register / thread / static-shared ceiling).
 * The returned value subtracts the kernel's statically allocated shared memory, which is also
 * written to `static_shared`.
 *
 * @param[in]  function        CUDA driver function handle for the kernel.
 * @param[in]  block_size      Number of threads per block used for the occupancy calculation.
 * @param[out] static_shared   Kernel static shared-memory usage, in bytes.
 * @param[in]  occupancy_floor Absolute SM occupancy in (0, 1] to keep reachable.
 *
 * @return Dynamic shared memory available per block, in bytes.
 */
[[nodiscard]] int dynamic_shared_budget(CUfunction function,
                                        int block_size,
                                        int& static_shared,
                                        double occupancy_floor);

/**
 * @brief Opts a kernel into the maximum dynamic shared memory it can use.
 *
 * Sets `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` to the per-block opt-in limit
 * (`max_shared_memory_per_block_optin()`) minus the kernel's static shared usage, since the opt-in
 * limit caps the *total* per-block shared memory. Afterwards the kernel may be launched with any
 * dynamic shared-memory size up to that ceiling without re-setting the attribute -- so a kernel
 * handle shared across concurrently executing operators needs no per-launch attribute write (which
 * would be a data race). The attribute is only an opt-in permission ceiling. The actual L1/shared
 * carveout still follows each launch's real shared request, so this does not by itself change
 * occupancy or cache behavior.
 *
 * @param[in] function CUDA driver function handle for the kernel.
 *
 * @return The dynamic shared-memory ceiling set, in bytes (0 if the kernel's static shared already
 *         meets or exceeds the opt-in limit, in which case nothing is set).
 */
int set_max_dynamic_shared_memory(CUfunction function);

/// Records the same opt-in on every GPU copy of this kernel.
int set_max_dynamic_shared_memory(DeviceKernel& kernel);

}  // namespace dbcompiler
