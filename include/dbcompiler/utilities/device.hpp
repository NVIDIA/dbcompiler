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

#include <cuda.h>

namespace dbcompiler {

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
 * @brief Computes the maximum dynamic shared-memory budget without hurting occupancy.
 *
 * Uses CUDA occupancy to determine how many blocks of `block_size` threads can run on one SM when
 * no dynamic shared memory is requested, then divides the per-SM shared-memory capacity across
 * those resident blocks. The returned value subtracts the kernel's statically allocated shared
 * memory, which is also written to `static_shared`. This is the maximum dynamic shared-memory we
 * can allocate without hurting occupancy.
 *
 * @param[in]  function      CUDA driver function handle for the kernel.
 * @param[in]  block_size    Number of threads per block used for the occupancy calculation.
 * @param[out] static_shared Kernel static shared-memory usage, in bytes.
 *
 * @return Dynamic shared memory available per block, in bytes.
 */
[[nodiscard]] int dynamic_shared_budget(CUfunction function, int block_size, int& static_shared);

}  // namespace dbcompiler
