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

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/memory_location.hpp>

#include <rmm/aligned.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <concepts>
#include <cstddef>
#include <memory>
#include <span>

namespace dbcompiler {

/** @brief FABRIC memory is unavailable because of device capabilities or authorization. */
class FabricUnavailableError : public NotImplementedError {
 public:
  using NotImplementedError::NotImplementedError;
};

/**
 * @brief Owns one GPU allocation exportable through CUDA FABRIC handles.
 *
 * This is an upstream for a fixed-size RMM pool, not a general suballocator. Copies share the
 * allocation and permit only one outstanding nonzero allocation. Construction requires CUDA VMM,
 * FABRIC support and IMEX authorization. Failure never falls back to cudaMalloc.
 */
class FabricMemoryResource final {
 public:
  /**
   * @brief Reserves and maps at least `bytes` on the current GPU, rounded to VMM granularity.
   *
   * Enables access on the owning GPU and checks that a FABRIC handle can be exported.
   * @throw FabricUnavailableError if CUDA VMM, FABRIC support, or authorization is unavailable.
   * @throw CUDAError if allocation, mapping, access, or handle export fails.
   */
  explicit FabricMemoryResource(std::size_t bytes);

  /** @brief Grants read/write access to the backing allocation from the selected local GPUs. */
  void enable_access(std::span<GPUDeviceId const> devices);

  /** @brief Returns the complete mapped allocation, including granularity padding. */
  [[nodiscard]] std::span<std::byte> allocation() const;

  /**
   * @brief Borrows the backing allocation. Zero bytes returns nullptr.
   *
   * Memory is ready on return. Alignment must be a power of two no larger than RMM's CUDA
   * allocation alignment. Throws rmm::out_of_memory if already borrowed or the size exceeds
   * the requested capacity, and rmm::bad_alloc for unsupported alignment.
   */
  [[nodiscard]] void* allocate(cuda::stream_ref stream,
                               std::size_t bytes,
                               std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);

  /** @brief Synchronizes `stream` before returning the borrowed allocation. Null is ignored. */
  void deallocate(cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;

  /** @brief Borrows the backing allocation, with the same requirements as allocate(). */
  [[nodiscard]] void* allocate_sync(std::size_t bytes,
                                    std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);

  /** @brief Returns the allocation. All device work using it must already have finished. */
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;

  /** @brief Returns whether both resources share the same backing allocation. */
  [[nodiscard]] bool operator==(FabricMemoryResource const& other) const noexcept;

  friend void get_property(FabricMemoryResource const&, cuda::mr::device_accessible) noexcept {}

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

static_assert(cuda::mr::resource_with<FabricMemoryResource, cuda::mr::device_accessible>);
static_assert(std::copyable<FabricMemoryResource>);

}  // namespace dbcompiler
