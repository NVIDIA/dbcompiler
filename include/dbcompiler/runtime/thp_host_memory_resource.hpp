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

#include <rmm/aligned.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <cstddef>

namespace dbcompiler {

/**
 * @brief A `device_async_resource_ref`-compatible memory resource that allocates host memory
 * backed by transparent huge pages (THP) and makes it device-accessible.
 *
 * Each allocation is allocated at the huge-page size alignment, strictly bound to CPU-bearing NUMA
 * nodes, and advised with `madvise(MADV_HUGEPAGE)`. The pages are then populated from the CPU. If
 * the CPU-bearing nodes cannot supply the allocation, population fails instead of spilling onto a
 * GPU-memory NUMA node. Devices that access pageable memory through host page tables (ATS) use the
 * allocation directly; other devices pin and map it with `cudaHostRegister`.
 *
 * The huge-page size is auto-detected from the kernel's THP PMD size (2 MiB on a 4 KB-granule
 * kernel, 512 MiB on a 64 KB-granule kernel) unless overridden. If THP does not back the allocation
 * with huge pages, the allocation prints a warning but proceeds on base pages, which are
 * device-accessible and correct, just with more TLB pressure. Hard failures (allocation, CUDA
 * capability detection, registration when required, or a broken UVA assumption) still throw.
 *
 * Allocation throws `SystemError` if CPU NUMA topology cannot be read, the strict NUMA policy
 * cannot be applied, or the bound host pages cannot be populated.
 *
 * This resource requires Unified Virtual Addressing (UVA) so that allocations are valid on the
 * device at the same address as on the host.
 */
class THPHostMemoryResource final {
 public:
  /**
   * @brief Constructs a device-accessible host memory resource with THP.
   *
   * @throw SystemError if the THP PMD size cannot be read (transparent huge pages unavailable).
   * @throw CUDAError if querying the current device's host-page-table capability fails.
   */
  THPHostMemoryResource();

  /**
   * @brief Constructs a resource with an explicit huge-page size (for tests or non-default
   * kernels).
   *
   * @param[in] huge_page_size Huge-page size in bytes. Must be a power of two at least as large as
   * a system page.
   *
   * @throw LogicError if the alignment is invalid.
   * @throw CUDAError if querying the current device's host-page-table capability fails.
   */
  explicit THPHostMemoryResource(std::size_t huge_page_size);

  /// Allocates exclusively on node. A zero huge-page size uses the system default.
  /// force_registration also pins pages on systems with host-page-table access, for I/O staging.
  explicit THPHostMemoryResource(CpuNumaNodeId node,
                                 std::size_t huge_page_size = 0,
                                 bool force_registration    = false);

  ~THPHostMemoryResource()                                       = default;
  THPHostMemoryResource(THPHostMemoryResource const&)            = default;
  THPHostMemoryResource(THPHostMemoryResource&&)                 = default;
  THPHostMemoryResource& operator=(THPHostMemoryResource const&) = default;
  THPHostMemoryResource& operator=(THPHostMemoryResource&&)      = default;

  /**
   * @brief Returns the huge-page size used for allocation alignment and rounding.
   */
  [[nodiscard]] std::size_t huge_page_size() const { return huge_page_size_; }

  /**
   * @brief Allocates host memory that is ready for use on return, so `stream` is not used.
   *
   * Allocations start on a huge-page boundary, which satisfies any `alignment` up to the huge-page
   * size.
   *
   * @throw LogicError if `alignment` is not a power of two or exceeds the huge-page size.
   */
  [[nodiscard]] void* allocate(cuda::stream_ref stream,
                               std::size_t bytes,
                               std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);

  /**
   * @brief Releases memory after work already enqueued on `stream` has finished.
   */
  void deallocate(cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;

  /**
   * @brief Allocates host memory. See `allocate`.
   */
  [[nodiscard]] void* allocate_sync(std::size_t bytes,
                                    std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);

  /**
   * @brief Releases memory immediately. No device work may still be using it.
   */
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;

  /**
   * @brief Returns whether memory from either resource can be released by the other.
   *
   * Release needs the same registration mode and huge-page size so it unregisters and unmaps
   * exactly the allocated region. The NUMA node does not matter.
   */
  [[nodiscard]] bool operator==(THPHostMemoryResource const& other) const noexcept;

 private:
  /**
   * @brief Enables the `cuda::mr::device_accessible` property.
   */
  friend void get_property(THPHostMemoryResource const&, cuda::mr::device_accessible) noexcept {}

  /**
   * @brief Enables the `cuda::mr::host_accessible` property.
   */
  friend void get_property(THPHostMemoryResource const&, cuda::mr::host_accessible) noexcept {}

  std::optional<CpuNumaNodeId> node_;
  std::size_t huge_page_size_;
  bool cuda_registration_required_;
};

static_assert(cuda::mr::resource_with<THPHostMemoryResource,
                                      cuda::mr::device_accessible,
                                      cuda::mr::host_accessible>);

/**
 * @brief Returns how many bytes to give a pool that stores tables in host memory.
 *
 * Defaults to 80% of the selected node’s host RAM, or all CPU nodes when omitted, rounded down to
 * `allocation_alignment`. Only nodes that have CPUs are counted, because a coherent GPU's memory is
 * exposed as a CPU-less NUMA node and is included in the system-wide total, which would size the
 * host pool against device memory. The `DBCOMPILER_HOST_POOL_BYTES` environment variable overrides
 * the result, and accepts a byte count with an optional unit suffix. The override applies to each
 * node-specific pool.
 *
 * @param[in] allocation_alignment Allocation granularity of the upstream resource, i.e. the huge
 *                                 page size for `THPHostMemoryResource`. Must be a multiple of the
 *                                 256-byte alignment RMM pools require.
 *
 * @return Pool size in bytes.
 *
 * @throw LogicError if `allocation_alignment` is not a multiple of 256 bytes, an override is
 *        smaller than one allocation, or host memory cannot be sized.
 */
[[nodiscard]] std::size_t host_memory_pool_size(std::size_t allocation_alignment,
                                                std::optional<CpuNumaNodeId> node = std::nullopt);

}  // namespace dbcompiler
