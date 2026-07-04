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

#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/device_memory_resource.hpp>

#include <cuda/memory_resource>

#include <cstddef>

namespace dbcompiler {

/**
 * @brief A `device_async_resource_ref`-compatible memory resource that allocates host memory
 * backed by transparent huge pages (THP) and makes it device-accessible.
 *
 * Each allocation is allocated at the huge-page size alignment and advised with
 * `madvise(MADV_HUGEPAGE)`. The pages are populated from the CPU so they reside in host memory.
 * Devices that access pageable memory through host page tables (ATS) use the allocation directly;
 * other devices pin and map it with `cudaHostRegister`.
 *
 * The huge-page size is auto-detected from the kernel's THP PMD size (2 MiB on a 4 KB-granule
 * kernel, 512 MiB on a 64 KB-granule kernel) unless overridden. If THP does not back the allocation
 * with huge pages, the allocation prints a warning but proceeds on base pages, which are
 * device-accessible and correct, just with more TLB pressure. Hard failures (allocation, CUDA
 * capability detection, registration when required, or a broken UVA assumption) still throw.
 *
 * This resource requires Unified Virtual Addressing (UVA) so that allocations are valid on the
 * device at the same address as on the host.
 */
class THPHostMemoryResource final : public rmm::mr::device_memory_resource {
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
   * @param[in] huge_page_size Huge-page size in bytes. Must be a positive power of two.
   *
   * @throw LogicError if `huge_page_size` is not a positive power of two.
   * @throw CUDAError if querying the current device's host-page-table capability fails.
   */
  explicit THPHostMemoryResource(std::size_t huge_page_size);

  ~THPHostMemoryResource() override                              = default;
  THPHostMemoryResource(THPHostMemoryResource const&)            = default;
  THPHostMemoryResource(THPHostMemoryResource&&)                 = default;
  THPHostMemoryResource& operator=(THPHostMemoryResource const&) = default;
  THPHostMemoryResource& operator=(THPHostMemoryResource&&)      = default;

  /**
   * @brief Returns the huge-page size used for allocation alignment and rounding.
   */
  [[nodiscard]] std::size_t huge_page_size() const { return huge_page_size_; }

 private:
  void* do_allocate(std::size_t bytes, rmm::cuda_stream_view stream) override;

  void do_deallocate(void* ptr, std::size_t bytes, rmm::cuda_stream_view stream) noexcept override;

  [[nodiscard]] bool do_is_equal(
    rmm::mr::device_memory_resource const& other) const noexcept override;

  /**
   * @brief Enables the `cuda::mr::device_accessible` property.
   */
  friend void get_property(THPHostMemoryResource const&, cuda::mr::device_accessible) noexcept {}

  /**
   * @brief Enables the `cuda::mr::host_accessible` property.
   */
  friend void get_property(THPHostMemoryResource const&, cuda::mr::host_accessible) noexcept {}

  std::size_t huge_page_size_;
  bool cuda_registration_required_;
};

static_assert(cuda::mr::resource_with<THPHostMemoryResource,
                                      cuda::mr::device_accessible,
                                      cuda::mr::host_accessible>);

}  // namespace dbcompiler
