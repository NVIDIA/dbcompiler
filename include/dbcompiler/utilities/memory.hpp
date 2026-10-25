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
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace dbcompiler {

/**
 * @brief Returns a percentage of the current device's total memory.
 *
 * The result is rounded down to RMM's CUDA allocation alignment. Using total memory keeps
 * reclaimable operating-system allocations, such as Linux page cache in NUMA-exposed GH200 HBM,
 * from reducing a fixed pool's capacity.
 *
 * @param[in] percent Percentage of total memory. Must be in `(0, 100]`.
 *
 * @return Requested number of bytes, rounded down to the CUDA allocation alignment.
 *
 * @throws LogicError if `percent` is outside `(0, 100]`.
 */
[[nodiscard]] std::size_t percent_of_total_device_memory(int percent);

/**
 * @brief Memory pool backed by cudaMallocAsync.
 *
 * Copies share the same pool, which is destroyed with the last copy.
 */
class CudaAsyncMemoryResource final {
 public:
  /**
   * @brief Creates the pool on the current device and reserves all of `pool_bytes` up front.
   *
   * @param[in] pool_bytes Requested initial, release-threshold, and maximum pool size in bytes.
   *
   * @throws LogicError if `pool_bytes` is zero.
   * @throws rmm::logic_error if the device does not support CUDA stream-ordered memory pools.
   */
  explicit CudaAsyncMemoryResource(std::size_t pool_bytes);

  /**
   * @brief Enables peer access to this pool for the selected group.
   *
   * @param[in] devices Devices that need access. Each must be able to access the pool's device as
   *                    a peer.
   *
   * @throws CUDAError if CUDA rejects the access request.
   */
  void enable_access(std::span<GPUDeviceId const> devices);

  /**
   * @brief Allocates device memory from the pool, ordered on `stream`.
   *
   * Work enqueued on `stream` after this call may use the memory. Work on other streams must wait
   * for `stream` first.
   *
   * @param[in] stream    Stream that orders the allocation.
   * @param[in] bytes     Allocation size in bytes. A size of zero returns `nullptr`.
   * @param[in] alignment Requested alignment in bytes. Must be a power of two no larger than
   *                      `rmm::CUDA_ALLOCATION_ALIGNMENT`, which every returned pointer meets.
   *
   * @return Pointer to the allocated memory.
   *
   * @throws rmm::out_of_memory if the pool cannot fit the allocation within its size cap.
   * @throws rmm::bad_alloc for an unsupported `alignment` or any other allocation failure.
   */
  [[nodiscard]] void* allocate(cuda::stream_ref stream,
                               std::size_t bytes,
                               std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);

  /**
   * @brief Returns memory to the pool, ordered on `stream`.
   *
   * Work enqueued on `stream` before this call may still use the memory. Work on other streams
   * that uses it must be finished, or `stream` must wait for it first.
   *
   * @param[in] stream    Stream that orders the deallocation.
   * @param[in] ptr       Pointer from `allocate` or `allocate_sync` on this resource. `nullptr` is
   *                      ignored.
   * @param[in] bytes     Size of the allocation.
   * @param[in] alignment Alignment of the allocation.
   */
  void deallocate(cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;

  /**
   * @brief Allocates device memory from the pool and blocks until any stream can use it.
   *
   * The allocation is ordered on the CUDA default stream, which this call then synchronizes.
   *
   * @param[in] bytes     Allocation size in bytes. A size of zero returns `nullptr`.
   * @param[in] alignment Requested alignment in bytes, with the same limits as in `allocate`.
   *
   * @return Pointer to the allocated memory.
   *
   * @throws rmm::out_of_memory if the pool cannot fit the allocation within its size cap.
   * @throws rmm::bad_alloc for an unsupported `alignment` or any other allocation failure.
   */
  [[nodiscard]] void* allocate_sync(std::size_t bytes,
                                    std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);

  /**
   * @brief Returns memory to the pool and blocks until the pool can reuse it.
   *
   * The deallocation is ordered on the CUDA default stream, which this call then synchronizes.
   * Work that uses the memory must be finished or enqueued on the default stream before this call.
   *
   * @param[in] ptr       Pointer from `allocate` or `allocate_sync` on this resource or an equal
   *                      one. `nullptr` is ignored.
   * @param[in] bytes     Size of the allocation.
   * @param[in] alignment Alignment of the allocation.
   */
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;

  /**
   * @brief Checks whether two resources share a pool.
   *
   * Copies of a resource are equal, and equal resources can free each other's allocations.
   * Separately constructed resources are never equal.
   *
   * @param[in] other Resource to compare with.
   *
   * @return True if both resources use the same pool.
   */
  [[nodiscard]] bool operator==(CudaAsyncMemoryResource const& other) const noexcept;

  /// Declares that memory from this resource is accessible from device code.
  friend void get_property(CudaAsyncMemoryResource const&, cuda::mr::device_accessible) noexcept {}

 private:
  struct Impl;

  // PImpl pattern to hide the concrete pool owner from the public interface.
  std::shared_ptr<Impl> impl_;
};

static_assert(cuda::mr::resource_with<CudaAsyncMemoryResource, cuda::mr::device_accessible>);
// We need copies because RMM's adaptors (like failure_callback_resource_adaptor used by this
// repo) own their upstream resource by value.
static_assert(std::copyable<CudaAsyncMemoryResource>);

/**
 * @brief RMM memory pool over host memory that devices can also access.
 *
 * RMM's pool_memory_resource reports only device access. This pool accepts only upstreams that are
 * both host- and device-accessible, so it reports both. Copies share the same pool.
 */
class HostDevicePoolMemoryResource final : public rmm::mr::pool_memory_resource {
 public:
  /**
   * @param[in] upstream          Resource the pool grows from. The pool keeps a copy.
   * @param[in] initial_pool_size Bytes allocated from `upstream` up front.
   * @param[in] maximum_pool_size Largest size the pool may grow to. Unlimited when omitted.
   */
  HostDevicePoolMemoryResource(
    cuda::mr::any_resource<cuda::mr::host_accessible, cuda::mr::device_accessible> upstream,
    std::size_t initial_pool_size,
    std::optional<std::size_t> maximum_pool_size = std::nullopt)
    : rmm::mr::pool_memory_resource{std::move(upstream), initial_pool_size, maximum_pool_size}
  {
  }

  friend void get_property(HostDevicePoolMemoryResource const&, cuda::mr::host_accessible) noexcept
  {
  }
};

static_assert(cuda::mr::resource_with<HostDevicePoolMemoryResource,
                                      cuda::mr::host_accessible,
                                      cuda::mr::device_accessible>);

/// One device-to-device byte copy performed by `batched_memcpy`.
struct DeviceByteCopy {
  void const* src;    ///< Device source pointer (any alignment).
  void* dst;          ///< Device destination pointer (any alignment).
  std::size_t bytes;  ///< Bytes to copy.
};

/**
 * @brief Copies many independent device byte ranges with one `cub::DeviceMemcpy::Batched` call.
 *
 * Sources and destinations may have arbitrary alignment and must not overlap. Zero-byte spans are
 * allowed and skipped.
 *
 * @param[in] copies Copies to perform.
 * @param[in] stream CUDA stream for the uploads and the copy.
 * @param[in] mr     Device memory resource for temporary storage.
 */
void batched_memcpy(std::vector<DeviceByteCopy> const& copies,
                    cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr);

/**
 * @brief Copies host vector data into a newly allocated device uvector.
 *
 * @param[in] host_data Host vector to copy from
 * @param[in] stream CUDA stream used for allocation and async copy
 * @param[in] mr Device memory resource used for allocation.
 *
 * @return Newly allocated device vector containing a copy of `host_data`
 */
template <typename T>
std::unique_ptr<rmm::device_uvector<T>> copy_to_device(std::vector<T> const& host_data,
                                                       cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
{
  auto device_data = std::make_unique<rmm::device_uvector<T>>(host_data.size(), stream, mr);
  if (!host_data.empty()) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(device_data->data(),
                                        host_data.data(),
                                        host_data.size() * sizeof(T),
                                        cudaMemcpyHostToDevice,
                                        stream.get()));
  }
  return device_data;
}

/**
 * @brief Allocates a device scalar and zeroes it on `stream`.
 *
 * The zero is written asynchronously, so the scalar reads as zero for work enqueued on `stream`
 * afterwards.
 *
 * @param[in] stream CUDA stream used for allocation and the zeroing write
 * @param[in] mr Device memory resource used for allocation
 *
 * @return Scalar whose device value is zero
 */
template <typename T>
rmm::device_scalar<T> zeroed_device_scalar(cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  rmm::device_scalar<T> scalar{stream, mr};
  scalar.set_value_to_zero_async(stream);
  return scalar;
}

}  // namespace dbcompiler
