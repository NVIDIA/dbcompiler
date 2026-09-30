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

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/device_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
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
 * @return Requested number of bytes, rounded down to the CUDA allocation alignment.
 * @throws LogicError if `percent` is outside `(0, 100]`.
 */
[[nodiscard]] std::size_t percent_of_total_device_memory(int percent);

/**
 * @brief CUDA stream-ordered memory resource capped at `pool_bytes`.
 *
 * The same pool_bytes value is used for all of the pool's initial, release-threshold, and maximum
 * sizes. CUDA may round the maximum to its internal allocation granularity.
 *
 * @param[in] pool_bytes Requested initial, release-threshold, and maximum pool size in bytes.
 */
class CappedCudaAsyncMemoryResource final : public rmm::mr::device_memory_resource {
 public:
  explicit CappedCudaAsyncMemoryResource(std::size_t pool_bytes);
  ~CappedCudaAsyncMemoryResource() override;

  /// Enables peer access to this pool for the selected group, restoring the caller's device.
  void enable_access(std::span<GPUDeviceId const> devices);
  CappedCudaAsyncMemoryResource(CappedCudaAsyncMemoryResource const&)            = delete;
  CappedCudaAsyncMemoryResource& operator=(CappedCudaAsyncMemoryResource const&) = delete;
  CappedCudaAsyncMemoryResource(CappedCudaAsyncMemoryResource&&)                 = delete;
  CappedCudaAsyncMemoryResource& operator=(CappedCudaAsyncMemoryResource&&)      = delete;

 private:
  struct Impl;

  void* do_allocate(std::size_t bytes, rmm::cuda_stream_view stream) override;
  void do_deallocate(void* ptr, std::size_t bytes, rmm::cuda_stream_view stream) noexcept override;
  [[nodiscard]] bool do_is_equal(
    rmm::mr::device_memory_resource const& other) const noexcept override;

  // PImpl pattern to hide the concrete pool owner from the public interface.
  std::unique_ptr<Impl> impl_;
};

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
                    rmm::cuda_stream_view stream,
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
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  auto device_data = std::make_unique<rmm::device_uvector<T>>(host_data.size(), stream, mr);
  if (!host_data.empty()) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(device_data->data(),
                                        host_data.data(),
                                        host_data.size() * sizeof(T),
                                        cudaMemcpyHostToDevice,
                                        stream.value()));
  }
  return device_data;
}

}  // namespace dbcompiler
