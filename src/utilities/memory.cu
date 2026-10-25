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
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/detail/error.hpp>
#include <rmm/detail/runtime_capabilities.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>

#include <cub/device/device_memcpy.cuh>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace dbcompiler {

namespace {

/**
 * @brief RAII wrapper for a CUDA memory pool.
 */
class CudaPoolHandle {
 public:
  explicit CudaPoolHandle(std::size_t pool_bytes)
  {
    DBCOMPILER_EXPECTS(pool_bytes > 0, "CudaAsyncMemoryResource: pool size must be positive");
    RMM_EXPECTS(rmm::detail::runtime_async_alloc::is_supported(),
                "CUDA stream-ordered memory pools are not supported");

    cudaMemPoolProps pool_properties{};
    pool_properties.allocType     = cudaMemAllocationTypePinned;
    pool_properties.location.type = cudaMemLocationTypeDevice;
    pool_properties.location.id   = rmm::get_current_cuda_device().value();
    pool_properties.maxSize       = pool_bytes;
    if (rmm::detail::hwdecompress::is_supported()) {
      pool_properties.usage = cudaMemPoolCreateUsageHwDecompress;
    }
    DBCOMPILER_CUDA_TRY(cudaMemPoolCreate(&handle_, &pool_properties));
  }

  ~CudaPoolHandle() { RMM_ASSERT_CUDA_SUCCESS_SAFE_SHUTDOWN(cudaMemPoolDestroy(handle_)); }
  CudaPoolHandle(CudaPoolHandle const&)            = delete;
  CudaPoolHandle& operator=(CudaPoolHandle const&) = delete;

  [[nodiscard]] cudaMemPool_t get() const noexcept { return handle_; }

 private:
  cudaMemPool_t handle_{};
};

}  // namespace

std::size_t percent_of_total_device_memory(int percent)
{
  DBCOMPILER_EXPECTS(percent > 0 && percent <= 100,
                     "percent_of_total_device_memory: percent must be in (0, 100]");

  std::pair<std::size_t, std::size_t> const device_memory = rmm::available_device_memory();
  std::size_t const total_bytes                           = device_memory.second;
  std::size_t const requested_bytes =
    (total_bytes / 100) * static_cast<std::size_t>(percent) +
    ((total_bytes % 100) * static_cast<std::size_t>(percent)) / 100;
  return rmm::align_down(requested_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

struct CudaAsyncMemoryResource::Impl {
  explicit Impl(std::size_t pool_bytes) : pool(pool_bytes), resource(pool.get())
  {
    std::uint64_t release_threshold = pool_bytes;
    DBCOMPILER_CUDA_TRY(
      cudaMemPoolSetAttribute(pool.get(), cudaMemPoolAttrReleaseThreshold, &release_threshold));

    // Prime (prewarm) the memory pool by allocating and immediately releasing the entire requested
    // pool capacity. Because the release threshold is also pool_bytes, the backing memory remains
    // reserved and reusable.
    void* const initial_allocation =
      resource.allocate(cuda::stream_ref{cudaStream_t{nullptr}}, pool_bytes);
    resource.deallocate(cuda::stream_ref{cudaStream_t{nullptr}}, initial_allocation, pool_bytes);
  }

  GPUDeviceId device{rmm::get_current_cuda_device().value()};
  CudaPoolHandle pool;
  rmm::mr::cuda_async_view_memory_resource resource;
};

CudaAsyncMemoryResource::CudaAsyncMemoryResource(std::size_t pool_bytes)
  : impl_(std::make_shared<Impl>(pool_bytes))
{
}

void CudaAsyncMemoryResource::enable_access(std::span<GPUDeviceId const> devices)
{
  CUDADeviceGuard const guard{impl_->device};
  std::vector<cudaMemAccessDesc> descriptors;
  for (GPUDeviceId device : devices) {
    if (device == impl_->device) { continue; }
    cudaMemAccessDesc descriptor{};
    descriptor.location.type = cudaMemLocationTypeDevice;
    descriptor.location.id   = device.value;
    descriptor.flags         = cudaMemAccessFlagsProtReadWrite;
    descriptors.push_back(descriptor);
  }
  if (!descriptors.empty()) {
    DBCOMPILER_CUDA_TRY(
      cudaMemPoolSetAccess(impl_->pool.get(), descriptors.data(), descriptors.size()));
  }
}

void* CudaAsyncMemoryResource::allocate(cuda::stream_ref stream,
                                        std::size_t bytes,
                                        std::size_t alignment)
{ return impl_->resource.allocate(stream, bytes, alignment); }

void CudaAsyncMemoryResource::deallocate(cuda::stream_ref stream,
                                         void* ptr,
                                         std::size_t bytes,
                                         std::size_t alignment) noexcept
{ impl_->resource.deallocate(stream, ptr, bytes, alignment); }

void* CudaAsyncMemoryResource::allocate_sync(std::size_t bytes, std::size_t alignment)
{ return impl_->resource.allocate_sync(bytes, alignment); }

void CudaAsyncMemoryResource::deallocate_sync(void* ptr,
                                              std::size_t bytes,
                                              std::size_t alignment) noexcept
{ impl_->resource.deallocate_sync(ptr, bytes, alignment); }

bool CudaAsyncMemoryResource::operator==(CudaAsyncMemoryResource const& other) const noexcept
{ return impl_->pool.get() == other.impl_->pool.get(); }

void batched_memcpy(std::vector<DeviceByteCopy> const& copies,
                    cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr)
{
  std::vector<void const*> src_ptrs;
  std::vector<void*> dst_ptrs;
  std::vector<std::size_t> copy_bytes;
  src_ptrs.reserve(copies.size());
  dst_ptrs.reserve(copies.size());
  copy_bytes.reserve(copies.size());
  for (DeviceByteCopy const& copy : copies) {
    // Zero-byte copies are dropped here to keep the interface contract independent of how CUB
    // treats empty buffers.
    if (copy.bytes == 0) { continue; }
    src_ptrs.push_back(copy.src);
    dst_ptrs.push_back(copy.dst);
    copy_bytes.push_back(copy.bytes);
  }
  if (src_ptrs.empty()) { return; }

  auto device_src_ptrs   = copy_to_device(src_ptrs, stream, mr);
  auto device_dst_ptrs   = copy_to_device(dst_ptrs, stream, mr);
  auto device_copy_bytes = copy_to_device(copy_bytes, stream, mr);
  auto const num_copies  = static_cast<std::uint32_t>(src_ptrs.size());

  std::size_t temp_bytes = 0;
  DBCOMPILER_CUDA_TRY(cub::DeviceMemcpy::Batched(nullptr,
                                                 temp_bytes,
                                                 device_src_ptrs->data(),
                                                 device_dst_ptrs->data(),
                                                 device_copy_bytes->data(),
                                                 num_copies,
                                                 stream.get()));
  rmm::device_buffer temp(temp_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cub::DeviceMemcpy::Batched(temp.data(),
                                                 temp_bytes,
                                                 device_src_ptrs->data(),
                                                 device_dst_ptrs->data(),
                                                 device_copy_bytes->data(),
                                                 num_copies,
                                                 stream.get()));
}

}  // namespace dbcompiler
