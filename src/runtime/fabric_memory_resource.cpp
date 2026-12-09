/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/fabric_memory_resource.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <rmm/detail/error.hpp>
#include <rmm/error.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <bit>
#include <limits>
#include <vector>

namespace dbcompiler {

namespace {

void check_fabric_support(CUresult status, char const* operation, GPUDeviceId device)
{
  if (status == CUDA_SUCCESS) { return; }
  char const* name = nullptr;
  cuGetErrorName(status, &name);
  std::string const reason = std::string{operation} + " on GPU " + std::to_string(device.value) +
                             ": " + (name ? name : "unknown CUDA error");
  if (status == CUDA_ERROR_NOT_SUPPORTED || status == CUDA_ERROR_NOT_PERMITTED) {
    throw FabricUnavailableError{reason};
  }
  throw CUDAError{reason};
}

}  // namespace

struct FabricMemoryResource::Impl {
  explicit Impl(std::size_t bytes) : capacity{bytes}
  {
    DBCOMPILER_EXPECTS(bytes > 0, "FABRIC pool size must be positive");
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&device.value));
    int supported = 0;
    check_fabric_support(
      cuDeviceGetAttribute(
        &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device.value),
      "cuDeviceGetAttribute",
      device);
    DBCOMPILER_EXPECTS(
      supported != 0,
      "cuDeviceGetAttribute: no CUDA VMM support on GPU " + std::to_string(device.value),
      FabricUnavailableError);
    check_fabric_support(
      cuDeviceGetAttribute(
        &supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device.value),
      "cuDeviceGetAttribute",
      device);
    DBCOMPILER_EXPECTS(
      supported != 0,
      "cuDeviceGetAttribute: no FABRIC handle support on GPU " + std::to_string(device.value),
      FabricUnavailableError);

    CUmemAllocationProp properties{};
    properties.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.location.id   = device.value;
    // POSIX handles also allow UCX to share VMM allocations between processes on the same host.
    properties.requestedHandleTypes = static_cast<CUmemAllocationHandleType>(
      CU_MEM_HANDLE_TYPE_FABRIC | CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    int rdma_supported = 0;
    check_fabric_support(
      cuDeviceGetAttribute(
        &rdma_supported, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, device.value),
      "cuDeviceGetAttribute",
      device);
    properties.allocFlags.gpuDirectRDMACapable = rdma_supported != 0;
    std::size_t granularity                    = 0;
    check_fabric_support(
      cuMemGetAllocationGranularity(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
      "cuMemGetAllocationGranularity",
      device);
    DBCOMPILER_EXPECTS(bytes <= std::numeric_limits<std::size_t>::max() - (granularity - 1),
                       "FABRIC allocation size overflows");
    mapped_bytes = ((bytes + granularity - 1) / granularity) * granularity;
    try {
      check_fabric_support(
        cuMemCreate(&handle, mapped_bytes, &properties, 0), "cuMemCreate", device);
      has_handle = true;
      // Fail at construction if IMEX permissions do not permit export, before registering NIXL.
      check_fabric_support(
        cuMemExportToShareableHandle(&fabric_handle, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0),
        "cuMemExportToShareableHandle",
        device);
      DBCOMPILER_CU_TRY(cuMemAddressReserve(&address, mapped_bytes, 0, 0, 0));
      reserved = true;
      DBCOMPILER_CU_TRY(cuMemMap(address, mapped_bytes, 0, handle, 0));
      mapped = true;
      CUmemAccessDesc access{};
      access.location = properties.location;
      access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      check_fabric_support(
        cuMemSetAccess(address, mapped_bytes, &access, 1), "cuMemSetAccess", device);
    } catch (...) {
      release();
      throw;
    }
  }

  ~Impl() { release(); }

  void release() noexcept
  {
    if (mapped) { static_cast<void>(cuMemUnmap(address, mapped_bytes)); }
    if (reserved) { static_cast<void>(cuMemAddressFree(address, mapped_bytes)); }
    if (has_handle) { static_cast<void>(cuMemRelease(handle)); }
    mapped = reserved = has_handle = false;
  }

  GPUDeviceId device{};
  std::size_t capacity;
  std::size_t mapped_bytes = 0;
  CUmemGenericAllocationHandle handle{};
  CUmemFabricHandle fabric_handle{};
  CUdeviceptr address = 0;
  std::atomic<bool> borrowed{false};
  bool has_handle = false;
  bool reserved   = false;
  bool mapped     = false;
};

FabricMemoryResource::FabricMemoryResource(std::size_t bytes) : impl_{std::make_shared<Impl>(bytes)}
{
}

CUmemFabricHandle FabricMemoryResource::fabric_handle() const { return impl_->fabric_handle; }

void FabricMemoryResource::enable_access(std::span<GPUDeviceId const> devices)
{
  CUDADeviceGuard const guard{impl_->device};
  std::vector<CUmemAccessDesc> access;
  for (GPUDeviceId device : devices) {
    CUmemAccessDesc descriptor{};
    descriptor.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    descriptor.location.id   = device.value;
    descriptor.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access.push_back(descriptor);
  }
  if (!access.empty()) {
    check_fabric_support(
      cuMemSetAccess(impl_->address, impl_->mapped_bytes, access.data(), access.size()),
      "cuMemSetAccess",
      impl_->device);
  }
}

std::span<std::byte> FabricMemoryResource::allocation() const
{ return {reinterpret_cast<std::byte*>(impl_->address), impl_->mapped_bytes}; }

void* FabricMemoryResource::allocate(cuda::stream_ref, std::size_t bytes, std::size_t alignment)
{ return allocate_sync(bytes, alignment); }

void* FabricMemoryResource::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  if (!std::has_single_bit(alignment) || alignment > rmm::CUDA_ALLOCATION_ALIGNMENT) {
    throw rmm::bad_alloc{"Unsupported FABRIC allocation alignment"};
  }
  if (bytes == 0) { return nullptr; }
  if (bytes > impl_->capacity || impl_->borrowed.exchange(true)) {
    throw rmm::out_of_memory{"Fixed FABRIC allocation is unavailable or too small"};
  }
  return reinterpret_cast<void*>(impl_->address);
}

void FabricMemoryResource::deallocate(cuda::stream_ref stream,
                                      void* ptr,
                                      std::size_t bytes,
                                      std::size_t alignment) noexcept
{
  if (ptr == nullptr) { return; }
  RMM_ASSERT_CUDA_SUCCESS_SAFE_SHUTDOWN(cudaStreamSynchronize(stream.get()));
  deallocate_sync(ptr, bytes, alignment);
}

void FabricMemoryResource::deallocate_sync(void* ptr, std::size_t, std::size_t) noexcept
{
  if (ptr != nullptr) { impl_->borrowed.store(false); }
}

bool FabricMemoryResource::operator==(FabricMemoryResource const& other) const noexcept
{ return impl_ == other.impl_; }

}  // namespace dbcompiler
