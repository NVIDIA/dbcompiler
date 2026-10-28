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
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace dbcompiler {
namespace {
/// Checks `[offset, offset + bytes)` against `buffer` and returns the range's first byte.
void const* range_start(TransferBuffer const& buffer, std::size_t offset, std::size_t bytes)
{
  DBCOMPILER_EXPECTS(offset <= buffer.bytes && bytes <= buffer.bytes - offset,
                     "copy_buffers_async: range exceeds allocation size");
  if (bytes == 0) { return nullptr; }
  DBCOMPILER_EXPECTS(
    buffer.address != nullptr && buffer.location.kind() != MemoryLocation::Kind::empty,
    "copy_buffers_async: nonempty range requires storage and placement");
  std::uintptr_t const base = reinterpret_cast<std::uintptr_t>(buffer.address);
  DBCOMPILER_EXPECTS(offset <= UINTPTR_MAX - base && bytes <= UINTPTR_MAX - base - offset,
                     "copy_buffers_async: address range overflows");
  return static_cast<std::byte const*>(buffer.address) + offset;
}

/// Checks that `reader` can read `source`, which lies in the memory of another GPU, `owner`.
/// Device peer access does not cover CUDA memory pools, which grant access to each GPU separately.
void require_peer_readable(void const* source, GPUDeviceId owner, GPUDeviceId reader)
{
  int peer_capable = 0;
  DBCOMPILER_CUDA_TRY(cudaDeviceCanAccessPeer(&peer_capable, reader.value, owner.value));
  DBCOMPILER_EXPECTS(
    peer_capable != 0, "copy_buffers_async requires direct peer access", NotImplementedError);
  CUmemoryPool pool = nullptr;
  DBCOMPILER_CU_TRY(cuPointerGetAttribute(
    &pool, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, reinterpret_cast<CUdeviceptr>(source)));
  if (pool == nullptr) { return; }
  cudaMemLocation location{};
  location.type             = cudaMemLocationTypeDevice;
  location.id               = reader.value;
  cudaMemAccessFlags access = cudaMemAccessFlagsProtNone;
  DBCOMPILER_CUDA_TRY(
    cudaMemPoolGetAccess(&access, reinterpret_cast<cudaMemPool_t>(pool), &location));
  DBCOMPILER_EXPECTS(access != cudaMemAccessFlagsProtNone,
                     "copy_buffers_async: the source's memory pool does not grant the stream's "
                     "GPU access");
}
}  // namespace

void copy_buffers_async(TransferBuffer const& source,
                        std::size_t source_offset,
                        TransferBuffer const& destination,
                        std::size_t destination_offset,
                        std::size_t bytes,
                        cuda::stream_ref stream)
{
  void const* const source_start      = range_start(source, source_offset, bytes);
  void const* const destination_start = range_start(destination, destination_offset, bytes);
  if (bytes == 0) { return; }
  GPUDeviceId const execution_gpu = stream_device(stream);
  CUDADeviceGuard const guard{execution_gpu};
  auto const source_gpu      = source.location.device_id();
  auto const destination_gpu = destination.location.device_id();
  DBCOMPILER_EXPECTS(!destination_gpu || *destination_gpu == execution_gpu,
                     "copy_buffers_async: device destination must be on the stream's GPU");
  if (!destination_gpu && source_gpu) {
    DBCOMPILER_EXPECTS(*source_gpu == execution_gpu,
                       "copy_buffers_async: host copies use a stream of the source GPU");
  }
  if (source_gpu && *source_gpu != execution_gpu) {
    require_peer_readable(source_start, *source_gpu, execution_gpu);
  }
  std::uintptr_t const source_address      = reinterpret_cast<std::uintptr_t>(source_start);
  std::uintptr_t const destination_address = reinterpret_cast<std::uintptr_t>(destination_start);
  DBCOMPILER_EXPECTS(
    source_address + bytes <= destination_address || destination_address + bytes <= source_address,
    "copy_buffers_async: overlapping ranges are unsupported");

  void* const writable_destination = const_cast<void*>(destination_start);
  if (source_gpu && destination_gpu && *source_gpu != *destination_gpu) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyPeerAsync(writable_destination,
                                            destination_gpu->value,
                                            source_start,
                                            source_gpu->value,
                                            bytes,
                                            stream.get()));
  } else {
    cudaMemcpyKind const kind =
      source_gpu ? (destination_gpu ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost)
                 : (destination_gpu ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost);
    DBCOMPILER_CUDA_TRY(
      cudaMemcpyAsync(writable_destination, source_start, bytes, kind, stream.get()));
  }
}
}  // namespace dbcompiler
