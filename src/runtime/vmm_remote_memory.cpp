/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "byte_codec.hpp"
#include "remote_memory.hpp"

#include <dbcompiler/runtime/cluster_control_plane.hpp>
#include <dbcompiler/runtime/fabric_memory_resource.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace dbcompiler {
namespace {

struct PoolSlice final : RemoteBufferDescriptor {
  std::uint64_t pool;
  std::uint64_t offset;
  std::uint64_t bytes;
};

struct PeerPool {
  PeerPool()                           = default;
  PeerPool(PeerPool const&)            = delete;
  PeerPool& operator=(PeerPool const&) = delete;

  CUdeviceptr address{};
  std::size_t bytes{};
  GPUDeviceId device{};
  bool mapped   = false;
  bool reserved = false;

  ~PeerPool()
  {
    if (mapped) { static_cast<void>(cuMemUnmap(address, bytes)); }
    if (reserved) { static_cast<void>(cuMemAddressFree(address, bytes)); }
  }
};

void require_cuda(CUresult status, char const* operation, int rank, GPUDeviceId device)
{
  if (status == CUDA_SUCCESS) { return; }
  char const* name = nullptr;
  cuGetErrorName(status, &name);
  throw ClusterError{std::string{operation} + " for rank " + std::to_string(rank) + " GPU " +
                     std::to_string(device.value) + ": " + (name ? name : "unknown CUDA error")};
}

class VMMRemoteMemory final : public RemoteMemory {
 public:
  std::vector<std::span<std::byte>> local;
  std::vector<std::vector<std::unique_ptr<PeerPool>>> peers;

  bool supports_borrow() const override { return true; }

  void describe(void const* address,
                std::size_t bytes,
                std::vector<std::byte>& output) const override
  {
    std::uintptr_t const start = reinterpret_cast<std::uintptr_t>(address);
    for (std::size_t pool_idx = 0; pool_idx < local.size(); ++pool_idx) {
      auto const pool           = local[pool_idx];
      std::uintptr_t const base = reinterpret_cast<std::uintptr_t>(pool.data());
      if (start < base || start - base >= pool.size()) { continue; }
      std::uint64_t const offset = start - base;
      DBCOMPILER_EXPECTS(bytes && bytes <= pool.size() - offset, "Range exceeds FABRIC pool");
      ByteWriter writer{output};
      writer.write(static_cast<std::uint64_t>(pool_idx));
      writer.write(offset);
      writer.write(static_cast<std::uint64_t>(bytes));
      return;
    }
    throw LogicError{"Address outside local FABRIC pools"};
  }

  std::shared_ptr<RemoteBufferDescriptor const> deserialize_descriptor(
    std::span<std::byte const>& input) const override
  {
    ByteReader reader{input};
    auto slice    = std::make_shared<PoolSlice>();
    slice->pool   = reader.read<std::uint64_t>();
    slice->offset = reader.read<std::uint64_t>();
    slice->bytes  = reader.read<std::uint64_t>();
    input         = reader.remaining();
    return slice;
  }

  Buffer borrow(RemoteBufferDescriptor const& descriptor,
                int rank,
                std::size_t bytes,
                rmm::device_async_resource_ref mr) const override
  {
    auto const& slice = static_cast<PoolSlice const&>(descriptor);
    DBCOMPILER_EXPECTS(
      rank >= 0 && static_cast<std::size_t>(rank) < peers.size() && slice.pool < peers[rank].size(),
      "Unknown source rank or FABRIC pool");
    PeerPool const& pool = *peers[rank][slice.pool];
    DBCOMPILER_EXPECTS(bytes && bytes <= slice.bytes && slice.offset < pool.bytes &&
                         slice.bytes <= pool.bytes - slice.offset,
                       "Invalid remote FABRIC range");
    return Buffer{reinterpret_cast<void const*>(pool.address + slice.offset),
                  bytes,
                  mr,
                  MemoryLocation::remote_device(rank, pool.device)};
  }

  void read(std::span<RemoteRead const>) const override
  { throw NotImplementedError{"FABRIC exchange delivers borrowed buffers"}; }
};

}  // namespace

std::unique_ptr<RemoteMemory> map_peer_pools(ClusterControlPlane& control,
                                             std::span<std::shared_ptr<GPURuntime> const> runtimes)
{
  auto memory = std::make_unique<VMMRemoteMemory>();
  ClusterPayload metadata;
  ByteWriter writer{metadata};
  std::vector<std::string> local_gpu_models;
  local_gpu_models.reserve(runtimes.size());
  std::vector<CUmemAccessDesc> consumer_access;
  consumer_access.reserve(runtimes.size());
  writer.write(static_cast<std::uint64_t>(runtimes.size()));
  for (auto const& runtime : runtimes) {
    FabricMemoryResource const* pool = runtime->fabric_pool();
    DBCOMPILER_EXPECTS(pool, "VMM transport requires a FABRIC pool on every GPU");
    memory->local.push_back(pool->allocation());
    cudaDeviceProp properties{};
    DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&properties, runtime->device().value));
    writer.write_string(local_gpu_models.emplace_back(properties.name));
    writer.write(runtime->device().value);
    writer.write(static_cast<std::uint64_t>(pool->allocation().size()));
    writer.write(pool->fabric_handle());
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = runtime->device().value;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READ;
    consumer_access.push_back(access);
  }

  auto const blobs = control.barrier(std::vector<ClusterPayload>(control.world_size(), metadata));
  memory->peers.resize(blobs.size());
  CUDADeviceGuard const guard{runtimes.front()->device()};
  for (int rank = 0; rank < control.world_size(); ++rank) {
    if (rank == control.rank()) { continue; }
    ByteReader reader{blobs[rank]};
    std::uint64_t const peer_count = reader.read<std::uint64_t>();
    if (peer_count != runtimes.size()) {
      throw ClusterError{"VMM GPU count mismatch: rank " + std::to_string(rank) + " has " +
                         std::to_string(peer_count) + ", rank " + std::to_string(control.rank()) +
                         " has " + std::to_string(runtimes.size())};
    }
    for (std::string const& local_model : local_gpu_models) {
      std::string const peer_model = reader.read_string();
      if (peer_model != local_model) {
        throw ClusterError{"VMM GPU model mismatch: rank " + std::to_string(rank) + " has " +
                           peer_model + ", rank " + std::to_string(control.rank()) + " has " +
                           local_model};
      }
      PeerPool& pool = *memory->peers[rank].emplace_back(std::make_unique<PeerPool>());
      pool.device    = GPUDeviceId{reader.read<int>()};
      pool.bytes     = reader.read<std::uint64_t>();
      auto fabric    = reader.read<CUmemFabricHandle>();
      require_cuda(cuMemAddressReserve(&pool.address, pool.bytes, 0, 0, 0),
                   "cuMemAddressReserve",
                   rank,
                   pool.device);
      pool.reserved = true;
      CUmemGenericAllocationHandle handle{};
      require_cuda(cuMemImportFromShareableHandle(&handle, &fabric, CU_MEM_HANDLE_TYPE_FABRIC),
                   "cuMemImportFromShareableHandle",
                   rank,
                   pool.device);
      CUresult const status  = cuMemMap(pool.address, pool.bytes, 0, handle, 0);
      pool.mapped            = status == CUDA_SUCCESS;
      CUresult const release = cuMemRelease(handle);
      require_cuda(status, "cuMemMap", rank, pool.device);
      require_cuda(release, "cuMemRelease", rank, pool.device);
      require_cuda(
        cuMemSetAccess(pool.address, pool.bytes, consumer_access.data(), consumer_access.size()),
        "cuMemSetAccess for imported pool",
        rank,
        pool.device);
    }
    DBCOMPILER_EXPECTS(reader.empty(), "Trailing FABRIC pool metadata");
  }
  control.barrier();
  return memory;
}
}  // namespace dbcompiler
