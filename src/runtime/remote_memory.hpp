/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/memory_location.hpp>
#include <dbcompiler/table/buffer.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace dbcompiler {

class ClusterControlPlane;
class GPURuntime;

/// Backend-specific description of a buffer in another process. It does not own the buffer.
class RemoteBufferDescriptor {
 public:
  virtual ~RemoteBufferDescriptor() = default;
};

/// Reads a whole buffer of another process into this process's registered memory.
struct RemoteRead {
  RemoteBufferDescriptor const& source;
  void* destination;
  MemoryLocation destination_location;
  std::size_t bytes;
};

/**
 * @brief How one process lets other processes read its memory, and reads theirs.
 *
 * Multi-node exchange uses this to announce the buffers of a chunk to the rank that will read
 * it, and to read buffers that other ranks announced. NIXL implements it over the memory pools
 * that each rank registers once at startup. The VMM transport maps peer pools once and returns
 * views whose lifetime is bounded by the producer's lease.
 */
class RemoteMemory {
 public:
  virtual ~RemoteMemory() = default;

  /** @brief Whether a receiver can consume mapped buffers directly. */
  [[nodiscard]] virtual bool supports_borrow() const { return false; }

  /**
   * @brief Returns a read-only view valid through the remote publication lease.
   *
   * Pass a descriptor returned by this transport's deserialize_descriptor() and the rank that
   * published it as `source_rank`. VMM pool indices are local to the publishing rank.
   *
   * The view's location() names `source_rank`, where the bytes stay. Its memory_resource() is
   * `mr`, because the source rank's pool has no resource in this process.
   */
  [[nodiscard]] virtual Buffer borrow(RemoteBufferDescriptor const& descriptor,
                                      int source_rank,
                                      std::size_t bytes,
                                      rmm::device_async_resource_ref mr) const
  { throw NotImplementedError{"Transport does not support mapped buffers"}; }

  /**
   * @brief Appends a serialized descriptor for the range `[address, address + bytes)`.
   *
   * @throw LogicError if the range is empty or does not lie inside memory this process
   *        registered for reading by others.
   */
  virtual void describe(void const* address,
                        std::size_t bytes,
                        std::vector<std::byte>& output) const = 0;

  /**
   * @brief Deserializes the buffer descriptor written by describe() in the source process.
   *
   * The descriptor is read from the front of `input`, and `input` is advanced past it.
   */
  [[nodiscard]] virtual std::shared_ptr<RemoteBufferDescriptor const> deserialize_descriptor(
    std::span<std::byte const>& input) const = 0;

  /**
   * @brief Reads every buffer in `reads` and returns once all of their bytes are in place.
   *
   * Each source must come from deserialize_descriptor(). Each destination must lie in registered
   * memory and be ready to be written before the call because host-posted reads are unordered
   * with respect to CUDA streams.
   *
   * @throw NotImplementedError if called on the VMM transport. Use borrow() for mapped buffers.
   * @throw An implementation-defined exception if any read failed. No read is still writing to a
   *        destination when the call returns or throws.
   */
  virtual void read(std::span<RemoteRead const> reads) const = 0;
};

/** @brief Exchanges FABRIC pool handles and maps peer memory for direct read-only GPU access. */
std::unique_ptr<RemoteMemory> map_peer_pools(ClusterControlPlane& control,
                                             std::span<std::shared_ptr<GPURuntime> const> runtimes);

}  // namespace dbcompiler
