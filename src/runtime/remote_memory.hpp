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

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace dbcompiler {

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
 * that each rank registers once at startup. Keeping the exchange behind this interface lets a
 * later backend, such as one that maps another node's memory over a multi-node NVLink fabric,
 * replace NIXL without changing how chunks are announced or consumed.
 */
class RemoteMemory {
 public:
  virtual ~RemoteMemory() = default;

  /**
   * @brief Appends an encoding of `[address, address + bytes)` that another process can decode.
   *
   * @throw LogicError if the range is empty or does not lie inside memory this process
   *        registered for reading by others.
   */
  virtual void describe(void const* address,
                        std::size_t bytes,
                        std::vector<std::byte>& output) const = 0;

  /**
   * @brief Decodes a descriptor that describe() wrote in another process.
   *
   * The descriptor is read from the front of `input`, and `input` is advanced past it.
   */
  [[nodiscard]] virtual std::shared_ptr<RemoteBufferDescriptor const> decode(
    std::span<std::byte const>& input) const = 0;

  /**
   * @brief Reads every buffer in `reads` and returns once all of their bytes are in place.
   *
   * Each source must come from decode(), and each destination must lie in memory that this
   * process registered. The reads are posted from the host and are not ordered on any CUDA
   * stream, so every destination must be ready to be written before the call.
   *
   * @throw An implementation-defined exception if any read failed. No read is still writing to a
   *        destination when the call returns or throws.
   */
  virtual void read(std::span<RemoteRead const> reads) const = 0;
};

}  // namespace dbcompiler
