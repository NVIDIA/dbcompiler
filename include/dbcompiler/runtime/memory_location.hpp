/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <optional>

namespace dbcompiler {

/// CUDA device ordinal in this process.
/// GPUDeviceId::value uses the same numbering as cudaGetDevice and cudaSetDevice.
struct GPUDeviceId {
  int value;
  bool operator==(GPUDeviceId const&) const = default;
};

/// Physical Linux NUMA node ID for CPU host memory.
struct CpuNumaNodeId {
  int value;
  bool operator==(CpuNumaNodeId const&) const = default;
};

/**
 * @brief Physical placement of a buffer, independent of its allocator and accessibility.
 *
 * Host storage may have no established NUMA home. This includes allocations whose policy permits
 * several CPU nodes. Empty buffers have no location.
 */
class MemoryLocation {
 public:
  enum class Kind { empty, host, device, remote_device };

  /**
   * @brief Constructs the location of an empty buffer.
   *
   * Its kind is `Kind::empty`, and it has neither a GPU nor a NUMA node.
   */
  MemoryLocation() = default;

  /**
   * @brief Describes storage in host memory.
   *
   * @param[in] node CPU NUMA node the storage is guaranteed to reside on. Omit it when no single
   *                 node is guaranteed, for example when the allocation's policy permits several.
   *
   * @return A host location.
   *
   * @throw LogicError if `node` is negative.
   */
  [[nodiscard]] static MemoryLocation host(std::optional<CpuNumaNodeId> node = std::nullopt);

  /**
   * @brief Describes storage in the memory of a CUDA device.
   *
   * @param[in] device GPU that owns the storage.
   *
   * @return A device location.
   *
   * @throw LogicError if `device` is negative.
   */
  [[nodiscard]] static MemoryLocation device(GPUDeviceId device);

  /**
   * @brief Describes a read-only mapping of GPU `device` in the publishing rank `rank`.
   *
   * @throw LogicError if either the rank or the device ordinal is negative.
   */
  [[nodiscard]] static MemoryLocation remote_device(int rank, GPUDeviceId device);

  /**
   * @brief Reports whether the storage is empty, in host memory, or on a GPU.
   *
   * @return The kind of this location.
   */
  [[nodiscard]] Kind kind() const { return kind_; }

  /**
   * @brief Returns the owning GPU's ordinal in this process, if applicable.
   *
   * @return The GPU for a local device location, or std::nullopt for remote, host, or empty
   * storage.
   */
  [[nodiscard]] std::optional<GPUDeviceId> device_id() const
  { return kind_ == Kind::device ? std::optional{GPUDeviceId{resource_id_}} : std::nullopt; }

  /**
   * @brief Returns the CPU NUMA node that host storage is guaranteed to reside on.
   *
   * @return The node given to `host`. No value for a host location without a guaranteed node, or
   *         for an empty or device location.
   */
  [[nodiscard]] std::optional<CpuNumaNodeId> numa_node_id() const
  {
    return kind_ == Kind::host && resource_id_ >= 0 ? std::optional{CpuNumaNodeId{resource_id_}}
                                                    : std::nullopt;
  }

  /**
   * @brief Checks whether two locations describe the same placement.
   *
   * @param[in] other Location to compare with.
   *
   * @return True if both have the same kind and name the same GPU or NUMA node. Two host locations
   *         without a guaranteed node are equal. Remote device locations must match both the
   *         publishing rank and its GPU ordinal.
   */
  bool operator==(MemoryLocation const& other) const = default;

 private:
  MemoryLocation(Kind kind, int resource_id, int rank = -1)
    : rank_(rank), kind_(kind), resource_id_(resource_id)
  {
  }

  int rank_        = -1;
  Kind kind_       = Kind::empty;
  int resource_id_ = -1;
};

/**
 * @brief Looks up where the storage containing `pointer` resides.
 *
 * The pointer may point anywhere inside an allocation. For device memory, the location names the
 * GPU that owns the allocation, regardless of the currently selected GPU. Host memory has a NUMA
 * node only when the pointer lies inside a live allocation from an engine host resource bound to
 * one node. Other host memory, pinned or pageable, has no NUMA node, even if the operating system
 * placed it on one.
 *
 * @param[in] pointer Pointer to look up. May be null.
 *
 * @return The location of the storage, or an empty location for a null pointer.
 *
 * @throw NotImplementedError for managed memory, which has no fixed placement in this model.
 * @throw CUDAError if CUDA cannot identify the pointer.
 */
[[nodiscard]] MemoryLocation pointer_memory_location(void const* pointer);

}  // namespace dbcompiler
