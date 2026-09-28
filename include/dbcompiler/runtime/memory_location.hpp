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

#include <optional>

namespace dbcompiler {

/// CUDA device ordinal in this process. It is independent of Linux NUMA node IDs.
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
 * several CPU nodes. Empty buffers have no location. Placement does not imply readiness or
 * ownership.
 */
class MemoryLocation {
 public:
  enum class Kind { empty, host, device };

  MemoryLocation() = default;

  /// Describes host storage, optionally with a guaranteed CPU NUMA home.
  [[nodiscard]] static MemoryLocation host(std::optional<CpuNumaNodeId> node = std::nullopt);

  /// Describes storage on the given CUDA device.
  [[nodiscard]] static MemoryLocation device(GPUDeviceId device);

  [[nodiscard]] Kind kind() const { return kind_; }

  /// Returns the owning GPU for device storage, otherwise no value.
  [[nodiscard]] std::optional<GPUDeviceId> device_id() const
  { return kind_ == Kind::device ? std::optional{GPUDeviceId{resource_id_}} : std::nullopt; }

  /// Returns a guaranteed CPU NUMA home, otherwise no value.
  [[nodiscard]] std::optional<CpuNumaNodeId> numa_node_id() const
  {
    return kind_ == Kind::host && resource_id_ >= 0 ? std::optional{CpuNumaNodeId{resource_id_}}
                                                    : std::nullopt;
  }

  bool operator==(MemoryLocation const&) const = default;

 private:
  MemoryLocation(Kind kind, int resource_id) : kind_(kind), resource_id_(resource_id) {}

  Kind kind_       = Kind::empty;
  int resource_id_ = -1;
};

/**
 * @brief Identifies storage when importing a pointer or wrapping a new allocation.
 *
 * Device IDs come from the allocation, regardless of the currently selected GPU. Registered and
 * ordinary host pointers have an unspecified NUMA home unless they belong to a live allocation
 * from a node-bound engine host resource. A null pointer has no location.
 *
 * @throw NotImplementedError for managed memory, which has no fixed placement in this model.
 * @throw CUDAError if CUDA cannot identify the pointer.
 */
[[nodiscard]] MemoryLocation pointer_memory_location(void const* pointer);

}  // namespace dbcompiler
