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

#include "host_memory_location.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/memory_location.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <shared_mutex>

namespace dbcompiler {

namespace {

struct HostRange {
  std::size_t bytes;
  CpuNumaNodeId node;
};

struct HostRanges {
  std::shared_mutex mutex;
  std::map<std::uintptr_t, HostRange> ranges;
};

// `host_ranges` is a process-wide registry for each allocation's start address to its size and
// node. It is filled by THPHostMemoryResource only, when it's bound to a single NUMA node.
HostRanges& host_ranges()
{
  static HostRanges ranges;
  return ranges;
}

MemoryLocation host_pointer_location(void const* pointer)
{
  HostRanges& registry = host_ranges();
  std::shared_lock const lock{registry.mutex};
  std::uintptr_t const address = reinterpret_cast<std::uintptr_t>(pointer);
  auto entry                   = registry.ranges.upper_bound(address);
  if (entry != registry.ranges.begin()) {
    --entry;
    if (address - entry->first < entry->second.bytes) {
      return MemoryLocation::host(entry->second.node);
    }
  }
  return MemoryLocation::host();
}

}  // namespace

void detail::register_host_memory(void* pointer, std::size_t bytes, CpuNumaNodeId node)
{
  HostRanges& registry = host_ranges();
  std::unique_lock const lock{registry.mutex};
  bool const inserted =
    registry.ranges.emplace(reinterpret_cast<std::uintptr_t>(pointer), HostRange{bytes, node})
      .second;
  DBCOMPILER_EXPECTS(inserted, "Host allocation range is already registered");
}

void detail::unregister_host_memory(void* pointer) noexcept
{
  HostRanges& registry = host_ranges();
  std::unique_lock const lock{registry.mutex};
  registry.ranges.erase(reinterpret_cast<std::uintptr_t>(pointer));
}

MemoryLocation MemoryLocation::host(std::optional<CpuNumaNodeId> node)
{
  DBCOMPILER_EXPECTS(!node.has_value() || node->value >= 0,
                     "MemoryLocation: CPU NUMA node ID must be nonnegative");
  return {Kind::host, node.has_value() ? node->value : -1};
}

MemoryLocation MemoryLocation::device(GPUDeviceId device)
{
  DBCOMPILER_EXPECTS(device.value >= 0, "MemoryLocation: CUDA device ID must be nonnegative");
  return {Kind::device, device.value};
}

MemoryLocation pointer_memory_location(void const* pointer)
{
  if (pointer == nullptr) { return {}; }
  cudaPointerAttributes attributes{};
  DBCOMPILER_CUDA_TRY(cudaPointerGetAttributes(&attributes, pointer));
  switch (attributes.type) {
    case cudaMemoryTypeDevice: return MemoryLocation::device(GPUDeviceId{attributes.device});
    case cudaMemoryTypeHost:
    case cudaMemoryTypeUnregistered: return host_pointer_location(pointer);
    case cudaMemoryTypeManaged:
      throw NotImplementedError{"Managed memory has no fixed buffer placement"};
    default: throw NotImplementedError{"Unsupported CUDA pointer memory type"};
  }
}

}  // namespace dbcompiler
