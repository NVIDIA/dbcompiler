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
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace dbcompiler {

/// A CPU-bearing Linux NUMA node with host memory.
struct CpuNumaNode {
  CpuNumaNodeId id;
  std::vector<int> cpus;
  std::size_t memory_bytes;
};

/**
 * @brief Host memory topology. CPU-less nodes, such as GPU HBM nodes, are excluded from nodes.
 *
 * node_mask_bit_count covers all possible Linux NUMA IDs, including offline and CPU-less nodes,
 * so it can size masks for NUMA allocation policies even when IDs have gaps.
 */
struct CpuNumaTopology {
  std::vector<CpuNumaNode> nodes;
  unsigned long node_mask_bit_count = 0;

  [[nodiscard]] std::size_t memory_bytes() const;
};

/**
 * @brief Reads CPU sets and memory capacity from Linux NUMA sysfs.
 *
 * The optional root supports alternate sysfs mounts and topology fixtures. A missing root yields
 * an empty topology. Malformed or unreadable node information throws SystemError.
 */
[[nodiscard]] CpuNumaTopology discover_cpu_numa_topology(
  std::filesystem::path const& node_root = "/sys/devices/system/node");

/// A visible GPU and its closest CPU NUMA node, when the driver reports one.
struct GPUDeviceTopology {
  GPUDeviceId id;
  std::optional<CpuNumaNodeId> host_numa_node;
  std::size_t memory_bytes;
};

/**
 * @brief Machine topology used to validate resource selection before execution.
 *
 * Peer capabilities are directed: a row describes the accessing GPU and a column the GPU owning
 * the memory. Capability does not enable access to allocations or memory pools.
 */
class MachineTopology {
 public:
  /// Constructs a snapshot from discovered data or a synthetic topology.
  MachineTopology(CpuNumaTopology cpu_topology,
                  std::vector<GPUDeviceTopology> gpus,
                  std::vector<std::vector<bool>> peer_access);

  /// Discovers visible CUDA devices and host topology without changing the current CUDA device.
  [[nodiscard]] static MachineTopology discover();

  [[nodiscard]] CpuNumaTopology const& cpu_topology() const { return cpu_topology_; }
  [[nodiscard]] std::vector<GPUDeviceTopology> const& gpus() const { return gpus_; }

  /// Returns GPUs whose reported nearest host node matches node.
  [[nodiscard]] std::vector<GPUDeviceId> gpus_near(CpuNumaNodeId node) const;

  /// Returns the GPU’s reported CPU home, if known.
  [[nodiscard]] std::optional<CpuNumaNodeId> host_node(GPUDeviceId device) const;

  /// Reports hardware support, independently of current pool access permissions.
  [[nodiscard]] bool can_access_peer(GPUDeviceId accessing_device, GPUDeviceId owning_device) const;

  /**
   * @brief Requires mutual peer capability for every selected GPU pair.
   *
   * Selection must be nonempty, contain no duplicates, and refer to visible devices.
   * Unsupported pairs throw NotImplementedError. Invalid selections throw LogicError.
   * Allocation access must still be enabled when the selected devices' pools are created.
   */
  void require_mutual_peer_access(std::span<GPUDeviceId const> selected_devices) const;

 private:
  [[nodiscard]] std::size_t device_index(GPUDeviceId device) const;

  CpuNumaTopology cpu_topology_;
  std::vector<GPUDeviceTopology> gpus_;
  std::vector<std::vector<bool>> peer_access_;
};

}  // namespace dbcompiler
