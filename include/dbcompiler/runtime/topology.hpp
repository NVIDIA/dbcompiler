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

/**
 * @brief A CPU-bearing Linux NUMA node with host memory.
 */
struct CpuNumaNode {
  CpuNumaNodeId id;
  std::vector<int> cpus;
  std::size_t memory_bytes;
};

/**
 * @brief Host memory topology. CPU-less nodes, such as GPU HBM nodes, are excluded from nodes.
 */
struct CpuNumaTopology {
  std::vector<CpuNumaNode> nodes;

  // node_mask_bit_count covers all possible Linux NUMA IDs, including offline and CPU-less nodes,
  // so it can size masks for NUMA allocation policies even when IDs have gaps.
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

/**
 * @brief A visible GPU and its closest CPU NUMA node, when the driver reports one.
 */
struct GPUDeviceTopology {
  GPUDeviceId id;
  std::optional<CpuNumaNodeId> host_numa_node;
  std::size_t memory_bytes;
};

/**
 * @brief A snapshot of this machine's CPU NUMA nodes and visible GPUs, including how the GPUs are
 * connected to each other.
 *
 * The runtime uses the topology to place work and memory. It checks that a set of GPUs can access
 * each other's memory before running a query across them. It finds the CPU NUMA node nearest each
 * GPU, so that the GPU's worker threads and host buffers stay local to it. It also looks up which
 * GPU pairs share NVLink to decide how exchanges move data between them.
 *
 * GPUs are identified by their CUDA device ordinals in this process. A topology is immutable once
 * constructed, so threads may share one.
 */
class MachineTopology {
 public:
  /**
   * @brief Builds a topology from explicit data.
   *
   * @param[in] cpu_topology CPU NUMA nodes of the machine.
   * @param[in] gpus         GPUs of the machine. Their IDs must be nonnegative and distinct. This
   *                         order is the row and column order of both matrices.
   * @param[in] peer_access  Square matrix of peer capability. Entry `[i][j]` is true when GPU `i`
   *                         can access memory owned by GPU `j`. It may be asymmetric.
   * @param[in] nvlink       Square matrix of NVLink connections. Entry `[i][j]` is true when GPUs
   *                         `i` and `j` are connected by NVLink. It must be symmetric with a false
   *                         diagonal. Empty means that no pair is connected.
   *
   * @throw LogicError if a GPU ID is negative or repeated, a matrix has the wrong shape, or
   *        `nvlink` is asymmetric or connects a GPU to itself.
   */
  MachineTopology(CpuNumaTopology cpu_topology,
                  std::vector<GPUDeviceTopology> gpus,
                  std::vector<std::vector<bool>> peer_access,
                  std::vector<std::vector<bool>> nvlink = {});

  /**
   * @brief Discovers this machine's CPU NUMA nodes and every visible CUDA device.
   *
   * GPUs are listed in CUDA ordinal order. A GPU has no nearest CPU NUMA node when the driver does
   * not report one, and the CPU topology is empty when Linux exposes no NUMA information. NVLink
   * connections come from NVML, which is queried only when more than one GPU is visible. Because
   * the wiring cannot change while the process runs and initializing NVML is slow, NVML is queried
   * only on the first call in the process. The current CUDA device is left unchanged.
   *
   * @return The discovered topology.
   *
   * @throw SystemError if the Linux NUMA information is malformed or unreadable, or if NVML cannot
   *        report the link between two visible GPUs.
   * @throw CUDAError if CUDA cannot report a device's properties or peer capability.
   */
  [[nodiscard]] static MachineTopology discover();

  /**
   * @brief Returns the CPU NUMA nodes that have CPUs.
   *
   * @return The CPU topology, excluding CPU-less nodes such as GPU memory nodes.
   */
  [[nodiscard]] CpuNumaTopology const& cpu_topology() const { return cpu_topology_; }

  /**
   * @brief Returns the GPUs of this topology.
   */
  [[nodiscard]] std::vector<GPUDeviceTopology> const& gpus() const { return gpus_; }

  /**
   * @brief Lists the GPUs whose nearest CPU NUMA node is `node`.
   */
  [[nodiscard]] std::vector<GPUDeviceId> gpus_near(CpuNumaNodeId node) const;

  /**
   * @brief Returns the CPU NUMA node nearest a GPU, as reported by the CUDA driver.
   *
   * The node is not guaranteed to appear in `cpu_topology()`, for example when Linux exposes no
   * NUMA information.
   *
   * @param[in] device GPU to look up.
   *
   * @return The nearest node, or no value when the driver does not report one.
   *
   * @throw LogicError if `device` is not part of this topology.
   */
  [[nodiscard]] std::optional<CpuNumaNodeId> host_node(GPUDeviceId device) const;

  /**
   * @brief Reports whether the hardware lets one GPU access memory owned by another.
   *
   * This is capability, not permission. Before kernels on `accessing_device` can read an allocation
   * on `owning_device`, access must still be enabled, which `GPURuntime::create_group` does for the
   * memory pools it creates. Capability can differ by direction. In a discovered topology, a GPU
   * can always access its own memory.
   *
   * @param[in] accessing_device GPU whose kernels would access the memory.
   * @param[in] owning_device    GPU that owns the memory.
   *
   * @return True if `accessing_device` can access memory owned by `owning_device`.
   *
   * @throw LogicError if either GPU is not part of this topology.
   */
  [[nodiscard]] bool can_access_peer(GPUDeviceId accessing_device, GPUDeviceId owning_device) const;

  /**
   * @brief Reports whether two GPUs are connected by NVLink.
   *
   * Reading another GPU's memory in place is cheap over NVLink and slow over PCIe, so exchange
   * delivery uses this to decide whether a receiver borrows a chunk or copies it. The relation is
   * symmetric, and a GPU is never connected to itself.
   *
   * @param[in] first_device  One GPU.
   * @param[in] second_device The other GPU.
   *
   * @return True if the GPUs are distinct and connected by NVLink.
   *
   * @throw LogicError if either GPU is not part of this topology.
   */
  [[nodiscard]] bool nvlink_connected(GPUDeviceId first_device, GPUDeviceId second_device) const;

  /**
   * @brief Checks that every pair of selected GPUs can access each other's memory.
   *
   * Multi-GPU execution reads and copies memory directly between GPUs, so a GPU selection must pass
   * this check before it is used. Like `can_access_peer`, this checks capability only. Access must
   * still be enabled when the GPUs' memory pools are created.
   *
   * @param[in] selected_devices GPUs to check. Must be nonempty, contain no duplicates, and name
   *                             only GPUs in this topology.
   *
   * @throw LogicError if `selected_devices` is empty, repeats a GPU, or names a GPU that is not
   *        part of this topology.
   * @throw NotImplementedError if a pair of selected GPUs lacks peer capability in either
   *        direction.
   */
  void require_mutual_peer_access(std::span<GPUDeviceId const> selected_devices) const;

 private:
  [[nodiscard]] std::size_t device_index(GPUDeviceId device) const;

  CpuNumaTopology cpu_topology_;
  std::vector<GPUDeviceTopology> gpus_;
  std::vector<std::vector<bool>> peer_access_;
  std::vector<std::vector<bool>> nvlink_;
};

}  // namespace dbcompiler
