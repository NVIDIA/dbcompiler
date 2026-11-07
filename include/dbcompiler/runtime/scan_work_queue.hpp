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

#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/types.hpp>

#include <atomic>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace dbcompiler {
class Catalog;

/// Shared partition list and claim cursor for one logical scan at one memory location.
/// Exhaustion means that all partitions were assigned, not that GPU work has completed.
class ScanWorkQueue {
 public:
  explicit ScanWorkQueue(std::vector<SizeType> partitions);
  [[nodiscard]] std::optional<SizeType> claim();
  [[nodiscard]] bool has_more() const;

 private:
  std::vector<SizeType> partitions_;
  std::atomic<std::size_t> next_{0};
};

/// One scan instance's host and device-input queues, shared only with instances on the same GPU.
class ScanWork {
 public:
  explicit ScanWork(std::vector<std::shared_ptr<ScanWorkQueue>> queues);
  [[nodiscard]] std::optional<SizeType> claim() const;
  [[nodiscard]] bool has_more() const;

 private:
  std::vector<std::shared_ptr<ScanWorkQueue>> queues_;
};

/**
 * @brief Validates input coverage and assigns scan partitions to GPUs for one query run.
 *
 * Host partitions are assigned round-robin among participating GPUs at their CPU NUMA node, in
 * the supplied device order. Device inputs remain on their owning GPU. Instances on the same GPU
 * share queues, but GPUs never claim another GPU's assigned partitions. Construct a new assignment
 * for every logical scan and every execution.
 *
 * In a run that spans several processes, every process registers the same files, and process
 * `rank` of `num_ranks` keeps only the row groups whose index modulo `num_ranks` is `rank`, so
 * each process reads its own share. An in-memory table holds data that only its own process
 * loaded, so every process scans all of its partitions.
 */
class ScanWorkAssignment {
 public:
  ScanWorkAssignment(Catalog const& catalog,
                     std::string const& table_name,
                     std::span<GPUDeviceId const> devices,
                     MachineTopology const& topology,
                     SizeType rank      = 0,
                     SizeType num_ranks = 1);
  [[nodiscard]] ScanWork for_device(GPUDeviceId device) const;

 private:
  std::map<int, std::optional<CpuNumaNodeId>> homes_;
  std::map<int, std::shared_ptr<ScanWorkQueue>> host_queues_;  ///< Host work keyed by GPU ID.
  std::map<int, std::shared_ptr<ScanWorkQueue>> device_queues_;
};

/// Creates a fresh single-GPU assignment for standalone scan operators on the current device.
[[nodiscard]] ScanWork local_scan_work(Catalog const& catalog, std::string const& table_name);
}  // namespace dbcompiler
