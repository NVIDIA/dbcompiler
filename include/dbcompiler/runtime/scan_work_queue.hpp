/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

/**
 * @brief A fixed list of scan partitions that concurrent callers claim one at a time.
 *
 * Partitions are handed out in list order, and each one goes to exactly one caller. In a table
 * scan, they name catalog partitions of an in-memory table or row groups of a file-backed table.
 */
class ScanWorkQueue {
 public:
  /**
   * @brief Creates a queue that hands out `partitions` in order.
   *
   * @param[in] partitions Indices of the partitions to scan. May be empty.
   */
  explicit ScanWorkQueue(std::vector<SizeType> partitions);

  /**
   * @brief Claims the next partition that no caller has claimed yet.
   *
   * Safe to call from several threads at once.
   *
   * @return The claimed partition index, or `std::nullopt` once every partition has been claimed.
   */
  [[nodiscard]] std::optional<SizeType> claim();

  /**
   * @brief Returns whether some partition has not been claimed yet.
   *
   * Another thread can claim the remaining partitions right after this returns `true`, so callers
   * must still handle an empty result from `claim()`. A `false` result is final.
   *
   * @return `true` if at least one partition is still unclaimed.
   */
  [[nodiscard]] bool has_more() const;

 private:
  std::vector<SizeType> partitions_;
  std::atomic<std::size_t> next_{0};
};

/**
 * @brief Assigns scan partitions to GPUs.
 *
 * Every participating GPU gets one queue, which all scan instances on that GPU share. Host
 * partitions are assigned round-robin among the participating GPUs at their CPU NUMA node. Device
 * inputs stay on their owning GPU. A GPU's queue hands out its host partitions first, then its
 * device partitions, and no GPU claims another GPU's partitions.
 *
 * In a run that spans several processes, every process registers the same files, and process
 * `rank` of `num_ranks` keeps only the row groups whose index modulo `num_ranks` is `rank`, so
 * each process reads its own share. An in-memory table holds data that only its own process
 * loaded, so every process scans all of its partitions.
 */
class ScanWorkAssignment {
 public:
  /**
   * @brief Assigns the partitions of `table_name` to `devices` and creates one queue per GPU.
   *
   * Each process constructs its own assignment over its own GPUs, so the processes of a run may
   * pass different device lists. Which process scans which row group depends only on `rank` and
   * `num_ranks`, so every process must pass the same `num_ranks`.
   *
   * @param[in] catalog    Catalog that holds the table.
   * @param[in] table_name Registered table to scan, in-memory or file-backed.
   * @param[in] devices    This process's GPUs that run the scan, without repeats.
   * @param[in] topology   Machine topology, which gives each GPU's CPU NUMA node.
   * @param[in] rank       This process's index among the processes that scan the table. Only a
   *                       file-backed table uses it.
   * @param[in] num_ranks  Number of processes that scan the table. Only a file-backed table uses
   *                       it.
   *
   * @throw LogicError if the table is not registered, `devices` is empty or repeats a GPU, `rank`
   *        is not below `num_ranks`, or the table has more partitions than `SizeType` can count.
   * @throw NotImplementedError if some partition cannot be scanned by a GPU near its storage. That
   *        happens when a GPU that would receive row groups has no known CPU NUMA node, or when an
   *        in-memory partition has host buffers on an unknown node, has device buffers on a GPU
   *        outside `devices`, keeps its host buffers on another node than the GPU that holds its
   *        device buffers, or has host buffers on a node that no GPU in `devices` is attached to.
   */
  ScanWorkAssignment(Catalog const& catalog,
                     std::string const& table_name,
                     std::span<GPUDeviceId const> devices,
                     MachineTopology const& topology,
                     SizeType rank      = 0,
                     SizeType num_ranks = 1);

  /**
   * @brief Returns the queue of `device`, which every scan instance on that GPU shares.
   *
   * @param[in] device A GPU passed to the constructor.
   *
   * @return The GPU's queue. It is empty if no partition was assigned to the GPU.
   *
   * @throw LogicError if `device` does not take part in this assignment.
   */
  [[nodiscard]] std::shared_ptr<ScanWorkQueue> for_device(GPUDeviceId device) const;

 private:
  std::map<int, std::shared_ptr<ScanWorkQueue>> queues_;  ///< Keyed by GPU ID.
};

/// Creates a fresh single-GPU assignment for a standalone scan on the current device and returns
/// that GPU's queue, which covers every partition of the table.
[[nodiscard]] std::shared_ptr<ScanWorkQueue> local_scan_work_queue(Catalog const& catalog,
                                                                   std::string const& table_name);

}  // namespace dbcompiler
