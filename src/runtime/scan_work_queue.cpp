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

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/scan_work_queue.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace dbcompiler {
ScanWorkQueue::ScanWorkQueue(std::vector<SizeType> partitions) : partitions_{std::move(partitions)}
{
}
std::optional<SizeType> ScanWorkQueue::claim()
{
  std::size_t const next = next_.fetch_add(1, std::memory_order_relaxed);
  if (next >= partitions_.size()) { return std::nullopt; }
  return partitions_[next];
}
bool ScanWorkQueue::has_more() const
{ return next_.load(std::memory_order_relaxed) < partitions_.size(); }
ScanWork::ScanWork(std::vector<std::shared_ptr<ScanWorkQueue>> queues) : queues_{std::move(queues)}
{
  for (auto const& queue : queues_) {
    DBCOMPILER_EXPECTS(queue != nullptr, "Null scan queue");
  }
}
std::optional<SizeType> ScanWork::claim() const
{
  for (auto const& queue : queues_) {
    if (auto const partition = queue->claim()) { return partition; }
  }
  return std::nullopt;
}
bool ScanWork::has_more() const
{
  return std::any_of(
    queues_.begin(), queues_.end(), [](auto const& queue) { return queue->has_more(); });
}

ScanWorkAssignment::ScanWorkAssignment(Catalog const& catalog,
                                       std::string const& table_name,
                                       std::span<GPUDeviceId const> devices,
                                       MachineTopology const& topology,
                                       SizeType rank,
                                       SizeType num_ranks)
{
  DBCOMPILER_EXPECTS(!devices.empty(), "A scan requires at least one GPU");
  DBCOMPILER_EXPECTS(num_ranks > 0 && rank < num_ranks, "Invalid scan rank");
  for (GPUDeviceId device : devices) {
    DBCOMPILER_EXPECTS(homes_.emplace(device.value, topology.host_node(device)).second,
                       "Duplicate GPU in scan assignment");
  }
  std::map<int, std::vector<SizeType>> host_partitions;
  std::map<int, std::vector<SizeType>> device_partitions;
  if (catalog.is_file_backed(table_name)) {
    auto const& groups = catalog.get_file_metadata(table_name).row_groups;
    DBCOMPILER_EXPECTS(groups.size() <= std::numeric_limits<SizeType>::max(),
                       "Too many file scan partitions");
    std::size_t local_idx = 0;
    for (std::size_t partition_idx = rank; partition_idx < groups.size();
         partition_idx += num_ranks, ++local_idx) {
      auto const home = homes_.at(devices[local_idx % devices.size()].value);
      DBCOMPILER_EXPECTS(
        home.has_value(), "File scan requires a known CPU NUMA home", NotImplementedError);
      host_partitions[home->value].push_back(static_cast<SizeType>(partition_idx));
    }
  } else {
    auto const& placements = catalog.get_partition_placements(table_name);
    DBCOMPILER_EXPECTS(placements.size() <= std::numeric_limits<SizeType>::max(),
                       "Too many input partitions");
    for (std::size_t partition_idx = 0; partition_idx < placements.size(); ++partition_idx) {
      CatalogPartitionPlacement const& placement = placements[partition_idx];
      DBCOMPILER_EXPECTS(!placement.has_unknown_host,
                         "Table scan requires host buffers with a known CPU NUMA home. "
                         "Load or copy input into a node-bound host pool.",
                         NotImplementedError);
      if (placement.device.has_value()) {
        auto const found = homes_.find(placement.device->value);
        DBCOMPILER_EXPECTS(found != homes_.end(),
                           "Table scan input is on another GPU. "
                           "Load device input on a participating GPU.",
                           NotImplementedError);
        DBCOMPILER_EXPECTS(!placement.host_node.has_value() || found->second == placement.host_node,
                           "Mixed input requires a GPU near its host buffers",
                           NotImplementedError);
        device_partitions[placement.device->value].push_back(static_cast<SizeType>(partition_idx));
      } else if (placement.host_node.has_value()) {
        bool const covered = std::any_of(homes_.begin(), homes_.end(), [&](auto const& entry) {
          return entry.second == placement.host_node;
        });
        DBCOMPILER_EXPECTS(covered,
                           "Table scan GPU assignment does not cover CPU NUMA node " +
                             std::to_string(placement.host_node->value),
                           NotImplementedError);
        host_partitions[placement.host_node->value].push_back(static_cast<SizeType>(partition_idx));
      } else {
        device_partitions[devices.front().value].push_back(static_cast<SizeType>(partition_idx));
      }
    }
  }
  for (auto& [node, partitions] : host_partitions) {
    std::vector<GPUDeviceId> local_devices;
    for (GPUDeviceId device : devices) {
      if (homes_.at(device.value) == CpuNumaNodeId{node}) { local_devices.push_back(device); }
    }
    // Reserve each GPU's share before workers start claiming, including scans that only buffer
    // input and defer their GPU work until finalization.
    for (std::size_t device_idx = 0; device_idx < local_devices.size(); ++device_idx) {
      std::vector<SizeType> assigned;
      for (std::size_t partition_idx = device_idx; partition_idx < partitions.size();
           partition_idx += local_devices.size()) {
        assigned.push_back(partitions[partition_idx]);
      }
      host_queues_.emplace(local_devices[device_idx].value,
                           std::make_shared<ScanWorkQueue>(std::move(assigned)));
    }
  }
  for (auto& [device, partitions] : device_partitions) {
    device_queues_.emplace(device, std::make_shared<ScanWorkQueue>(std::move(partitions)));
  }
}

ScanWork ScanWorkAssignment::for_device(GPUDeviceId device) const
{
  auto const selected = homes_.find(device.value);
  DBCOMPILER_EXPECTS(selected != homes_.end(), "GPU does not participate in this scan");
  std::vector<std::shared_ptr<ScanWorkQueue>> queues;
  auto const host = host_queues_.find(device.value);
  if (host != host_queues_.end()) { queues.push_back(host->second); }
  auto const found = device_queues_.find(device.value);
  if (found != device_queues_.end()) { queues.push_back(found->second); }
  return ScanWork{std::move(queues)};
}
ScanWork local_scan_work(Catalog const& catalog, std::string const& table_name)
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  GPUDeviceId const selected{device};
  return ScanWorkAssignment{
    catalog, table_name, std::span{&selected, 1}, MachineTopology::discover()}
    .for_device(selected);
}
}  // namespace dbcompiler
