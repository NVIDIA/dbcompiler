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

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/topology.hpp>

#include <cuda_runtime.h>

#include <nvml.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace dbcompiler {
namespace {

int parse_id(std::string_view text)
{
  int id                  = -1;
  auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), id);
  DBCOMPILER_EXPECTS(error == std::errc{} && end == text.data() + text.size() && id >= 0,
                     "Invalid CPU or NUMA ID in sysfs",
                     SystemError);
  return id;
}

std::vector<int> parse_id_list(std::string_view text)
{
  std::vector<int> ids;
  while (!text.empty()) {
    std::size_t const comma      = text.find(',');
    std::string_view const range = text.substr(0, comma);
    std::size_t const dash       = range.find('-');
    int const first              = parse_id(range.substr(0, dash));
    int const last = dash == std::string_view::npos ? first : parse_id(range.substr(dash + 1));
    DBCOMPILER_EXPECTS(first <= last, "Reversed CPU or NUMA range in sysfs", SystemError);
    for (int id = first;; ++id) {
      ids.push_back(id);
      if (id == last) { break; }
    }
    if (comma == std::string_view::npos) { break; }
    text.remove_prefix(comma + 1);
    DBCOMPILER_EXPECTS(!text.empty(), "Trailing separator in CPU or NUMA range", SystemError);
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

void nvml_try(nvmlReturn_t result, char const* action)
{
  if (result == NVML_SUCCESS) { return; }
  throw SystemError{std::string{"NVML failed to "} + action + ": " + nvmlErrorString(result)};
}

/// Initializes NVML for the lifetime of this object. NVML counts nested initializations.
class NvmlSession {
 public:
  NvmlSession() { nvml_try(nvmlInit_v2(), "initialize"); }
  ~NvmlSession() { nvmlShutdown(); }
  NvmlSession(NvmlSession const&)            = delete;
  NvmlSession& operator=(NvmlSession const&) = delete;
};

/// Queries NVML for NVLink between every pair of visible CUDA devices. NVML numbers devices
/// independently of CUDA_VISIBLE_DEVICES, so devices are matched by PCI bus ID.
std::vector<std::vector<bool>> query_nvlink(int device_count)
{
  std::vector<std::vector<bool>> nvlink(device_count, std::vector<bool>(device_count, false));
  if (device_count < 2) { return nvlink; }
  NvmlSession const session;
  std::vector<nvmlDevice_t> handles(device_count);
  for (int device_id = 0; device_id < device_count; ++device_id) {
    std::array<char, NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE> bus_id{};
    DBCOMPILER_CUDA_TRY(cudaDeviceGetPCIBusId(bus_id.data(), bus_id.size(), device_id));
    nvml_try(nvmlDeviceGetHandleByPciBusId_v2(bus_id.data(), &handles[device_id]),
             "find a CUDA device by PCI bus ID");
  }
  for (int first_id = 0; first_id < device_count; ++first_id) {
    for (int second_id = first_id + 1; second_id < device_count; ++second_id) {
      nvmlGpuP2PStatus_t status = NVML_P2P_STATUS_UNKNOWN;
      nvml_try(nvmlDeviceGetP2PStatus(
                 handles[first_id], handles[second_id], NVML_P2P_CAPS_INDEX_NVLINK, &status),
               "query NVLink between two GPUs");
      bool const connected        = status == NVML_P2P_STATUS_OK;
      nvlink[first_id][second_id] = connected;
      nvlink[second_id][first_id] = connected;
    }
  }
  return nvlink;
}

/// The wiring cannot change while the process runs, and initializing NVML is slow enough to
/// matter for entry points that discover the topology on every query, so the first answer is kept.
std::vector<std::vector<bool>> discover_nvlink(int device_count)
{
  static std::vector<std::vector<bool>> const nvlink = query_nvlink(device_count);
  return nvlink;
}

}  // namespace

std::size_t CpuNumaTopology::memory_bytes() const
{
  std::size_t total = 0;
  for (CpuNumaNode const& node : nodes) {
    DBCOMPILER_EXPECTS(node.memory_bytes <= std::numeric_limits<std::size_t>::max() - total,
                       "Host memory capacity overflow",
                       SystemError);
    total += node.memory_bytes;
  }
  return total;
}

CpuNumaTopology discover_cpu_numa_topology(std::filesystem::path const& node_root)
try {
  std::error_code error;
  bool const exists = std::filesystem::exists(node_root, error);
  DBCOMPILER_EXPECTS(!error, "Cannot inspect NUMA sysfs root", SystemError);
  if (!exists) { return {}; }

  CpuNumaTopology topology;
  for (auto const& entry : std::filesystem::directory_iterator{node_root}) {
    std::string const name = entry.path().filename().string();
    if (!name.starts_with("node")) { continue; }
    std::string_view const id_text = std::string_view{name}.substr(4);
    int node_id                    = -1;
    auto const [end, parse_error] =
      std::from_chars(id_text.data(), id_text.data() + id_text.size(), node_id);
    if (parse_error != std::errc{} || end != id_text.data() + id_text.size() || node_id < 0) {
      continue;
    }
    topology.node_mask_bit_count =
      std::max(topology.node_mask_bit_count, static_cast<unsigned long>(node_id) + 1);

    std::ifstream cpulist_file{entry.path() / "cpulist"};
    DBCOMPILER_EXPECTS(cpulist_file.is_open(), "Cannot read NUMA CPU list", SystemError);
    std::string cpulist;
    std::getline(cpulist_file, cpulist);
    std::vector<int> cpus = parse_id_list(cpulist);
    if (cpus.empty()) { continue; }

    std::ifstream meminfo_file{entry.path() / "meminfo"};
    DBCOMPILER_EXPECTS(meminfo_file.is_open(), "Cannot read NUMA memory capacity", SystemError);
    std::string line;
    std::optional<std::size_t> memory_bytes;
    while (std::getline(meminfo_file, line)) {
      unsigned long kb = 0;
      if (std::sscanf(line.c_str(), "Node %*d MemTotal: %lu kB", &kb) == 1) {
        DBCOMPILER_EXPECTS(kb <= std::numeric_limits<std::size_t>::max() / 1024,
                           "NUMA memory capacity overflow",
                           SystemError);
        memory_bytes = static_cast<std::size_t>(kb) * 1024;
        break;
      }
    }
    DBCOMPILER_EXPECTS(memory_bytes.has_value(), "Missing NUMA memory capacity", SystemError);
    if (*memory_bytes > 0) {
      topology.nodes.push_back({CpuNumaNodeId{node_id}, std::move(cpus), *memory_bytes});
    }
  }

  std::ifstream possible_file{node_root / "possible"};
  if (possible_file.is_open()) {
    std::string possible;
    std::getline(possible_file, possible);
    std::vector<int> const ids = parse_id_list(possible);
    if (!ids.empty()) {
      topology.node_mask_bit_count =
        std::max(topology.node_mask_bit_count, static_cast<unsigned long>(ids.back()) + 1);
    }
  }
  std::sort(topology.nodes.begin(),
            topology.nodes.end(),
            [](CpuNumaNode const& left, CpuNumaNode const& right) {
              return left.id.value < right.id.value;
            });
  return topology;
} catch (std::filesystem::filesystem_error const& error) {
  throw SystemError{"Cannot read NUMA sysfs: " + std::string{error.what()}};
}

MachineTopology::MachineTopology(CpuNumaTopology cpu_topology,
                                 std::vector<GPUDeviceTopology> gpus,
                                 std::vector<std::vector<bool>> peer_access,
                                 std::vector<std::vector<bool>> nvlink)
  : cpu_topology_(std::move(cpu_topology)),
    gpus_(std::move(gpus)),
    peer_access_(std::move(peer_access)),
    nvlink_(std::move(nvlink))
{
  DBCOMPILER_EXPECTS(peer_access_.size() == gpus_.size(), "Peer matrix has incorrect row count");
  if (nvlink_.empty()) { nvlink_.assign(gpus_.size(), std::vector<bool>(gpus_.size(), false)); }
  DBCOMPILER_EXPECTS(nvlink_.size() == gpus_.size(), "NVLink matrix has incorrect row count");
  for (std::size_t device_idx = 0; device_idx < gpus_.size(); ++device_idx) {
    DBCOMPILER_EXPECTS(gpus_[device_idx].id.value >= 0, "CUDA device ID must be nonnegative");
    DBCOMPILER_EXPECTS(peer_access_[device_idx].size() == gpus_.size(),
                       "Peer matrix has incorrect column count");
    DBCOMPILER_EXPECTS(nvlink_[device_idx].size() == gpus_.size(),
                       "NVLink matrix has incorrect column count");
    DBCOMPILER_EXPECTS(!nvlink_[device_idx][device_idx], "A GPU cannot be NVLinked to itself");
    for (std::size_t previous_idx = 0; previous_idx < device_idx; ++previous_idx) {
      DBCOMPILER_EXPECTS(gpus_[previous_idx].id != gpus_[device_idx].id,
                         "Duplicate CUDA device in topology");
      DBCOMPILER_EXPECTS(nvlink_[previous_idx][device_idx] == nvlink_[device_idx][previous_idx],
                         "NVLink matrix must be symmetric");
    }
  }
}

MachineTopology MachineTopology::discover()
{
  CpuNumaTopology cpu_topology = discover_cpu_numa_topology();
  int device_count             = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));
  std::vector<GPUDeviceTopology> gpus;
  std::vector<std::vector<bool>> peer_access(device_count, std::vector<bool>(device_count, false));
  for (int device_id = 0; device_id < device_count; ++device_id) {
    cudaDeviceProp properties{};
    DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&properties, device_id));
    int host_node_id = -1;
    cudaError_t const affinity_status =
      cudaDeviceGetAttribute(&host_node_id, cudaDevAttrHostNumaId, device_id);
    if (affinity_status == cudaErrorInvalidValue) {
      cudaGetLastError();
    } else {
      DBCOMPILER_CUDA_TRY(affinity_status);
    }
    std::optional<CpuNumaNodeId> host_node;
    if (host_node_id >= 0) { host_node = CpuNumaNodeId{host_node_id}; }
    gpus.push_back({GPUDeviceId{device_id}, host_node, properties.totalGlobalMem});
    for (int owner_id = 0; owner_id < device_count; ++owner_id) {
      int supported = 1;
      if (device_id != owner_id) {
        DBCOMPILER_CUDA_TRY(cudaDeviceCanAccessPeer(&supported, device_id, owner_id));
      }
      peer_access[device_id][owner_id] = supported != 0;
    }
  }
  return {std::move(cpu_topology),
          std::move(gpus),
          std::move(peer_access),
          discover_nvlink(device_count)};
}

std::size_t MachineTopology::device_index(GPUDeviceId device) const
{
  for (std::size_t device_idx = 0; device_idx < gpus_.size(); ++device_idx) {
    if (gpus_[device_idx].id == device) { return device_idx; }
  }
  throw LogicError{"CUDA device is absent from topology: " + std::to_string(device.value)};
}

std::vector<GPUDeviceId> MachineTopology::gpus_near(CpuNumaNodeId node) const
{
  std::vector<GPUDeviceId> devices;
  for (GPUDeviceTopology const& gpu : gpus_) {
    if (gpu.host_numa_node == node) { devices.push_back(gpu.id); }
  }
  return devices;
}

bool MachineTopology::can_access_peer(GPUDeviceId accessing_device, GPUDeviceId owning_device) const
{ return peer_access_[device_index(accessing_device)][device_index(owning_device)]; }

bool MachineTopology::nvlink_connected(GPUDeviceId first_device, GPUDeviceId second_device) const
{ return nvlink_[device_index(first_device)][device_index(second_device)]; }

void MachineTopology::require_mutual_peer_access(
  std::span<GPUDeviceId const> selected_devices) const
{
  DBCOMPILER_EXPECTS(!selected_devices.empty(), "At least one CUDA device must be selected");
  for (std::size_t device_idx = 0; device_idx < selected_devices.size(); ++device_idx) {
    GPUDeviceId const device = selected_devices[device_idx];
    (void)device_index(device);
    for (std::size_t previous_idx = 0; previous_idx < device_idx; ++previous_idx) {
      GPUDeviceId const peer = selected_devices[previous_idx];
      DBCOMPILER_EXPECTS(device != peer, "CUDA device selection contains duplicates");
      if (!can_access_peer(device, peer) || !can_access_peer(peer, device)) {
        throw NotImplementedError{
          "Selected CUDA devices require mutual peer access: " + std::to_string(device.value) +
          " and " + std::to_string(peer.value)};
      }
    }
  }
}

std::optional<CpuNumaNodeId> MachineTopology::host_node(GPUDeviceId device) const
{ return gpus_[device_index(device)].host_numa_node; }

}  // namespace dbcompiler
