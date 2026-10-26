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

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace dbcompiler {
namespace {

static_assert(!std::is_convertible_v<int, GPUDeviceId>);
static_assert(!std::is_convertible_v<GPUDeviceId, CpuNumaNodeId>);

class CpuNumaTopologyTest : public testing::Test {
 protected:
  void SetUp() override
  {
    std::string pattern =
      (std::filesystem::temp_directory_path() / "dbcompiler-topology-XXXXXX").string();
    char* directory = ::mkdtemp(pattern.data());
    ASSERT_NE(directory, nullptr);
    root_ = directory;
  }

  void TearDown() override
  {
    if (!root_.empty()) { std::filesystem::remove_all(root_); }
  }

  void add_node(int node_id, std::string const& cpus, std::size_t memory_kb)
  {
    std::filesystem::path const node = root_ / ("node" + std::to_string(node_id));
    std::filesystem::create_directory(node);
    std::ofstream{node / "cpulist"} << cpus << '\n';
    std::ofstream{node / "meminfo"} << "Node " << node_id << " MemTotal: " << memory_kb << " kB\n";
  }

  std::filesystem::path root_;
};

TEST_F(CpuNumaTopologyTest, SparseIdsExcludeGpuMemoryAndIncludeOfflineMaskBits)
{
  add_node(7, "8-10,12", 8192);
  add_node(2, "0-3", 4096);
  add_node(8, "", 65536);
  std::ofstream{root_ / "possible"} << "0-15\n";

  CpuNumaTopology const topology = discover_cpu_numa_topology(root_);
  ASSERT_EQ(topology.nodes.size(), 2);
  EXPECT_EQ(topology.nodes[0].id, CpuNumaNodeId{2});
  EXPECT_EQ(topology.nodes[0].cpus, (std::vector<int>{0, 1, 2, 3}));
  EXPECT_EQ(topology.nodes[1].id, CpuNumaNodeId{7});
  EXPECT_EQ(topology.nodes[1].cpus, (std::vector<int>{8, 9, 10, 12}));
  EXPECT_EQ(topology.memory_bytes(), (4096u + 8192u) * 1024u);
  EXPECT_EQ(topology.node_mask_bit_count, 16);
}

TEST_F(CpuNumaTopologyTest, MissingSysfsAndMissingPossibleFile)
{
  EXPECT_TRUE(discover_cpu_numa_topology(root_ / "missing").nodes.empty());
  add_node(2, "0", 4096);
  add_node(9, "", 65536);
  CpuNumaTopology const topology = discover_cpu_numa_topology(root_);
  EXPECT_EQ(topology.nodes.size(), 1);
  EXPECT_EQ(topology.node_mask_bit_count, 10);
}

TEST_F(CpuNumaTopologyTest, RejectsIncompleteOrMalformedNodeInformation)
{
  add_node(2, "4-2", 4096);
  EXPECT_THROW((void)discover_cpu_numa_topology(root_), SystemError);
  std::ofstream{root_ / "node2/cpulist"} << "0,\n";
  EXPECT_THROW((void)discover_cpu_numa_topology(root_), SystemError);
  std::ofstream{root_ / "node2/cpulist"} << "0-2\n";
  std::filesystem::remove(root_ / "node2/meminfo");
  EXPECT_THROW((void)discover_cpu_numa_topology(root_), SystemError);
  EXPECT_THROW((void)discover_cpu_numa_topology(root_ / "node2/cpulist"), SystemError);
}

TEST(MachineTopologyTest, SeveralGpusCanShareOneCpuNode)
{
  MachineTopology const topology{
    {{{CpuNumaNodeId{2}, {0, 1}, 4096}, {CpuNumaNodeId{7}, {8, 9}, 8192}}, 8},
    {{GPUDeviceId{0}, CpuNumaNodeId{7}, 1024},
     {GPUDeviceId{4}, CpuNumaNodeId{7}, 1024},
     {GPUDeviceId{9}, CpuNumaNodeId{2}, 1024}},
    {{true, true, false}, {true, true, false}, {true, false, true}}};

  EXPECT_EQ(topology.gpus_near(CpuNumaNodeId{7}),
            (std::vector<GPUDeviceId>{GPUDeviceId{0}, GPUDeviceId{4}}));
  EXPECT_EQ(topology.gpus_near(CpuNumaNodeId{2}), (std::vector<GPUDeviceId>{GPUDeviceId{9}}));
  EXPECT_TRUE(topology.gpus_near(CpuNumaNodeId{0}).empty());

  std::array const supported{GPUDeviceId{0}, GPUDeviceId{4}};
  EXPECT_NO_THROW(topology.require_mutual_peer_access(supported));
  EXPECT_TRUE(topology.can_access_peer(GPUDeviceId{9}, GPUDeviceId{0}));
  EXPECT_FALSE(topology.can_access_peer(GPUDeviceId{0}, GPUDeviceId{9}));
  std::array const asymmetric{GPUDeviceId{0}, GPUDeviceId{9}};
  EXPECT_THROW(topology.require_mutual_peer_access(asymmetric), NotImplementedError);
  std::array const reversed{GPUDeviceId{9}, GPUDeviceId{0}};
  EXPECT_THROW(topology.require_mutual_peer_access(reversed), NotImplementedError);
}

TEST(MachineTopologyTest, RejectsInvalidSelectionsAndMatrix)
{
  MachineTopology const topology{{}, {{GPUDeviceId{4}, std::nullopt, 1024}}, {{true}}};
  std::array const selected{GPUDeviceId{4}};
  EXPECT_NO_THROW(topology.require_mutual_peer_access(selected));
  EXPECT_TRUE(topology.gpus_near(CpuNumaNodeId{4}).empty());
  EXPECT_THROW(topology.require_mutual_peer_access({}), LogicError);
  std::array const duplicate{GPUDeviceId{4}, GPUDeviceId{4}};
  EXPECT_THROW(topology.require_mutual_peer_access(duplicate), LogicError);
  std::array const unknown{GPUDeviceId{0}};
  EXPECT_THROW(topology.require_mutual_peer_access(unknown), LogicError);
  EXPECT_THROW((MachineTopology{{}, {{GPUDeviceId{4}, std::nullopt, 1024}}, {{}}}), LogicError);
  EXPECT_THROW(
    (MachineTopology{{},
                     {{GPUDeviceId{4}, std::nullopt, 1024}, {GPUDeviceId{4}, std::nullopt, 1024}},
                     {{true, true}, {true, true}}}),
    LogicError);
}

TEST(MachineTopologyTest, NVLinkMatrixDefaultsToNoLinksAndMustBeSymmetric)
{
  std::vector<GPUDeviceTopology> const gpus{{GPUDeviceId{3}, std::nullopt, 1024},
                                            {GPUDeviceId{5}, std::nullopt, 1024},
                                            {GPUDeviceId{7}, std::nullopt, 1024}};
  std::vector<std::vector<bool>> const peer_access(3, std::vector<bool>(3, true));
  MachineTopology const unlinked{{}, gpus, peer_access};
  EXPECT_FALSE(unlinked.nvlink_connected(GPUDeviceId{3}, GPUDeviceId{5}));
  EXPECT_FALSE(unlinked.nvlink_connected(GPUDeviceId{5}, GPUDeviceId{5}));

  // GPUs 3 and 7 share NVLink, and GPU 5 is attached only over PCIe.
  MachineTopology const linked{
    {}, gpus, peer_access, {{false, false, true}, {false, false, false}, {true, false, false}}};
  EXPECT_TRUE(linked.nvlink_connected(GPUDeviceId{3}, GPUDeviceId{7}));
  EXPECT_TRUE(linked.nvlink_connected(GPUDeviceId{7}, GPUDeviceId{3}));
  EXPECT_FALSE(linked.nvlink_connected(GPUDeviceId{3}, GPUDeviceId{5}));
  EXPECT_FALSE(linked.nvlink_connected(GPUDeviceId{7}, GPUDeviceId{7}));
  EXPECT_THROW((void)linked.nvlink_connected(GPUDeviceId{3}, GPUDeviceId{4}), LogicError);

  EXPECT_THROW((MachineTopology{{}, gpus, peer_access, {{false, true, false}}}), LogicError);
  EXPECT_THROW(
    (MachineTopology{
      {}, gpus, peer_access, {{false, true, false}, {false, false, false}, {false, false, false}}}),
    LogicError);
  EXPECT_THROW(
    (MachineTopology{
      {}, gpus, peer_access, {{true, false, false}, {false, false, false}, {false, false, false}}}),
    LogicError);
}

TEST(MachineTopologyTest, DiscoversVisibleDevicesWithoutChangingCurrentDevice)
{
  int original_device = -1;
  int device_count    = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&original_device));
  DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));

  MachineTopology const topology = MachineTopology::discover();
  ASSERT_EQ(topology.gpus().size(), device_count);
  int current_device = -1;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&current_device));
  EXPECT_EQ(current_device, original_device);
  EXPECT_GT(topology.cpu_topology().memory_bytes(), 0);

  for (GPUDeviceTopology const& gpu : topology.gpus()) {
    cudaDeviceProp properties{};
    DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&properties, gpu.id.value));
    EXPECT_EQ(gpu.memory_bytes, properties.totalGlobalMem);
    int host_node = -1;
    cudaError_t const affinity_status =
      cudaDeviceGetAttribute(&host_node, cudaDevAttrHostNumaId, gpu.id.value);
    if (affinity_status == cudaErrorInvalidValue) {
      cudaGetLastError();
      EXPECT_FALSE(gpu.host_numa_node.has_value());
    } else {
      DBCOMPILER_CUDA_TRY(affinity_status);
      EXPECT_EQ(gpu.host_numa_node,
                host_node < 0 ? std::nullopt : std::optional{CpuNumaNodeId{host_node}});
    }
    for (GPUDeviceTopology const& peer : topology.gpus()) {
      int supported = 1;
      if (gpu.id != peer.id) {
        DBCOMPILER_CUDA_TRY(cudaDeviceCanAccessPeer(&supported, gpu.id.value, peer.id.value));
      }
      EXPECT_EQ(topology.can_access_peer(gpu.id, peer.id), supported != 0);
      EXPECT_EQ(topology.nvlink_connected(gpu.id, peer.id),
                topology.nvlink_connected(peer.id, gpu.id));
      if (gpu.id == peer.id) { EXPECT_FALSE(topology.nvlink_connected(gpu.id, peer.id)); }
    }
  }
}

}  // namespace
}  // namespace dbcompiler
