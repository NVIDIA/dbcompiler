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

#include <dbcompiler/runtime/thp_host_memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <gtest/gtest.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

TEST(THPHostMemoryResourceTest, AllocationUsesStrictCpuNumaPolicy)
{
  long const system_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(system_page_size, 0);

  dbcompiler::THPHostMemoryResource memory_resource{static_cast<std::size_t>(system_page_size)};
  rmm::device_async_resource_ref memory_resource_ref{memory_resource};
  rmm::device_buffer allocation{static_cast<std::size_t>(system_page_size),
                                cuda::stream_ref{cudaStream_t{nullptr}},
                                memory_resource_ref};

  int policy_mode = -1;
  long const policy_status =
    ::syscall(SYS_get_mempolicy, &policy_mode, nullptr, 0UL, allocation.data(), MPOL_F_ADDR);
  ASSERT_EQ(policy_status, 0) << std::strerror(errno);
  EXPECT_EQ(policy_mode & ~MPOL_MODE_FLAGS, MPOL_BIND);
  EXPECT_NE(policy_mode & MPOL_F_STATIC_NODES, 0);

  int allocation_node    = -1;
  long const node_status = ::syscall(SYS_get_mempolicy,
                                     &allocation_node,
                                     nullptr,
                                     0UL,
                                     allocation.data(),
                                     MPOL_F_ADDR | MPOL_F_NODE);
  ASSERT_EQ(node_status, 0) << std::strerror(errno);

  std::filesystem::path const cpulist_path = std::filesystem::path{"/sys/devices/system/node"} /
                                             ("node" + std::to_string(allocation_node)) / "cpulist";
  std::ifstream cpulist_file{cpulist_path};
  ASSERT_TRUE(cpulist_file.is_open()) << cpulist_path;
  std::string cpulist;
  std::getline(cpulist_file, cpulist);
  EXPECT_FALSE(cpulist.empty()) << "allocation landed on CPU-less NUMA node " << allocation_node;
}
