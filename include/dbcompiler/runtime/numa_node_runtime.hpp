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

#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {
namespace io {
class IOCache;
}
struct NumaNodeRuntimeOptions {
  /// Zero uses 80% of this node's RAM, or DBCOMPILER_HOST_POOL_BYTES when set.
  std::size_t host_pool_bytes = 0;
  /// Zero uses at most 8 GiB and 10% of this node's RAM.
  std::size_t staging_pool_bytes = 0;
};

/// Owns lazily allocated host table and pinned staging pools for one CPU NUMA node.
/// Nearby GPUs share this object. It must outlive storage allocated from either pool.
class NumaNodeRuntime {
 public:
  explicit NumaNodeRuntime(CpuNumaNode node, NumaNodeRuntimeOptions options = {});
  ~NumaNodeRuntime();
  NumaNodeRuntime(NumaNodeRuntime const&)            = delete;
  NumaNodeRuntime& operator=(NumaNodeRuntime const&) = delete;
  [[nodiscard]] CpuNumaNodeId node() const;
  [[nodiscard]] std::vector<int> const& cpus() const;
  [[nodiscard]] rmm::device_async_resource_ref host_mr();
  [[nodiscard]] rmm::host_device_async_resource_ref staging_mr();

  /// Node-local file cache using this runtime's staging pool, or null when disabled.
  [[nodiscard]] io::IOCache* io_cache();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace dbcompiler
