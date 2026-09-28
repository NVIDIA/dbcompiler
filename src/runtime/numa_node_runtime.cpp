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
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/runtime/numa_node_runtime.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>

#include <rmm/mr/pool_memory_resource.hpp>

#include <algorithm>
#include <mutex>

namespace dbcompiler {
struct NumaNodeRuntime::Impl {
  using Pool = rmm::mr::pool_memory_resource<THPHostMemoryResource>;
  Impl(CpuNumaNode selected, NumaNodeRuntimeOptions budgets)
    : topology{std::move(selected)}, options{budgets}
  {
    DBCOMPILER_EXPECTS(topology.id.value >= 0 && topology.memory_bytes > 0,
                       "Invalid CPU NUMA node");
    std::vector<int> const allowed = current_cpu_affinity();
    std::erase_if(topology.cpus, [&](int cpu) {
      return std::find(allowed.begin(), allowed.end(), cpu) == allowed.end();
    });
    DBCOMPILER_EXPECTS(
      !topology.cpus.empty(), "CPU NUMA node has no allowed CPUs", NotImplementedError);
  }
  CpuNumaNode topology;
  NumaNodeRuntimeOptions options;
  std::mutex mutex;
  std::unique_ptr<THPHostMemoryResource> host_resource;
  std::unique_ptr<THPHostMemoryResource> staging_resource;
  std::unique_ptr<Pool> host_pool;
  std::unique_ptr<Pool> staging_pool;
  std::size_t staging_budget = 0;
  std::unique_ptr<io::IOCache> io_cache;
};

NumaNodeRuntime::NumaNodeRuntime(CpuNumaNode node, NumaNodeRuntimeOptions options)
  : impl_{std::make_unique<Impl>(std::move(node), options)}
{
}
NumaNodeRuntime::~NumaNodeRuntime() = default;
CpuNumaNodeId NumaNodeRuntime::node() const { return impl_->topology.id; }
std::vector<int> const& NumaNodeRuntime::cpus() const { return impl_->topology.cpus; }

rmm::device_async_resource_ref NumaNodeRuntime::host_mr()
{
  std::lock_guard const lock{impl_->mutex};
  if (impl_->host_pool == nullptr) {
    auto resource               = std::make_unique<THPHostMemoryResource>(node());
    std::size_t const alignment = resource->huge_page_size();
    std::size_t const requested = impl_->options.host_pool_bytes == 0
                                    ? host_memory_pool_size(alignment, node())
                                    : impl_->options.host_pool_bytes;
    DBCOMPILER_EXPECTS(requested >= alignment && requested <= impl_->topology.memory_bytes,
                       "Host pool budget must fit the CPU node and hold one huge page");
    impl_->host_resource = std::move(resource);
    impl_->host_pool     = std::make_unique<Impl::Pool>(impl_->host_resource.get(),
                                                        requested / alignment * alignment,
                                                        requested / alignment * alignment);
  }
  return *impl_->host_pool;
}

rmm::host_device_async_resource_ref NumaNodeRuntime::staging_mr()
{
  std::lock_guard const lock{impl_->mutex};
  if (impl_->staging_pool == nullptr) {
    auto resource               = std::make_unique<THPHostMemoryResource>(node(), 0, true);
    std::size_t const alignment = resource->huge_page_size();
    std::size_t const requested =
      impl_->options.staging_pool_bytes == 0
        ? std::min(std::size_t{8} << 30, impl_->topology.memory_bytes / 10)
        : impl_->options.staging_pool_bytes;
    DBCOMPILER_EXPECTS(requested >= alignment && requested <= impl_->topology.memory_bytes,
                       "Staging budget must fit the CPU node and hold one huge page");
    impl_->staging_budget   = requested / alignment * alignment;
    impl_->staging_resource = std::move(resource);
    impl_->staging_pool     = std::make_unique<Impl::Pool>(impl_->staging_resource.get(),
                                                           requested / alignment * alignment,
                                                           requested / alignment * alignment);
  }
  return *impl_->staging_pool;
}
io::IOCache* NumaNodeRuntime::io_cache()
{
  auto config = io::io_cache_config_from_environment();
  if (!config.has_value()) { return nullptr; }
  auto staging = staging_mr();
  std::lock_guard const lock{impl_->mutex};
  if (impl_->io_cache == nullptr) {
    // Leave staging space for concurrent cache misses and uncached transient I/O.
    std::size_t const cache_limit = impl_->staging_budget / 2;
    config->budget_bytes =
      config->budget_bytes == 0 ? cache_limit : std::min(config->budget_bytes, cache_limit);
    impl_->io_cache = std::make_unique<io::IOCache>(*config, staging);
  }
  return impl_->io_cache.get();
}

}  // namespace dbcompiler
