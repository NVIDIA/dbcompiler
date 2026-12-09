/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/runtime/fabric_memory_resource.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/failure_callback_resource_adaptor.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda.h>

#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace dbcompiler {

namespace {

std::shared_ptr<NumaNodeRuntime> make_host_runtime(MachineTopology const& topology,
                                                   GPUDeviceId device,
                                                   NumaNodeRuntimeOptions options)
{
  std::optional<CpuNumaNodeId> const home = topology.host_node(device);
  if (!home.has_value()) { return {}; }
  for (CpuNumaNode const& node : topology.cpu_topology().nodes) {
    if (node.id == *home) { return std::make_shared<NumaNodeRuntime>(node, options); }
  }
  throw NotImplementedError{"GPU affinity does not identify a CPU NUMA node"};
}

DevicePoolKind resolve_pool_kind(DevicePoolKind requested, bool cache_enabled)
{
  if (requested != DevicePoolKind::automatic) { return requested; }
  return cache_enabled ? DevicePoolKind::cuda_async : DevicePoolKind::rmm;
}

// The fixed pool's initial and maximum sizes are equal, so it holds exactly one CUDA allocation.
// Any block it hands out therefore identifies that allocation's base address and size.
std::span<std::byte> find_pool_allocation(rmm::device_async_resource_ref pool,
                                          cuda::stream_ref stream)
{
  rmm::device_buffer const probe{1, stream, pool};
  CUdeviceptr base  = 0;
  std::size_t bytes = 0;
  DBCOMPILER_CU_TRY(
    cuMemGetAddressRange(&base, &bytes, reinterpret_cast<CUdeviceptr>(probe.data())));
  return {reinterpret_cast<std::byte*>(base), bytes};
}
}  // namespace

struct GPURuntime::Impl {
  using CacheEvictingResource = rmm::mr::failure_callback_resource_adaptor<>;

  Impl(GPUDeviceId device,
       GPURuntimeOptions const& options,
       std::vector<int> cpus,
       MachineTopology machine)
    : topology{std::move(machine)}, workers{device, std::move(cpus)}
  {
    DBCOMPILER_EXPECTS(
      options.device_cache_percent_of_pool >= 0 && options.device_cache_percent_of_pool <= 100,
      "GPURuntime: device_cache_percent_of_pool must be between 0 and 100");
    std::size_t const pool_bytes =
      options.pool_bytes > 0 ? options.pool_bytes
                             : percent_of_total_device_memory(options.pool_percent_of_total_memory);
    cache_enabled = options.device_cache_percent_of_pool > 0;
    DeviceInputCacheConfig cache_config;
    cache_config.budget_bytes = pool_bytes / 100 * options.device_cache_percent_of_pool;
    cache_config.minimum_failure_eviction_bytes = pool_bytes / 5;
    input_cache                                 = std::make_unique<DeviceInputCache>(cache_config);
    // The adaptor shares ownership of its upstream pool.
    if (options.pool_kind == DevicePoolKind::rmm_fabric) {
      fabric_pool.emplace(pool_bytes);
      rmm::mr::pool_memory_resource pool{*fabric_pool, pool_bytes, pool_bytes};
      pool_allocation = fabric_pool->allocation();
      device_mr.emplace(std::move(pool), &evict_on_allocation_failure, input_cache.get());
    } else if (resolve_pool_kind(options.pool_kind, cache_enabled) == DevicePoolKind::rmm) {
      rmm::mr::pool_memory_resource pool{rmm::mr::cuda_memory_resource{}, pool_bytes, pool_bytes};
      pool_allocation = find_pool_allocation(pool, stream);
      device_mr.emplace(std::move(pool), &evict_on_allocation_failure, input_cache.get());
    } else {
      async_pool.emplace(pool_bytes);
      device_mr.emplace(*async_pool, &evict_on_allocation_failure, input_cache.get());
    }
    input_cache->bind_memory_resource(*device_mr);
  }

  ~Impl()
  {
    // Cache entries can enqueue frees on worker streams. Drain these before destroying streams
    // and pools. No query can be active once the last runtime owner releases it.
    input_cache.reset();
    static_cast<void>(cudaStreamSynchronize(stream.value()));
    // ExecutionWorkers drains its streams and joins threads during member destruction.
  }

  MachineTopology topology;
  std::mutex execution_mutex;
  // A separate mutex, because retire() is called while the query slot is held.
  std::mutex retirement_mutex;
  bool retired = false;
  std::string retirement_failure;
  // Set when the runtime uses a CUDA async pool, whose peer access is granted per pool.
  std::optional<CudaAsyncMemoryResource> async_pool;
  std::optional<FabricMemoryResource> fabric_pool;
  // Whether or not the cache is enabled, device_mr always wraps the pool in CacheEvictingResource.
  // What the wrapper does when the cache is disabled:
  // - A successful allocation passes straight through to the pool.
  // - A failed allocation happens when the pool throws rmm::out_of_memory. The adaptor then calls
  // evict_on_allocation_failure, which locks the cache's mutex and runs evict_at_least. With an
  // empty cache, that loop finds nothing to evict and returns false. The adaptor then rethrows the
  // original out_of_memory, so callers see the same error they would get from the pool without the
  // wrapper.
  // So the behavior matches the unwrapped pool, and the overhead should be negligible.
  std::optional<CacheEvictingResource> device_mr;
  std::optional<std::span<std::byte>> pool_allocation;
  rmm::cuda_stream stream;
  ExecutionWorkers workers;
  std::unique_ptr<DeviceInputCache> input_cache;
  bool cache_enabled = false;
};

GPURuntime::GPURuntime(GPUDeviceId device,
                       GPURuntimeOptions const& options,
                       std::shared_ptr<NumaNodeRuntime> host_runtime)
  : device_{device}, host_runtime_{std::move(host_runtime)}
{
  CUDADeviceGuard const guard{device};
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  initialize_jit_compiler();
  MachineTopology const topology = MachineTopology::discover();
  DBCOMPILER_EXPECTS(
    host_runtime_ == nullptr || topology.host_node(device) == host_runtime_->node(),
    "GPURuntime: host runtime is not near its GPU");
  impl_ =
    std::make_unique<Impl>(device,
                           options,
                           host_runtime_ == nullptr ? std::vector<int>{} : host_runtime_->cpus(),
                           topology);
  group_devices_ = {device_};
}

GPURuntime::~GPURuntime()
{
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{device_.value}};
  impl_.reset();
}

std::vector<std::shared_ptr<GPURuntime>> GPURuntime::create_group(
  std::span<GPUDeviceId const> devices,
  GPURuntimeOptions const& options,
  NumaNodeRuntimeOptions const& host_options)
{
  MachineTopology const topology = MachineTopology::discover();
  topology.require_mutual_peer_access(devices);
  cudaDeviceProp first{};
  DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&first, devices.front().value));
  for (GPUDeviceId device : devices) {
    cudaDeviceProp properties{};
    DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&properties, device.value));
    DBCOMPILER_EXPECTS(std::string_view{properties.name} == first.name &&
                         properties.major == first.major && properties.minor == first.minor,
                       "GPURuntime requires identical GPUs",
                       NotImplementedError);
  }
  std::map<int, std::shared_ptr<NumaNodeRuntime>> host_runtimes;
  std::vector<std::shared_ptr<GPURuntime>> runtimes;
  for (GPUDeviceId device : devices) {
    std::shared_ptr<NumaNodeRuntime> host;
    if (auto const home = topology.host_node(device)) {
      auto& shared = host_runtimes[home->value];
      if (shared == nullptr) { shared = make_host_runtime(topology, device, host_options); }
      host = shared;
    }
    runtimes.push_back(std::make_shared<GPURuntime>(device, options, std::move(host)));
  }
  // Pool permissions belong to each allocation pool. cudaDeviceEnablePeerAccess alone does not
  // grant access to CUDA async pools or VMM mappings. Traditional cudaMalloc-backed pools use
  // device peer access.
  for (auto const& runtime : runtimes) {
    if (runtime->impl_->fabric_pool.has_value()) {
      runtime->impl_->fabric_pool->enable_access(devices);
    } else if (runtime->impl_->async_pool.has_value()) {
      runtime->impl_->async_pool->enable_access(devices);
    } else {
      for (GPUDeviceId reader : devices) {
        if (reader == runtime->device()) { continue; }
        CUDADeviceGuard const guard{reader};
        cudaError_t const result = cudaDeviceEnablePeerAccess(runtime->device().value, 0);
        if (result == cudaErrorPeerAccessAlreadyEnabled) {
          static_cast<void>(cudaGetLastError());
        } else {
          DBCOMPILER_CUDA_TRY(result);
        }
      }
    }
  }
  for (auto const& runtime : runtimes) {
    runtime->group_devices_.assign(devices.begin(), devices.end());
  }
  return runtimes;
}

MachineTopology const& GPURuntime::topology() const { return impl_->topology; }

cuda::stream_ref GPURuntime::stream() const { return impl_->stream; }
rmm::device_async_resource_ref GPURuntime::mr() const { return *impl_->device_mr; }
FabricMemoryResource const* GPURuntime::fabric_pool() const
{ return impl_->fabric_pool ? &*impl_->fabric_pool : nullptr; }

std::optional<std::span<std::byte>> GPURuntime::pool_allocation() const
{ return impl_->pool_allocation; }
DeviceInputCache* GPURuntime::input_cache() const
{ return impl_->cache_enabled ? impl_->input_cache.get() : nullptr; }
DeviceInputCacheStats GPURuntime::cache_stats() const { return impl_->input_cache->stats(); }
ExecutionWorkers& GPURuntime::workers() const { return impl_->workers; }

std::unique_lock<std::mutex> GPURuntime::acquire_execution() const
{
  // Check after taking the slot, so that a caller who waited behind the failed run sees it.
  std::unique_lock<std::mutex> execution{impl_->execution_mutex};
  std::lock_guard const lock{impl_->retirement_mutex};
  if (impl_->retired) {
    throw ClusterError{
      "GPU " + std::to_string(device_.value) +
      " takes no more work, because a run across nodes failed on it: " + impl_->retirement_failure +
      ". Other ranks may still read memory that the run freed into its pool. "
      "Join a new cluster, which creates new GPU runtimes."};
  }
  return execution;
}

void GPURuntime::retire(std::string_view failure) noexcept
{
  std::lock_guard const lock{impl_->retirement_mutex};
  if (impl_->retired) { return; }
  impl_->retired = true;
  try {
    impl_->retirement_failure = failure;
  } catch (...) {
    // The runtime stays retired even if its reason cannot be stored.
  }
}

void GPURuntime::synchronize() const
{
  CUDADeviceGuard const guard{device_};
  impl_->stream.synchronize();
  impl_->workers.synchronize();
}

void GPURuntime::clear_input_cache()
{
  CUDADeviceGuard const guard{device_};
  impl_->input_cache->clear();
}

}  // namespace dbcompiler
