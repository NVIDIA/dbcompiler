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
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/failure_callback_resource_adaptor.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <map>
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
}  // namespace

struct GPURuntime::Impl {
  using CacheEvictingResource =
    rmm::mr::failure_callback_resource_adaptor<rmm::mr::device_memory_resource>;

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
    if (options.use_rmm_pool.value_or(!cache_enabled)) {
      cuda_mr = std::make_unique<rmm::mr::cuda_memory_resource>();
      pool_mr = std::make_unique<rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>>(
        cuda_mr.get(), pool_bytes, pool_bytes);
    } else {
      pool_mr = std::make_unique<CappedCudaAsyncMemoryResource>(pool_bytes);
    }
    DeviceInputCacheConfig cache_config;
    cache_config.budget_bytes = pool_bytes / 100 * options.device_cache_percent_of_pool;
    cache_config.minimum_failure_eviction_bytes = pool_bytes / 5;
    input_cache                                 = std::make_unique<DeviceInputCache>(cache_config);
    device_mr                                   = std::make_unique<CacheEvictingResource>(
      pool_mr.get(), &evict_on_allocation_failure, input_cache.get());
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
  std::unique_ptr<rmm::mr::cuda_memory_resource> cuda_mr;
  std::unique_ptr<rmm::mr::device_memory_resource> pool_mr;
  std::unique_ptr<CacheEvictingResource> device_mr;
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
  if (host_runtime_ == nullptr) {
    host_runtime_ = make_host_runtime(topology, device, options.host_options);
  } else {
    DBCOMPILER_EXPECTS(topology.host_node(device) == host_runtime_->node(),
                       "GPURuntime: host runtime is not near its GPU");
  }
  impl_ =
    std::make_unique<Impl>(device,
                           options,
                           host_runtime_ == nullptr ? std::vector<int>{} : host_runtime_->cpus(),
                           topology);
  transport_ = std::make_shared<CUDATransport>(std::span{&device_, 1});
}

GPURuntime::~GPURuntime()
{
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{device_.value}};
  impl_.reset();
}

std::vector<std::shared_ptr<GPURuntime>> GPURuntime::create_group(
  std::span<GPUDeviceId const> devices, GPURuntimeOptions const& options)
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
      if (shared == nullptr) { shared = make_host_runtime(topology, device, options.host_options); }
      host = shared;
    }
    runtimes.push_back(std::make_shared<GPURuntime>(device, options, std::move(host)));
  }
  // Pool permissions belong to each allocation pool. cudaDeviceEnablePeerAccess alone does not
  // grant access to CUDA async pools. Traditional cudaMalloc-backed pools use device peer access.
  for (auto const& runtime : runtimes) {
    if (CappedCudaAsyncMemoryResource* async_pool =
          dynamic_cast<CappedCudaAsyncMemoryResource*>(runtime->impl_->pool_mr.get())) {
      async_pool->enable_access(devices);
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
  std::shared_ptr<BufferTransport> transport = std::make_shared<CUDATransport>(devices);
  for (auto const& runtime : runtimes) {
    runtime->transport_ = transport;
  }
  return runtimes;
}

MachineTopology const& GPURuntime::topology() const { return impl_->topology; }

rmm::cuda_stream_view GPURuntime::stream() const { return impl_->stream.view(); }
rmm::device_async_resource_ref GPURuntime::mr() const { return *impl_->device_mr; }
rmm::mr::device_memory_resource* GPURuntime::mr_ptr() const { return impl_->device_mr.get(); }
DeviceInputCache* GPURuntime::input_cache() const
{ return impl_->cache_enabled ? impl_->input_cache.get() : nullptr; }
DeviceInputCacheStats GPURuntime::cache_stats() const { return impl_->input_cache->stats(); }
ExecutionWorkers& GPURuntime::workers() const { return impl_->workers; }
std::unique_lock<std::mutex> GPURuntime::acquire_execution() const
{ return std::unique_lock<std::mutex>{impl_->execution_mutex}; }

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
