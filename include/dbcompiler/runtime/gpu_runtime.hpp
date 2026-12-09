/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/memory_location.hpp>
#include <dbcompiler/runtime/numa_node_runtime.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace dbcompiler {

class FabricMemoryResource;

/**
 * @brief Selects the allocator behind a GPU runtime's device memory pool.
 *
 * `rmm` uses a fixed-size RMM pool backed by cudaMalloc allocations.
 * `rmm_fabric` uses the same kind of RMM pool backed by CUDA VMM allocations with exportable
 * FABRIC handles. Explicit selection requires device support and IMEX authorization and never
 * falls back to `rmm`.
 * `cuda_async` uses a CUDA stream-ordered memory pool.
 *
 * Outside a cluster, `automatic` picks `rmm` when the device input cache is disabled and
 * `cuda_async` otherwise. In a multi-rank VMM cluster, `automatic` requires `rmm_fabric`.
 * For NIXL and single-rank clusters, it tries `rmm_fabric` and uses `rmm` on all ranks if any
 * selected GPU lacks FABRIC support or authorization. Other errors, including out-of-memory,
 * abort initialization.
 */
enum class DevicePoolKind { automatic, rmm, cuda_async, rmm_fabric };

struct GPURuntimeOptions {
  int pool_percent_of_total_memory = 90;
  int device_cache_percent_of_pool = 80;
  DevicePoolKind pool_kind         = DevicePoolKind::automatic;
  std::size_t pool_bytes = 0;  /// An explicit byte budget overrides pool_percent_of_total_memory.
};

/**
 * @brief Owns reusable execution resources for one GPU in the current process.
 *
 * One query at a time borrows a runtime. Its workers may execute concurrently on separate streams.
 * Other GPU runtimes operate independently. Queries own their operators, while this runtime owns
 * the pool, input cache, streams, events, and workers. Resource accessors borrow these objects and
 * require selecting device() before CUDA work.
 * Construction, synchronization, and destruction select the device themselves and restore the
 * caller's selection.
 */
class GPURuntime {
 public:
  /**
   * @brief Creates a runtime for one GPU that uses an existing host runtime.
   *
   * Most callers use `create_group`, which also creates the host runtimes and lets every GPU in
   * the group access every runtime's pool. A runtime created here forms a group of its own: it
   * cannot join a multi-GPU execution, and other GPUs cannot read a CUDA async or FABRIC pool it
   * owns.
   *
   * @param[in] device       GPU to manage.
   * @param[in] options      Device pool and input cache budgets.
   * @param[in] host_runtime Host memory on the CPU NUMA node nearest `device`, possibly shared with
   *                         other GPU runtimes. Null leaves the runtime without host memory, so it
   *                         cannot run queries that read host-resident tables or files.
   *
   * @throw LogicError if `options.device_cache_percent_of_pool` is outside [0, 100] or
   *        `host_runtime` is not on the CPU NUMA node nearest `device`.
   */
  GPURuntime(GPUDeviceId device,
             GPURuntimeOptions const& options,
             std::shared_ptr<NumaNodeRuntime> host_runtime);

  ~GPURuntime();
  GPURuntime(GPURuntime const&)            = delete;
  GPURuntime& operator=(GPURuntime const&) = delete;

  /**
   * @brief Creates one runtime per GPU in `devices`, in the same order.
   *
   * Validates mutual peer capability and identical GPU models before allocating any pools. Creates
   * one host runtime for each CPU NUMA node nearest a selected GPU, shared by the GPUs near that
   * node. A GPU whose nearest node is unknown gets no host runtime. Enables access to every
   * runtime pool from every selected device.
   *
   * @param[in] devices      Distinct GPUs to manage. A single GPU is a valid group.
   * @param[in] options      Device budgets, applied separately to each GPU.
   * @param[in] host_options Host pool sizes, applied separately to each CPU NUMA node. GPUs near
   *                         the same node share that node's pools.
   */
  [[nodiscard]] static std::vector<std::shared_ptr<GPURuntime>> create_group(
    std::span<GPUDeviceId const> devices,
    GPURuntimeOptions const& options           = {},
    NumaNodeRuntimeOptions const& host_options = {});

  [[nodiscard]] GPUDeviceId device() const { return device_; }
  /// Topology captured at runtime construction and reused by query setup.
  [[nodiscard]] MachineTopology const& topology() const;
  /// Shared CPU home, or null when the GPU's NUMA affinity is unknown or none was supplied.
  [[nodiscard]] std::shared_ptr<NumaNodeRuntime> const& host_runtime() const
  { return host_runtime_; }
  [[nodiscard]] cuda::stream_ref stream() const;
  [[nodiscard]] rmm::device_async_resource_ref mr() const;
  /// The single CUDA allocation or VMM mapping behind the fixed-size pool, or no value with an
  /// async pool. Every allocation from mr() lies inside it, so a network transport can register the
  /// whole pool once instead of registering each buffer. NIXL transport in this repo does not
  /// support the CUDA async pool.
  [[nodiscard]] std::optional<std::span<std::byte>> pool_allocation() const;

  /** @brief Returns the exportable pool when this runtime uses FABRIC memory. */
  [[nodiscard]] FabricMemoryResource const* fabric_pool() const;
  [[nodiscard]] DeviceInputCache* input_cache() const;
  [[nodiscard]] DeviceInputCacheStats cache_stats() const;
  [[nodiscard]] ExecutionWorkers& workers() const;
  /// GPUs that can access this runtime's pool, including its own. Every runtime from one
  /// `create_group` call lists all of that call's GPUs, in the order given to it.
  [[nodiscard]] std::span<GPUDeviceId const> group_devices() const { return group_devices_; }

  /**
   * @brief Holds the runtime's query slot through construction, execution, and finalization.
   *
   * @throw ClusterError if the runtime was retired, naming the failure that retired it.
   */
  [[nodiscard]] std::unique_lock<std::mutex> acquire_execution() const;

  /**
   * @brief Retires the runtime after a run across nodes failed on it.
   *
   * Other ranks map this runtime's pool, and some may still be reading chunks that the failed run
   * published and has since freed. Any new work on this runtime could be given those blocks and
   * overwrite them while a peer reads them. A retired runtime therefore takes no more work: every
   * later acquire_execution() throws ClusterError, which refuses queries, cudf conversions, and
   * anything else that holds the query slot. Retiring cannot be undone. Joining a new cluster
   * creates new runtimes.
   *
   * Call it while holding the query slot. Only the first failure is kept.
   *
   * @param failure Why the run failed. Later errors from acquire_execution() repeat it.
   */
  void retire(std::string_view failure) noexcept;

  void synchronize() const;
  void clear_input_cache();

 private:
  struct Impl;
  GPUDeviceId device_;
  std::shared_ptr<NumaNodeRuntime> host_runtime_;
  std::unique_ptr<Impl> impl_;
  std::vector<GPUDeviceId> group_devices_;
};

}  // namespace dbcompiler
