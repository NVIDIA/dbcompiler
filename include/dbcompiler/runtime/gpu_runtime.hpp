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

#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/memory_location.hpp>
#include <dbcompiler/runtime/numa_node_runtime.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace dbcompiler {

class BufferTransport;

/**
 * @brief Selects the allocator behind a GPU runtime's device memory pool.
 *
 * `rmm` uses RMM's `pool_memory_resource`.
 * `cuda_async` uses a CUDA stream-ordered memory pool.
 * `automatic` picks `rmm` when the device input cache is disabled and `cuda_async` otherwise.
 */
enum class DevicePoolKind { automatic, rmm, cuda_async };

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
 * the pool, input cache, streams, events, and workers and shares a transport with its runtime
 * group. Resource accessors borrow these objects and require selecting device() before CUDA work.
 * Construction, synchronization, and destruction select the device themselves and restore the
 * caller's selection.
 */
class GPURuntime {
 public:
  /**
   * @brief Creates a runtime for one GPU that uses an existing host runtime.
   *
   * Most callers use `create_group`, which also creates the host runtimes and uses a shared
   * transport over every device in the group. A runtime created here works only on its own: it
   * cannot copy to or from other GPUs or join a multi-GPU execution.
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
   * runtime pool from every selected device and shares one transport.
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
  [[nodiscard]] DeviceInputCache* input_cache() const;
  [[nodiscard]] DeviceInputCacheStats cache_stats() const;
  [[nodiscard]] ExecutionWorkers& workers() const;
  /// Shared CUDA transport for the enabled group. It borrows buffers and worker streams.
  [[nodiscard]] BufferTransport const& transport() const { return *transport_; }

  /// Holds the runtime's query slot through construction, execution, and finalization.
  [[nodiscard]] std::unique_lock<std::mutex> acquire_execution() const;
  void synchronize() const;
  void clear_input_cache();

 private:
  struct Impl;
  GPUDeviceId device_;
  std::shared_ptr<NumaNodeRuntime> host_runtime_;
  std::unique_ptr<Impl> impl_;
  std::shared_ptr<BufferTransport> transport_;
};

}  // namespace dbcompiler
