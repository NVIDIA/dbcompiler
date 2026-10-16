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

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace dbcompiler {

class BufferTransport;

/// Per-GPU budgets. An explicit byte budget overrides pool_percent_of_total_memory.
struct GPURuntimeOptions {
  int pool_percent_of_total_memory = 90;
  int device_cache_percent_of_pool = 80;
  /// Unset selects RMM when the device cache is disabled, otherwise CUDA async.
  /// An explicit value overrides automatic selection.
  std::optional<bool> use_rmm_pool = std::nullopt;
  std::size_t pool_bytes           = 0;
  NumaNodeRuntimeOptions host_options;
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
  explicit GPURuntime(GPUDeviceId device,
                      GPURuntimeOptions const& options              = {},
                      std::shared_ptr<NumaNodeRuntime> host_runtime = {});
  ~GPURuntime();
  GPURuntime(GPURuntime const&)            = delete;
  GPURuntime& operator=(GPURuntime const&) = delete;

  /// Validates mutual peer capability and identical GPU models before allocating any pools.
  /// Enables access to every runtime pool from every selected device and shares one transport.
  [[nodiscard]] static std::vector<std::shared_ptr<GPURuntime>> create_group(
    std::span<GPUDeviceId const> devices, GPURuntimeOptions const& options = {});

  [[nodiscard]] GPUDeviceId device() const { return device_; }
  /// Topology captured at runtime construction and reused by query setup.
  [[nodiscard]] MachineTopology const& topology() const;
  /// Shared CPU home, or null when the GPU's NUMA affinity is unknown.
  [[nodiscard]] std::shared_ptr<NumaNodeRuntime> const& host_runtime() const
  { return host_runtime_; }
  [[nodiscard]] rmm::cuda_stream_view stream() const;
  [[nodiscard]] rmm::device_async_resource_ref mr() const;
  /// The same resource as mr(), for APIs requiring a legacy pointer. Valid for this runtime.
  [[nodiscard]] rmm::mr::device_memory_resource* mr_ptr() const;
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
