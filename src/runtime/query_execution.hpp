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

#include "operator_blueprint.hpp"

#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/topology.hpp>

namespace dbcompiler {

/// Resolved once per run, before operators or worker threads start.
struct RunPlacement {
  RunPlacement(std::span<GPUDeviceId const> available, ExecuteOptions const& options);
  std::vector<GPUDeviceId> gpus;
  SizeType num_instances;
  SizeType num_threads;
  SizeType num_hash_partitions;
  [[nodiscard]] SizeType gpu_index(SizeType instance) const { return instance % gpus.size(); }
};

/// Borrowed resources in the same order as RunPlacement::gpus. The caller holds each query lease.
struct ExecutionResource {
  GPUDeviceId device;
  rmm::cuda_stream_view stream;
  rmm::device_async_resource_ref mr;
  ExecutionWorkers* workers;
  std::vector<int> cpus;
  std::optional<rmm::host_device_async_resource_ref> staging_mr;
  DeviceInputCache* input_cache    = nullptr;
  io::IOCache* io_cache            = nullptr;
  BufferTransport const* transport = nullptr;
};

/// Executes immutable templates with group-level ownership and a singleton final result.
/// Buffers, worker streams, resource owners, and the catalog must outlive any returned views.
/// An optional delivery service is borrowed through this call; otherwise the run creates CUDA
/// delivery over its selected resources.
[[nodiscard]] std::unique_ptr<Table> execute_pipeline_stages(
  std::span<Pipeline const> pipelines,
  std::span<Stage const> stages,
  Catalog const& catalog,
  RunPlacement const& placement,
  std::span<ExecutionResource const> resources,
  MachineTopology const& topology,
  ExchangeRuntime* exchange_runtime = nullptr);

}  // namespace dbcompiler
