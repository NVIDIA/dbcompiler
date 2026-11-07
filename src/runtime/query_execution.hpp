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
#include "run_placement.hpp"

#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/topology.hpp>

#include <cstdint>

namespace dbcompiler {

class ClusterControlPlane;
class RemoteMemory;

/// Borrowed resources in the same order as RunPlacement::gpus. The caller holds each query lease.
struct ExecutionResource {
  GPUDeviceId device;
  cuda::stream_ref stream;
  rmm::device_async_resource_ref mr;
  ExecutionWorkers* workers;
  std::vector<int> cpus;
  std::optional<rmm::host_device_async_resource_ref> staging_mr;
  DeviceInputCache* input_cache = nullptr;
  io::IOCache* io_cache         = nullptr;
};

/// What a run that spans several processes needs beyond its own GPUs.
struct ClusterRunContext {
  /// Carries every stage barrier, and tells the other ranks when this one fails.
  ClusterControlPlane* control_plane = nullptr;
  /// Describes this rank's registered memory and reads chunks that other ranks publish.
  RemoteMemory const* remote_memory = nullptr;
  /// Identifies the compiled plan and the run options. Every rank of a correct run computes the
  /// same value, and every stage barrier checks that they agree.
  std::uint64_t run_fingerprint = 0;
};

/**
 * @brief Runs lowered pipelines stage by stage and returns the final pipeline's result.
 *
 * The pipelines are read-only templates. The run builds its own operators from them, owns each
 * pipeline's operators as a group, and destroys a group once no other pipeline depends on it. The
 * final pipeline must run as a single instance, and its result sink provides the returned table.
 *
 * A run whose placement spans several ranks needs `cluster` and creates its own delivery service.
 * Each rank constructs only its own instances, ends every stage with a cluster barrier, and aborts
 * the cluster when it fails, so that the other ranks fail too instead of waiting.
 *
 * @param[in] pipelines        Pipelines in execution order. The last one produces the result.
 * @param[in] stages           Pipelines grouped into stages, in execution order. Each stage ends
 *                             with a barrier across all instances.
 * @param[in] catalog          Tables the scans read. Must outlive the returned table.
 * @param[in] placement        GPUs, instance and thread counts, hash partition count, and delivery
 *                             class override for this run.
 * @param[in] resources        Resources for each GPU, in the same order as `placement.gpus`. Their
 *                             buffers, worker streams, and owners must outlive the returned table.
 * @param[in] topology         How the GPUs are connected, used to assign scan work and, when
 *                             `exchange_backend` is null, to choose delivery classes.
 * @param[in] exchange_layout  Exchange layout the pipelines were lowered with.
 * @param[in] exchange_backend Backend that routes exchange chunks between instances. Null makes
 *                             the run create a `CUDAExchangeBackend` over `resources`, with
 *                             delivery classes chosen from `topology`, `exchange_layout`, and
 *                             `placement.exchange_delivery`. A non-null runtime is used as is and
 *                             must outlive the call. Must be null for a run across ranks.
 * @param[in] cluster          Control plane, remote memory, and run fingerprint for a run across
 *                             ranks. Ignored when the placement has a single rank.
 *
 * @return The final pipeline's result table on rank 0, and null on every other rank. Its columns
 *         use the stream of `resources[0]`.
 *
 * @throw LogicError if `pipelines` is empty, `resources` does not match `placement.gpus`, an input
 *        cache is bound to another memory resource, a pipeline lacks a source and sink, the final
 *        pipeline has no result sink, or a run across ranks lacks `cluster` or is given
 *        `exchange_backend`.
 * @throw NotImplementedError if the final pipeline runs as several instances, a multi-instance run
 *        has no parallel pipeline, `exchange_backend` is null and copy delivery is requested for
 *        the preserve layout, or a run across ranks uses the preserve layout.
 * @throw ClusterError if another rank fails.
 * @throw The first error raised while running operators, after every GPU has stopped.
 */
[[nodiscard]] std::unique_ptr<Table> execute_pipeline_stages(
  std::span<Pipeline const> pipelines,
  std::span<Stage const> stages,
  Catalog const& catalog,
  RunPlacement const& placement,
  std::span<ExecutionResource const> resources,
  MachineTopology const& topology,
  ExchangeLayout exchange_layout,
  ExchangeBackend* exchange_backend = nullptr,
  ClusterRunContext const* cluster  = nullptr);

}  // namespace dbcompiler
