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

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/memory_location.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace dbcompiler {

class ExecutionWorkers;

/// Resources used to order one GPU's workers after operator construction.
struct WorkerGroup {
  ExecutionWorkers* workers;
  rmm::cuda_stream_view upstream;
};

/**
 * @brief Reusable host workers, CUDA streams, and ordering events for one GPU.
 *
 * Calls on one team are serialized. Different teams have no shared execution lock. The owner must
 * outlive buffers allocated on its worker streams. Destruction stops and joins every worker before
 * destroying streams on their owning device.
 */
class ExecutionWorkers {
 public:
  explicit ExecutionWorkers(GPUDeviceId device, std::vector<int> cpus = {});
  ~ExecutionWorkers();
  ExecutionWorkers(ExecutionWorkers const&)            = delete;
  ExecutionWorkers& operator=(ExecutionWorkers const&) = delete;

  void execute(std::span<Operator* const> pipeline,
               SizeType num_threads,
               rmm::cuda_stream_view stream,
               rmm::device_async_resource_ref mr);
  void synchronize();

  /**
   * @brief Runs a task on a fixed total number of GPU-bound workers, including the caller.
   *
   * Worker t uses group t % groups.size(). The task receives the group index, worker index within
   * that group, and its stream. Streams wait for upstream construction work and are drained even
   * when a task fails. All tasks finish before the first error is rethrown. Runtime-owned threads
   * and streams are reused across stages and runs. Groups must have distinct devices.
   */
  static void run(std::span<WorkerGroup const> groups,
                  SizeType num_threads,
                  std::function<void(SizeType, SizeType, rmm::cuda_stream_view)> const& task);

 private:
  struct Impl;
  GPUDeviceId device_;
  std::unique_ptr<Impl> impl_;
};

/// Processes at most one source chunk, returning whether the source can emit more work.
/// A finished source can still emit its last chunk. This does not finalize or synchronize.
/// The caller validates that the span has a source and sink and contains no null pointers.
bool execute_pipeline_chunk(std::span<Operator* const> pipeline,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr);

/// Drains and finalizes operators from source to sink, routing drained output through the
/// remaining suffix. The caller must ensure no worker is still executing the pipeline.
void drain_and_finalize_pipeline(std::span<Operator* const> pipeline,
                                 rmm::cuda_stream_view stream,
                                 rmm::device_async_resource_ref mr);

/**
 * @brief Drives a linear operator pipeline to completion on a single thread.
 *
 * The pipeline is laid out as `[source, streaming0, streaming1, ..., sink]`. The first operator
 * is treated as a source (called with `nullptr` input) and pulled until it reports
 * `OperatorState::finished`. Each emitted chunk is threaded through every intermediate operator in
 * order, then handed to the sink. Once the source is exhausted, operators are drained and finalized
 * in source-to-sink order. Each drain output is threaded only through the operators after its
 * producer, so downstream operators receive every upstream tail before they are themselves drained
 * and finalized.
 *
 * Sinks own their results and expose them through sink-specific accessors (e.g.
 * `ReduceOperator::release_result()`). The runtime does not return any table; callers retrieve
 * results from the sink directly after this call returns.
 *
 * @param[in] pipeline Operators in source-to-sink order. Must contain at least two operators and
 *                     no null pointers.
 * @param[in] stream   CUDA stream on which every `execute()`, `drain()`, and `finalize()` runs.
 * @param[in] mr       Device memory resource passed through to every operator call.
 *
 * @throw LogicError if `pipeline.size() < 2` or any pointer is null.
 * @throw LogicError if drain() requests another call without producing output, or if the sink
 *                   produces drain output.
 * @throw NotImplementedError if a non-source operator emits multiple chunks for one input chunk.
 */
void execute_single_thread(std::span<Operator* const> pipeline,
                           rmm::cuda_stream_view stream,
                           rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
