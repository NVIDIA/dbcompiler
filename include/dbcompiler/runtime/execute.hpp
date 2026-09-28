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

#include <memory>
#include <span>
#include <vector>

namespace dbcompiler {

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

 private:
  struct Impl;
  GPUDeviceId device_;
  std::unique_ptr<Impl> impl_;
};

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
