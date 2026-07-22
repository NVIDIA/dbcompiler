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
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/nvtx.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

void validate_pipeline(std::span<Operator* const> pipeline)
{
  DBCOMPILER_EXPECTS(pipeline.size() >= 2,
                     "pipeline driver: pipeline must have at least 2 operators (source + sink)");
  for (auto* op : pipeline) {
    DBCOMPILER_EXPECTS(op != nullptr,
                       "pipeline driver: pipeline operator pointers must not be null");
  }
}

// Threads one source chunk through every intermediate streaming operator and hands it to the sink.
void process_chunk(std::span<Operator* const> pipeline,
                   std::unique_ptr<Table> table,
                   rmm::cuda_stream_view stream,
                   rmm::device_async_resource_ref mr)
{
  for (std::size_t op_idx = 1; op_idx + 1 < pipeline.size(); ++op_idx) {
    std::unique_ptr<Table> next;
    OperatorState streaming_state = pipeline[op_idx]->execute(std::move(table), next, stream, mr);
    DBCOMPILER_EXPECTS(streaming_state == OperatorState::finished,
                       "pipeline drivers do not handle operators emitting multiple chunks",
                       NotImplementedError);
    table = std::move(next);
  }

  Operator* sink = pipeline.back();
  std::unique_ptr<Table> sink_output;
  OperatorState sink_state = sink->execute(std::move(table), sink_output, stream, mr);
  DBCOMPILER_EXPECTS(sink_state == OperatorState::finished,
                     "pipeline drivers do not handle operators emitting multiple chunks",
                     NotImplementedError);
}

// Returns views of the first `num_streams` worker streams from a process-lifetime pool. The
// streams must outlive the driver call: sinks retain chunks that workers allocated on their
// streams, and rmm's stream-ordered deallocation needs those streams to still exist when the
// chunks are freed later. The pool is deliberately leaked so stream destruction cannot race CUDA
// context teardown at process exit.
std::vector<rmm::cuda_stream_view> acquire_worker_streams(SizeType num_streams)
{
  static std::mutex pool_mutex;
  static auto* pool = new std::deque<rmm::cuda_stream>();

  std::lock_guard<std::mutex> const lock(pool_mutex);
  while (pool->size() < static_cast<std::size_t>(num_streams)) {
    pool->emplace_back();
  }
  std::vector<rmm::cuda_stream_view> views;
  views.reserve(static_cast<std::size_t>(num_streams));
  for (SizeType stream_idx = 0; stream_idx < num_streams; ++stream_idx) {
    views.push_back((*pool)[static_cast<std::size_t>(stream_idx)].view());
  }
  return views;
}

// Pulls the source until it reports finished, processing every emitted chunk.
void run_pull_loop(std::span<Operator* const> pipeline,
                   rmm::cuda_stream_view stream,
                   rmm::device_async_resource_ref mr)
{
  Operator* source           = pipeline.front();
  OperatorState source_state = OperatorState::has_more_output;
  while (source_state == OperatorState::has_more_output) {
    std::unique_ptr<Table> table;
    source_state = source->execute(nullptr, table, stream, mr);
    DBCOMPILER_EXPECTS(table != nullptr || source_state == OperatorState::finished,
                       "pipeline driver: source returned null output before finishing");
    if (table != nullptr) { process_chunk(pipeline, std::move(table), stream, mr); }
  }
}

}  // namespace

void execute_single_thread(std::span<Operator* const> pipeline,
                           rmm::cuda_stream_view stream,
                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_FUNC_RANGE();

  validate_pipeline(pipeline);
  run_pull_loop(pipeline, stream, mr);

  for (auto* op : pipeline) {
    op->finalize(stream, mr);
  }
}

void execute_multi_thread(std::span<Operator* const> pipeline,
                          SizeType num_threads,
                          rmm::cuda_stream_view stream,
                          rmm::device_async_resource_ref mr)
{
  DBCOMPILER_FUNC_RANGE();

  validate_pipeline(pipeline);
  DBCOMPILER_EXPECTS(num_threads >= 1, "execute_multi_thread: num_threads must be positive");

  int device_id = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device_id));

  // Order the workers' streams after the work already enqueued on `stream` (e.g. operator
  // construction-time kernels) without synchronizing the host.
  cudaEvent_t upstream_ready = nullptr;
  DBCOMPILER_CUDA_TRY(cudaEventCreateWithFlags(&upstream_ready, cudaEventDisableTiming));
  DBCOMPILER_CUDA_TRY(cudaEventRecord(upstream_ready, stream.value()));

  std::vector<rmm::cuda_stream_view> worker_streams = acquire_worker_streams(num_threads);
  for (rmm::cuda_stream_view worker_stream : worker_streams) {
    DBCOMPILER_CUDA_TRY(
      cudaStreamWaitEvent(worker_stream.value(), upstream_ready, cudaEventWaitDefault));
  }

  std::mutex exception_mutex;
  std::exception_ptr first_exception;
  auto const worker = [&](rmm::cuda_stream_view worker_stream) {
    try {
      DBCOMPILER_CUDA_TRY(cudaSetDevice(device_id));
      run_pull_loop(pipeline, worker_stream, mr);
      // Lets finalize() run on `stream` without further cross-stream ordering.
      worker_stream.synchronize();
    } catch (...) {
      std::lock_guard<std::mutex> const lock(exception_mutex);
      if (!first_exception) { first_exception = std::current_exception(); }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(num_threads));
  for (SizeType thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
    threads.emplace_back(worker, worker_streams[thread_idx]);
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  DBCOMPILER_CUDA_TRY(cudaEventDestroy(upstream_ready));
  if (first_exception) { std::rethrow_exception(first_exception); }

  for (auto* op : pipeline) {
    op->finalize(stream, mr);
  }
}

}  // namespace dbcompiler
