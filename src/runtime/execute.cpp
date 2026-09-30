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
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/cuda_event.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/nvtx.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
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

// Threads one chunk through the pipeline suffix beginning at `first_operator_idx`.
void process_chunk_from(std::span<Operator* const> pipeline,
                        std::size_t first_operator_idx,
                        std::unique_ptr<Table> table,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(first_operator_idx < pipeline.size(),
                     "pipeline driver: output has no downstream operator");
  for (std::size_t op_idx = first_operator_idx; op_idx + 1 < pipeline.size(); ++op_idx) {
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

// Drains and finalizes operators from source to sink. An operator's drained output passes through
// the not-yet-drained suffix, so downstream state sees every upstream tail before it is closed.
void drain_and_finalize(std::span<Operator* const> pipeline,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr)
{
  for (std::size_t op_idx = 0; op_idx < pipeline.size(); ++op_idx) {
    OperatorState drain_state = OperatorState::has_more_output;
    while (drain_state == OperatorState::has_more_output) {
      std::unique_ptr<Table> output;
      drain_state = pipeline[op_idx]->drain(output, stream, mr);
      DBCOMPILER_EXPECTS(output != nullptr || drain_state == OperatorState::finished,
                         "pipeline driver: operator returned null drain output before finishing");
      if (output != nullptr) {
        DBCOMPILER_EXPECTS(op_idx + 1 < pipeline.size(),
                           "pipeline driver: sink cannot emit drain output");
        process_chunk_from(pipeline, op_idx + 1, std::move(output), stream, mr);
      }
    }
    pipeline[op_idx]->finalize(stream, mr);
  }
}

// A team of worker threads reused across pipeline calls. A dispatch
// publishes one task, bumps a generation counter, and wakes every parked worker.
class WorkerTeam {
 public:
  ~WorkerTeam()
  {
    {
      std::lock_guard<std::mutex> const lock(mutex_);
      stopped_ = true;
    }
    task_available_.notify_all();
    for (std::thread& worker : workers_) {
      worker.join();
    }
  }

  // Runs task(0) on the caller and remaining indices on reusable threads, growing the team on
  // demand. Blocks until every invocation returns. The first exception thrown by any
  // worker is rethrown here after all workers finish; concurrent dispatches are serialized.
  void run(SizeType num_workers, std::function<void(SizeType)> const& task)
  {
    std::lock_guard<std::mutex> const dispatch_lock(dispatch_mutex_);
    std::unique_lock<std::mutex> lock(mutex_);
    while (workers_.size() < static_cast<std::size_t>(num_workers - 1)) {
      SizeType const worker_idx = static_cast<SizeType>(workers_.size());
      workers_.emplace_back([this, worker_idx] { worker_loop(worker_idx); });
    }
    task_            = &task;
    num_active_      = num_workers - 1;
    num_finished_    = 0;
    first_exception_ = nullptr;
    ++generation_;
    task_available_.notify_all();
    lock.unlock();
    std::exception_ptr caller_error;
    try {
      task(0);
    } catch (...) {
      caller_error = std::current_exception();
    }
    lock.lock();
    if (caller_error && !first_exception_) { first_exception_ = caller_error; }
    team_finished_.wait(lock, [this] { return num_finished_ == num_active_; });
    task_ = nullptr;
    if (first_exception_) { std::rethrow_exception(first_exception_); }
  }

 private:
  void worker_loop(SizeType worker_idx)
  {
    std::uint64_t last_seen_generation = 0;
    while (true) {
      std::function<void(SizeType)> const* task = nullptr;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        task_available_.wait(lock, [&] { return stopped_ || generation_ != last_seen_generation; });
        if (stopped_) { return; }
        last_seen_generation = generation_;
        // Workers whose index is beyond the number of workers specified in `run()` sit this
        // generation out.
        if (worker_idx < num_active_) { task = task_; }
      }
      if (task == nullptr) { continue; }
      std::exception_ptr exception;
      try {
        (*task)(worker_idx + 1);
      } catch (...) {
        exception = std::current_exception();
      }
      std::lock_guard<std::mutex> const lock(mutex_);
      if (exception && !first_exception_) { first_exception_ = std::move(exception); }
      if (++num_finished_ == num_active_) { team_finished_.notify_one(); }
    }
  }

  bool stopped_ = false;
  std::mutex dispatch_mutex_;  ///< Serializes run() so only one team dispatch is in flight.
  std::mutex mutex_;           ///< Guards every field below.
  std::condition_variable task_available_;
  std::condition_variable team_finished_;
  std::vector<std::thread> workers_;
  std::function<void(SizeType)> const* task_ = nullptr;  ///< Caller-owned; valid while running.
  std::uint64_t generation_                  = 0;
  SizeType num_active_                       = 0;
  SizeType num_finished_                     = 0;
  std::exception_ptr first_exception_;
};

// Pulls the source until it reports finished, processing every emitted chunk.
void run_pull_loop(std::span<Operator* const> pipeline,
                   rmm::cuda_stream_view stream,
                   rmm::device_async_resource_ref mr)
{
  while (execute_pipeline_chunk(pipeline, stream, mr)) {}
}

}  // namespace

void drain_and_finalize_pipeline(std::span<Operator* const> pipeline,
                                 rmm::cuda_stream_view stream,
                                 rmm::device_async_resource_ref mr)
{ drain_and_finalize(pipeline, stream, mr); }

bool execute_pipeline_chunk(std::span<Operator* const> pipeline,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr)
{
  std::unique_ptr<Table> table;
  OperatorState const state = pipeline.front()->execute(nullptr, table, stream, mr);
  DBCOMPILER_EXPECTS(table != nullptr || state == OperatorState::finished,
                     "pipeline driver: source returned null output before finishing");
  if (table != nullptr) { process_chunk_from(pipeline, 1, std::move(table), stream, mr); }
  return state == OperatorState::has_more_output;
}

void execute_single_thread(std::span<Operator* const> pipeline,
                           rmm::cuda_stream_view stream,
                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_FUNC_RANGE();

  validate_pipeline(pipeline);
  run_pull_loop(pipeline, stream, mr);

  drain_and_finalize_pipeline(pipeline, stream, mr);
}

struct ExecutionWorkers::Impl {
  std::vector<int> cpus;
  std::mutex call_mutex;
  std::deque<rmm::cuda_stream> streams;
  CudaEvent upstream_ready;
  WorkerTeam team;
};

ExecutionWorkers::ExecutionWorkers(GPUDeviceId device, std::vector<int> cpus) : device_{device}
{
  CUDADeviceGuard const guard{device};
  impl_       = std::make_unique<Impl>();
  impl_->cpus = std::move(cpus);
}

ExecutionWorkers::~ExecutionWorkers()
{
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{device_.value}};
  for (rmm::cuda_stream const& stream : impl_->streams) {
    static_cast<void>(cudaStreamSynchronize(stream.value()));
  }
  impl_.reset();
}

void ExecutionWorkers::synchronize()
{
  CUDADeviceGuard const guard{device_};
  std::lock_guard<std::mutex> const lock(impl_->call_mutex);
  std::exception_ptr error;
  for (rmm::cuda_stream const& stream : impl_->streams) {
    try {
      stream.synchronize();
    } catch (...) {
      if (!error) { error = std::current_exception(); }
    }
  }
  if (error) { std::rethrow_exception(error); }
}

void ExecutionWorkers::execute(std::span<Operator* const> pipeline,
                               SizeType num_threads,
                               rmm::cuda_stream_view stream,
                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_FUNC_RANGE();
  validate_pipeline(pipeline);
  DBCOMPILER_EXPECTS(num_threads >= 1, "ExecutionWorkers: num_threads must be positive");
  CUDADeviceGuard const guard{device_};
  WorkerGroup const group{this, stream};
  ExecutionWorkers::run(std::span{&group, 1},
                        num_threads,
                        [&](SizeType, SizeType, rmm::cuda_stream_view worker_stream) {
                          run_pull_loop(pipeline, worker_stream, mr);
                        });
  drain_and_finalize_pipeline(pipeline, stream, mr);
}

void ExecutionWorkers::run(
  std::span<WorkerGroup const> groups,
  SizeType num_threads,
  std::function<void(SizeType, SizeType, rmm::cuda_stream_view)> const& task)
{
  DBCOMPILER_EXPECTS(!groups.empty() && num_threads >= groups.size(),
                     "ExecutionWorkers requires at least one thread per GPU");
  std::vector<ExecutionWorkers*> ordered;
  for (WorkerGroup const& group : groups) {
    DBCOMPILER_EXPECTS(group.workers != nullptr, "Missing GPU workers");
    ordered.push_back(group.workers);
  }
  std::sort(ordered.begin(), ordered.end(), [](auto* left, auto* right) {
    return left->device_.value < right->device_.value;
  });
  std::vector<std::unique_lock<std::mutex>> locks;
  for (std::size_t group_idx = 0; group_idx < ordered.size(); ++group_idx) {
    DBCOMPILER_EXPECTS(
      group_idx == 0 || ordered[group_idx - 1]->device_ != ordered[group_idx]->device_,
      "Worker groups must use distinct GPUs");
    locks.emplace_back(ordered[group_idx]->impl_->call_mutex);
  }
  try {
    for (SizeType group_idx = 0; group_idx < groups.size(); ++group_idx) {
      ExecutionWorkers& workers = *groups[group_idx].workers;
      CUDADeviceGuard const guard{workers.device_};
      SizeType const count = (num_threads - 1 - group_idx) / groups.size() + 1;
      while (workers.impl_->streams.size() < count) {
        workers.impl_->streams.emplace_back();
      }
      workers.impl_->upstream_ready.record(groups[group_idx].upstream);
      for (SizeType worker_idx = 0; worker_idx < count; ++worker_idx) {
        workers.impl_->upstream_ready.stream_wait(workers.impl_->streams[worker_idx].view());
      }
    }
    std::vector<int> const allowed_cpus = current_cpu_affinity();
    groups.front().workers->impl_->team.run(num_threads, [&](SizeType worker_idx) {
      SizeType const group_idx  = worker_idx % groups.size();
      SizeType const local_idx  = worker_idx / groups.size();
      ExecutionWorkers& workers = *groups[group_idx].workers;
      CUDADeviceGuard const guard{workers.device_};
      CPUAffinityGuard const affinity{workers.impl_->cpus, allowed_cpus};
      rmm::cuda_stream_view const stream = workers.impl_->streams[local_idx].view();
      std::exception_ptr error;
      try {
        task(group_idx, local_idx, stream);
      } catch (...) {
        error = std::current_exception();
      }
      try {
        stream.synchronize();
      } catch (...) {
        if (!error) { error = std::current_exception(); }
      }
      if (error) { std::rethrow_exception(error); }
    });
  } catch (...) {
    // Setup and affinity failures can happen before a worker enters its task wrapper. Account
    // for streams already ordered or used by the dispatch before propagating the original error.
    for (ExecutionWorkers* workers : ordered) {
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{workers->device_.value}};
      for (auto const& stream : workers->impl_->streams) {
        static_cast<void>(cudaStreamSynchronize(stream.value()));
      }
    }
    throw;
  }
}

}  // namespace dbcompiler
