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
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>

#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <system_error>
#include <thread>
#include <utility>

namespace dbcompiler {

namespace {

// Task index for a unit without JIT sources. It still needs nvJitLink to turn its kernel objects
// into a module.
constexpr SizeType link_only_task = std::numeric_limits<SizeType>::max();

}  // namespace

/// One `submit` call: its steps, their progress, and its outcome.
struct JitCompileService::Submission {
  struct UnitProgress {
    LinkUnit* unit = nullptr;
    std::atomic<SizeType> remaining_sources{0};  ///< Sources of the unit not yet compiled.
  };

  /// Compiles source `source_idx` of `unit`, or links `unit` if `source_idx` is link_only_task.
  struct Task {
    UnitProgress* unit;
    SizeType source_idx;
  };

  explicit Submission(std::size_t num_units) : units(num_units) {}

  /// Context that was current on the submitting thread. Workers run the tasks with it.
  CUcontext context = nullptr;
  std::vector<CodeContainer*> containers;  ///< Compiling until the submission finishes.
  std::vector<UnitProgress> units;
  std::vector<Task> tasks;  ///< In dispatch order of the units (decreasing total on-disk size of
                            ///< each unit's precompiled input objects)
  SizeType next_task = 0;   ///< Next task to dispatch. Guarded by the service's mutex.
  std::atomic<SizeType> unfinished_tasks{0};
  std::atomic<bool> failed{false};

  std::mutex mutex;  ///< Guards the members below.
  std::condition_variable finished_cv;
  bool finished = false;
  std::exception_ptr first_error;
};

struct JitCompileService::Impl {
  // Queues every task of `submission`. Either all of them are queued or, if this throws, none.
  void enqueue(std::shared_ptr<Submission> submission);
  void worker_loop();

  std::size_t max_workers = 1;

  std::mutex mutex;  ///< Guards the members below.
  std::condition_variable work_available;
  std::deque<std::shared_ptr<Submission>> queue;  ///< Submissions with undispatched tasks.
  std::size_t queued_tasks = 0;                   ///< Undispatched tasks across the queue.
  std::vector<std::thread> workers;
  std::size_t idle_workers = 0;
  bool stopping            = false;
};

void JitCompileService::Impl::enqueue(std::shared_ptr<Submission> submission)
{
  std::size_t const num_tasks = submission->tasks.size();
  {
    std::lock_guard<std::mutex> const lock(mutex);
    // Start a worker for each queued task that the idle workers cannot take, within the limit.
    std::size_t const waiting_tasks = queued_tasks + num_tasks;
    std::size_t const wanted   = waiting_tasks > idle_workers ? waiting_tasks - idle_workers : 0;
    std::size_t const to_start = std::min(wanted, max_workers - workers.size());
    for (std::size_t start_idx = 0; start_idx < to_start; ++start_idx) {
      try {
        workers.emplace_back([this] { worker_loop(); });
      } catch (...) {
        // Fewer workers only reduce parallelism. Without any worker, nothing would run the tasks.
        if (workers.empty()) { throw; }
        break;
      }
    }
    queue.push_back(std::move(submission));
    queued_tasks += num_tasks;
  }
  work_available.notify_all();
}

void JitCompileService::Impl::worker_loop()
{
  std::unique_lock<std::mutex> lock(mutex);
  while (true) {
    ++idle_workers;
    work_available.wait(lock, [this] { return stopping || !queue.empty(); });
    --idle_workers;
    // A stopping service still drains its queue, so every submitted task runs.
    if (queue.empty()) { return; }
    std::shared_ptr<Submission> submission = queue.front();
    SizeType const task_idx                = submission->next_task++;
    if (submission->next_task == submission->tasks.size()) { queue.pop_front(); }
    --queued_tasks;
    lock.unlock();
    // Set the context before every task rather than tracking the last one set, because a task can
    // leave a different context current (e.g., CUDADeviceGuard selects the primary context). A
    // failed switch fails the task instead of leaving its submission waiting forever.
    std::exception_ptr context_error;
    try {
      DBCOMPILER_CU_TRY(cuCtxSetCurrent(submission->context));
    } catch (...) {
      context_error = std::current_exception();
    }
    run_task(*submission, task_idx, context_error);
    submission.reset();
    lock.lock();
  }
}

JitCompileService::Handle::Handle(std::shared_ptr<Submission> submission)
  : submission_{std::move(submission)}
{
}

bool JitCompileService::Handle::is_ready() const
{
  DBCOMPILER_EXPECTS(submission_ != nullptr, "JitCompileService::Handle: the handle is empty");
  std::lock_guard<std::mutex> const lock(submission_->mutex);
  return submission_->finished;
}

void JitCompileService::Handle::wait() const
{
  DBCOMPILER_EXPECTS(submission_ != nullptr, "JitCompileService::Handle: the handle is empty");
  std::unique_lock<std::mutex> lock(submission_->mutex);
  submission_->finished_cv.wait(lock, [this] { return submission_->finished; });
  if (submission_->first_error) { std::rethrow_exception(submission_->first_error); }
}

JitCompileService::JitCompileService(SizeType num_threads) : impl_{std::make_unique<Impl>()}
{
  impl_->max_workers =
    num_threads > 0 ? num_threads : std::max(1u, std::thread::hardware_concurrency());
}

JitCompileService::~JitCompileService()
{
  {
    std::lock_guard<std::mutex> const lock(impl_->mutex);
    impl_->stopping = true;
  }
  impl_->work_available.notify_all();
  for (std::thread& worker : impl_->workers) {
    worker.join();
  }
}

JitCompileService::Handle JitCompileService::submit(std::vector<CodeContainer*> const& containers)
{
  CUcontext context = nullptr;
  DBCOMPILER_CU_TRY(cuCtxGetCurrent(&context));
  DBCOMPILER_EXPECTS(context != nullptr,
                     "JitCompileService::submit: no current CUDA context on the calling thread; "
                     "make any CUDA runtime API call before submitting");
  // Select and validate the target architecture before any worker compiles.
  initialize_jit_compiler();

  // Claim each container by moving it from not compiled to compiling, so a concurrent submit
  // cannot queue it too.
  std::vector<CodeContainer*> claimed;
  claimed.reserve(containers.size());
  std::vector<LinkUnit*> link_units;
  try {
    for (CodeContainer* container : containers) {
      DBCOMPILER_EXPECTS(container != nullptr, "JitCompileService: container must not be null");
      CompileState observed  = CompileState::not_compiled;
      bool const claimed_now = container->state_.compare_exchange_strong(
        observed, CompileState::compiling, std::memory_order_acq_rel, std::memory_order_acquire);
      DBCOMPILER_EXPECTS(claimed_now || observed != CompileState::compiling,
                         "JitCompileService: a container appears twice or belongs to an "
                         "unfinished submission");
      DBCOMPILER_EXPECTS(claimed_now || observed != CompileState::compiled,
                         "JitCompileService: container is already compiled");
      DBCOMPILER_EXPECTS(claimed_now, "JitCompileService: container failed to compile earlier");
      claimed.push_back(container);
      for (std::unique_ptr<LinkUnit> const& unit : container->units_) {
        link_units.push_back(unit.get());
      }
    }
  } catch (...) {
    release_claims(claimed);
    throw;
  }

  std::shared_ptr<Submission> submission;
  try {
    submission             = std::make_shared<Submission>(link_units.size());
    submission->context    = context;
    submission->containers = claimed;

    // Kernel-object bytes are a proxy for link codegen time. A submission takes at least as long
    // as its longest link, so the largest units start first.
    std::vector<std::uintmax_t> kernel_object_bytes(link_units.size(), 0);
    for (std::size_t unit_idx = 0; unit_idx < link_units.size(); ++unit_idx) {
      LinkUnit* const unit             = link_units[unit_idx];
      submission->units[unit_idx].unit = unit;
      submission->units[unit_idx].remaining_sources.store(unit->num_compile_tasks(),
                                                          std::memory_order_relaxed);
      for (KernelObject const& object : unit->kernel_objects_) {
        std::error_code size_error;
        std::uintmax_t const bytes = std::filesystem::file_size(object.path(), size_error);
        if (!size_error) { kernel_object_bytes[unit_idx] += bytes; }
      }
    }
    std::vector<std::size_t> unit_order(link_units.size());
    std::iota(unit_order.begin(), unit_order.end(), std::size_t{0});
    std::stable_sort(unit_order.begin(), unit_order.end(), [&](std::size_t lhs, std::size_t rhs) {
      return kernel_object_bytes[lhs] > kernel_object_bytes[rhs];
    });
    for (std::size_t unit_idx : unit_order) {
      Submission::UnitProgress& progress = submission->units[unit_idx];
      SizeType const num_sources         = progress.unit->num_compile_tasks();
      if (num_sources == 0) {
        submission->tasks.push_back(Submission::Task{&progress, link_only_task});
        continue;
      }
      for (SizeType source_idx = 0; source_idx < num_sources; ++source_idx) {
        submission->tasks.push_back(Submission::Task{&progress, source_idx});
      }
    }
    submission->unfinished_tasks.store(static_cast<SizeType>(submission->tasks.size()),
                                       std::memory_order_relaxed);
    if (!submission->tasks.empty()) { impl_->enqueue(submission); }
  } catch (...) {
    // Nothing was queued, so no worker uses the claimed containers.
    release_claims(claimed);
    throw;
  }
  if (submission->tasks.empty()) { finish(*submission); }
  return Handle{std::move(submission)};
}

void JitCompileService::run_task(Submission& submission,
                                 SizeType task_idx,
                                 std::exception_ptr const& context_error)
{
  Submission::Task const task = submission.tasks[task_idx];
  // After a failure, the submission's remaining tasks are skipped rather than started.
  if (!submission.failed.load(std::memory_order_acquire)) {
    try {
      if (context_error) { std::rethrow_exception(context_error); }
      LinkUnit& unit   = *task.unit->unit;
      bool should_link = task.source_idx == link_only_task;
      if (!should_link) {
        unit.run_compile_task(task.source_idx);
        // acq_rel orders every worker's fragment writes before the link reads them.
        should_link = task.unit->remaining_sources.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
                      !submission.failed.load(std::memory_order_acquire);
      }
      if (should_link) { unit.link_and_resolve(); }
    } catch (...) {
      std::lock_guard<std::mutex> const lock(submission.mutex);
      if (!submission.first_error) { submission.first_error = std::current_exception(); }
      submission.failed.store(true, std::memory_order_release);
    }
  }
  // acq_rel makes every task's effects visible to the thread that finishes the submission.
  if (submission.unfinished_tasks.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    finish(submission);
  }
}

void JitCompileService::finish(Submission& submission)
{
  // Every task has finished or been skipped, so no worker touches these units anymore. A container
  // whose units did not all link is failed for good, even if its own steps were only skipped.
  for (CodeContainer* container : submission.containers) {
    bool const linked =
      std::all_of(container->units_.begin(),
                  container->units_.end(),
                  [](std::unique_ptr<LinkUnit> const& unit) { return unit->is_compiled(); });
    container->state_.store(linked ? CompileState::compiled : CompileState::failed,
                            std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> const lock(submission.mutex);
    submission.finished = true;
  }
  submission.finished_cv.notify_all();
}

void JitCompileService::release_claims(std::vector<CodeContainer*> const& containers)
{
  for (CodeContainer* container : containers) {
    container->state_.store(CompileState::not_compiled, std::memory_order_release);
  }
}

}  // namespace dbcompiler
