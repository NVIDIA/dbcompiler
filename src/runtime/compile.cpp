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
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/fragment_cache.hpp>

#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <vector>

namespace dbcompiler {

namespace {

// Runs task indices [0, num_tasks) on up to num_threads worker threads. Each worker makes `context`
// current before taking work. Fails fast: once a task throws, no new task is started; the first
// captured exception (in worker order) is rethrown after all workers join.
// TODO: Can this be used for running pipelines as well?
void run_parallel(SizeType num_tasks,
                  SizeType num_threads,
                  CUcontext context,
                  std::function<void(SizeType)> const& task_fn)
{
  if (num_tasks == 0) { return; }
  SizeType const worker_count = std::min(num_threads, num_tasks);

  std::atomic<SizeType> next_task{0};
  std::atomic<bool> failed{false};
  std::vector<std::exception_ptr> worker_errors(worker_count);

  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  for (SizeType worker_idx = 0; worker_idx < worker_count; ++worker_idx) {
    workers.emplace_back([&, worker_idx] {
      try {
        DBCOMPILER_CU_TRY(cuCtxSetCurrent(context));
        while (!failed.load(std::memory_order_relaxed)) {
          // Keep fetching the next task index until we reach the end of the task list.
          SizeType const task_idx = next_task.fetch_add(1, std::memory_order_relaxed);
          if (task_idx >= num_tasks) { break; }
          task_fn(task_idx);
        }
      } catch (...) {
        worker_errors[worker_idx] = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  for (std::exception_ptr const& error : worker_errors) {
    if (error) { std::rethrow_exception(error); }
  }
}

}  // namespace

void compile_in_parallel(std::vector<CodeContainer*> const& containers, SizeType num_threads)
{
  std::unordered_set<CodeContainer const*> distinct_containers;
  for (CodeContainer* container : containers) {
    DBCOMPILER_EXPECTS(container != nullptr, "compile_in_parallel: container must not be null");
    DBCOMPILER_EXPECTS(!container->is_compiled(),
                       "compile_in_parallel: container is already compiled");
    DBCOMPILER_EXPECTS(distinct_containers.insert(container).second,
                       "compile_in_parallel: containers must be distinct");
  }

  // Gather every container's link units.
  std::vector<LinkUnit*> link_units;
  link_units.reserve(containers.size());
  for (CodeContainer* container : containers) {
    for (std::unique_ptr<LinkUnit> const& unit : container->units_) {
      link_units.push_back(unit.get());
    }
  }
  for (LinkUnit* unit : link_units) {
    DBCOMPILER_EXPECTS(!unit->is_compiled(),
                       "compile_in_parallel: a link unit is already compiled");
  }

  if (num_threads == 0) { num_threads = std::max(1u, std::thread::hardware_concurrency()); }

  // Select and validate the target architecture before starting the workers.
  initialize_jit_compiler();

  // Workers must make the caller's CUDA context current before touching the driver API.
  CUcontext context = nullptr;
  DBCOMPILER_CU_TRY(cuCtxGetCurrent(&context));
  DBCOMPILER_EXPECTS(context != nullptr,
                     "compile_in_parallel: no current CUDA context on the calling thread; make "
                     "any CUDA runtime API call before compiling");

  // Per-unit countdown of unfinished sources.
  struct LinkUnitState {
    LinkUnit* unit{};
    std::atomic<SizeType> remaining_sources{};
    uintmax_t kernel_object_bytes{};
  };
  std::vector<LinkUnitState> states(link_units.size());
  for (size_t unit_idx = 0; unit_idx < link_units.size(); ++unit_idx) {
    states[unit_idx].unit = link_units[unit_idx];
    states[unit_idx].remaining_sources.store(link_units[unit_idx]->num_compile_tasks(),
                                             std::memory_order_relaxed);
    for (KernelObject const& object : link_units[unit_idx]->kernel_objects_) {
      std::error_code size_error;
      uintmax_t const bytes = std::filesystem::file_size(object.path(), size_error);
      if (!size_error) { states[unit_idx].kernel_object_bytes += bytes; }
    }
  }

  // Object bytes are a good proxy for LTO link codegen time. Since all links run in parallel, the
  // overall time is bounded by the longest link. We sort the units by the object size so that we
  // can start the longest link first.
  std::vector<LinkUnitState*> link_order;
  link_order.reserve(states.size());
  for (LinkUnitState& state : states) {
    link_order.push_back(&state);
  }
  std::stable_sort(
    link_order.begin(), link_order.end(), [](LinkUnitState const* lhs, LinkUnitState const* rhs) {
      return lhs->kernel_object_bytes > rhs->kernel_object_bytes;
    });

  // Sentinel task index for a unit with no JIT sources. Still, we need to use nvJitLink to compile
  // it into binary.
  SizeType constexpr link_only_task = std::numeric_limits<SizeType>::max();

  struct SourceTask {
    LinkUnitState* state;
    SizeType task_idx;  // Local index of the compile task within the unit, or link_only_task.
  };
  std::vector<SourceTask> source_tasks;
  for (LinkUnitState* state : link_order) {
    SizeType const num_tasks = state->unit->num_compile_tasks();
    if (num_tasks == 0) {
      source_tasks.push_back(SourceTask{state, link_only_task});
      continue;
    }
    for (SizeType task_idx = 0; task_idx < num_tasks; ++task_idx) {
      source_tasks.push_back(SourceTask{state, task_idx});
    }
  }

  // Compiles each distinct fragment source once across the batch's link units.
  FragmentCache fragment_cache;

  run_parallel(static_cast<SizeType>(source_tasks.size()),
               num_threads,
               context,
               [&source_tasks, &fragment_cache](SizeType flat_idx) {
                 SourceTask const& task = source_tasks[flat_idx];
                 if (task.task_idx == link_only_task) {
                   task.state->unit->link_and_resolve();
                   return;
                 }
                 task.state->unit->run_compile_task(task.task_idx, &fragment_cache);
                 // acq_rel orders every worker's fragment writes before the link reads them.
                 if (task.state->remaining_sources.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                   task.state->unit->link_and_resolve();
                 }
               });
}

}  // namespace dbcompiler
