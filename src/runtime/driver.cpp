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

#include "concrete_operator_blueprints.hpp"
#include "operator_blueprint.hpp"
#include "pipeline_lifetime.hpp"
#include "plan_lowering.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <algorithm>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

/**
 * @brief Owns the mutable operator instances and dependency counts for one query execution.
 */
class QueryExecution {
 public:
  QueryExecution(std::span<Pipeline const> pipelines,
                 Catalog const& catalog,
                 ExecuteOptions const& options,
                 rmm::cuda_stream_view stream,
                 rmm::device_async_resource_ref mr,
                 ExecutionWorkers* workers,
                 MachineTopology const& topology)
    : pipelines_{pipelines},
      catalog_{catalog},
      num_threads_{options.num_threads},
      staging_mr_{options.staging_mr},
      input_cache_{options.input_cache},
      io_cache_{options.io_cache},
      stream_{stream},
      mr_{mr},
      workers_{workers},
      slots_(pipelines.size()),
      pipeline_endpoints_(pipelines.size(), nullptr),
      lifetime_{pipelines}
  {
    DBCOMPILER_EXPECTS(!pipelines_.empty(), "QueryExecution requires at least one pipeline");
    DBCOMPILER_EXPECTS(num_threads_ > 0, "QueryExecution requires at least one worker thread");
    DBCOMPILER_EXPECTS(input_cache_ == nullptr || input_cache_->is_bound_to(mr_),
                       "QueryExecution requires the input cache and execution to use the same "
                       "device memory resource");
    int current_device = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&current_device));
    GPUDeviceId const selected{current_device};
    for (Pipeline const& pipeline : pipelines_) {
      for (auto const& blueprint : pipeline.operators) {
        auto const* scan = dynamic_cast<TableScanBlueprint const*>(blueprint.get());
        if (scan != nullptr) {
          ScanWorkAssignment assignment{
            catalog_, scan->table_name(), std::span{&selected, 1}, topology};
          scan_work_.emplace(scan, assignment.for_device(selected));
        }
      }
    }
  }

  ~QueryExecution()
  {
    if (!succeeded_) {
      // Operator destructors may release buffers referenced by submitted kernels, including work
      // launched while constructing an operator that subsequently threw.
      try {
        stream_.synchronize();
      } catch (...) {
      }
      if (workers_ != nullptr) {
        try {
          workers_->synchronize();
        } catch (...) {
        }
      }
    }
  }

  [[nodiscard]] std::unique_ptr<Table> run()
  {
    for (PipelineId pipeline_id = 0; pipeline_id < pipelines_.size(); ++pipeline_id) {
      run_pipeline(pipeline_id);
    }

    PipelineId const final_pipeline_id = static_cast<PipelineId>(pipelines_.size() - 1);
    ResultSink* const result_sink =
      dynamic_cast<ResultSink*>(pipeline_endpoints_[final_pipeline_id]);
    DBCOMPILER_EXPECTS(result_sink != nullptr,
                       "CompiledQuery: the final pipeline endpoint has no table result");
    std::unique_ptr<Table> result = result_sink->release_result();

    final_result_pending_ = false;
    sweep_releasable_pipelines();
    DBCOMPILER_EXPECTS(
      std::all_of(
        slots_.begin(), slots_.end(), [](PipelineSlot const& slot) { return slot.released; }),
      "CompiledQuery: pipeline residues remain live after extracting the final result");
    // Results may contain worker allocations. Retarget their frees to the caller's stream, while
    // preserving the release stream of position lists still shared with catalog storage.
    std::unordered_map<PositionList*, long> result_position_references;
    for (SizeType column_idx = 0; column_idx < result->num_columns(); ++column_idx) {
      Column* column = result->column(column_idx);
      column->set_stream(stream_, data_buffer | varlen_buffer | validity_buffer);
      if (column->pos_list() != nullptr) { ++result_position_references[column->pos_list().get()]; }
    }
    for (SizeType column_idx = 0; column_idx < result->num_columns(); ++column_idx) {
      auto const& positions = result->column(column_idx)->pos_list();
      if (positions != nullptr &&
          positions.use_count() == result_position_references.at(positions.get())) {
        positions->set_stream(stream_);
      }
    }
    succeeded_ = true;
    return result;
  }

 private:
  // PipelineSlot stores the mutable, per-execution state for one immutable compiled Pipeline.
  struct PipelineSlot {
    // Owns operator instances created from blueprints. After execution, only the sink/endpoint is
    // retained.
    std::vector<std::unique_ptr<Operator>> operators;
    // Pins held while endpoint storage may still be borrowed.
    CachedColumnPinSet escaping_cache_pins;
    // Records that the pipeline has run and prevents duplicate execution.
    bool completed{false};
    // Records that its retained endpoint has been destroyed after all dependencies are gone.
    bool released{false};
    // Prevents repeated sweeps from invoking the endpoint's partial-release hook more than once.
    bool execution_state_released{false};
  };

  void run_pipeline(PipelineId pipeline_id)
  {
    Pipeline const& pipeline = pipelines_[pipeline_id];
    PipelineSlot& slot       = slots_[pipeline_id];
    DBCOMPILER_EXPECTS(slot.operators.empty() && !slot.completed,
                       "CompiledQuery: pipeline executed more than once in one run");

    // Creates operator instances from the pipeline's blueprints.
    RunContext context{&catalog_,
                       staging_mr_,
                       pipeline_endpoints_,
                       stream_,
                       mr_,
                       input_cache_,
                       &slot.escaping_cache_pins};
    context.io_cache = io_cache_;
    slot.operators.reserve(pipeline.operators.size());
    std::vector<Operator*> pipeline_operators;
    pipeline_operators.reserve(pipeline.operators.size());
    for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipeline.operators) {
      auto const scan   = scan_work_.find(blueprint.get());
      context.scan_work = scan == scan_work_.end() ? nullptr : &scan->second;
      slot.operators.push_back(blueprint->make_operator(context));
      pipeline_operators.push_back(slot.operators.back().get());
    }

    if (num_threads_ > 1) {
      workers_->execute(pipeline_operators, num_threads_, stream_, mr_);
    } else {
      execute_single_thread(pipeline_operators, stream_, mr_);
    }

    // All operators have finalized. Destroy sources and streaming operators now. Cached scans
    // release their pipeline-retained pins here. Only the sink may still own live state.
    std::unique_ptr<Operator> endpoint = std::move(slot.operators.back());
    slot.operators.clear();
    slot.operators.push_back(std::move(endpoint));
    pipeline_endpoints_[pipeline_id] = slot.operators.back().get();
    slot.completed                   = true;

    lifetime_.release_completion_dependencies(pipeline_id);
    sweep_releasable_pipelines();
  }

  void sweep_releasable_pipelines()
  {
    bool released_pipeline = true;
    while (released_pipeline) {
      released_pipeline = false;
      for (PipelineId reverse_idx = static_cast<PipelineId>(pipelines_.size()); reverse_idx > 0;
           --reverse_idx) {
        PipelineId const pipeline_id = reverse_idx - 1;
        PipelineSlot& slot           = slots_[pipeline_id];
        if (!slot.completed || slot.released) { continue; }
        // is_pending_final identifies the last pipeline while its result is still waiting to be
        // extracted. Even with no remaining dependencies, its endpoint cannot be destroyed because
        // it owns the query result.
        bool const is_pending_final = final_result_pending_ && pipeline_id + 1 == pipelines_.size();
        if (is_pending_final || !lifetime_.can_release(pipeline_id)) {
          // With no execution dependencies, only retained storage or the pending final result can
          // require this endpoint. Let it discard resources that neither obligation needs while
          // preserving the endpoint itself.
          if (!slot.execution_state_released &&
              lifetime_.can_release_execution_state(pipeline_id)) {
            pipeline_endpoints_[pipeline_id]->release_execution_state();
            slot.execution_state_released = true;
          }
          continue;
        }

        // Consumers have larger IDs, so descending order destroys a consumer before any owner
        // that becomes releasable as a consequence.
        pipeline_endpoints_[pipeline_id] = nullptr;
        slot.operators.clear();
        slot.escaping_cache_pins.clear();
        slot.released = true;
        lifetime_.release_retained_dependencies(pipeline_id);
        released_pipeline = true;
      }
    }
  }

  std::span<Pipeline const> pipelines_;
  Catalog const& catalog_;
  SizeType num_threads_;
  std::optional<rmm::host_device_async_resource_ref> staging_mr_;
  DeviceInputCache* input_cache_;
  io::IOCache* io_cache_;
  rmm::cuda_stream_view stream_;
  rmm::device_async_resource_ref mr_;
  ExecutionWorkers* workers_;
  bool succeeded_ = false;
  std::unordered_map<OperatorBlueprint const*, ScanWork> scan_work_;
  std::vector<PipelineSlot> slots_;
  std::vector<Operator*> pipeline_endpoints_;
  PipelineLifetimeTracker lifetime_;
  bool final_result_pending_{true};
};

}  // namespace

CompiledQuery::CompiledQuery(CompiledQuery&&) noexcept            = default;
CompiledQuery& CompiledQuery::operator=(CompiledQuery&&) noexcept = default;
CompiledQuery::~CompiledQuery()                                   = default;

std::unique_ptr<Table> CompiledQuery::execute(Catalog const& catalog,
                                              rmm::cuda_stream_view stream,
                                              rmm::device_async_resource_ref mr,
                                              ExecuteOptions const& options) const
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  GPUDeviceId const selected{device};
  MachineTopology const topology = MachineTopology::discover();
  std::vector<int> cpus;
  for (CpuNumaNode const& node : topology.cpu_topology().nodes) {
    if (topology.host_node(selected) == node.id) { cpus = node.cpus; }
  }
  CPUAffinityGuard const affinity{cpus};
  prepare(std::span{&selected, 1});
  DBCOMPILER_EXPECTS(options.input_cache == nullptr || options.input_cache->is_bound_to(mr),
                     "QueryExecution requires the input cache and execution to use the same "
                     "device memory resource");
  std::unique_ptr<ExecutionWorkers> workers;
  if (options.num_threads > 1) { workers = std::make_unique<ExecutionWorkers>(selected, cpus); }
  try {
    auto result =
      QueryExecution{pipelines_, catalog, options, stream, mr, workers.get(), topology}.run();
    if (options.input_cache != nullptr) { options.input_cache->retarget_unpinned_entries(stream); }
    return result;
  } catch (...) {
    // QueryExecution has already drained the failed run and released its pins. Cache entries can
    // survive both successful and failed runs, so neither path may leave frees on retired streams.
    if (options.input_cache != nullptr) { options.input_cache->retarget_unpinned_entries(stream); }
    throw;
  }
}

std::unique_ptr<Table> CompiledQuery::execute(Catalog const& catalog,
                                              GPURuntime& runtime,
                                              ExecuteOptions options) const
{
  auto execution = runtime.acquire_execution();
  CUDADeviceGuard const guard{runtime.device()};
  CPUAffinityGuard const affinity{
    runtime.host_runtime() == nullptr ? std::vector<int>{} : runtime.host_runtime()->cpus()};
  GPUDeviceId const selected = runtime.device();
  prepare(std::span{&selected, 1});
  DBCOMPILER_EXPECTS(options.input_cache == nullptr || options.input_cache == runtime.input_cache(),
                     "CompiledQuery requires the selected runtime's input cache");
  options.input_cache = runtime.input_cache();
  for (Pipeline const& pipeline : pipelines_) {
    for (auto const& blueprint : pipeline.operators) {
      auto const* scan = dynamic_cast<TableScanBlueprint const*>(blueprint.get());
      if (scan != nullptr && catalog.is_file_backed(scan->table_name())) {
        DBCOMPILER_EXPECTS(runtime.host_runtime() != nullptr,
                           "File scan requires a known CPU NUMA home",
                           NotImplementedError);
        options.staging_mr = runtime.host_runtime()->staging_mr();
        options.io_cache   = runtime.host_runtime()->io_cache();
      }
    }
  }
  auto result = QueryExecution{pipelines_,
                               catalog,
                               options,
                               runtime.stream(),
                               runtime.mr(),
                               &runtime.workers(),
                               runtime.topology()}
                  .run();
  runtime.synchronize();
  return result;
}

void CompiledQuery::prepare(std::span<GPUDeviceId const> devices) const
{
  for (Pipeline const& pipeline : pipelines_) {
    for (auto const& blueprint : pipeline.operators) {
      CodeContainer* container = blueprint->code_container();
      if (container == nullptr) { continue; }
      for (GPUDeviceId device : devices) {
        container->prepare(device);
      }
    }
  }
}

JitTimings CompiledQuery::jit_timings() const
{
  JitTimings total{};
  for (Pipeline const& pipeline : pipelines_) {
    for (auto const& blueprint : pipeline.operators) {
      CodeContainer* container = blueprint->code_container();
      if (container == nullptr) { continue; }
      JitTimings const timings = container->jit_timings();
      total.compile_ms += timings.compile_ms;
      total.fatbin_load_ms += timings.fatbin_load_ms;
      total.jitlink_ms += timings.jitlink_ms;
      total.module_load_ms += timings.module_load_ms;
      total.ltoir_size += timings.ltoir_size;
      total.kernel_object_size += timings.kernel_object_size;
      total.cubin_size += timings.cubin_size;
      total.deduped_fragments += timings.deduped_fragments;
      total.link_count += timings.link_count;
      total.module_load_count += timings.module_load_count;
    }
  }
  return total;
}

CompiledQuery compile_plan(PlanNode const& root, Catalog const& catalog)
{
  initialize_jit_compiler();

  CompiledQuery query;
  query.pipelines_ = PlanLowering{catalog}.lower(root);

  // Catch a malformed pipeline while compiling rather than when it is about to run.
  DBCOMPILER_EXPECTS(!query.pipelines_.empty(), "compile_plan: the plan produced no pipeline");
  for (Pipeline const& pipeline : query.pipelines_) {
    DBCOMPILER_EXPECTS(
      pipeline.operators.size() >= 2,
      "compile_plan: a pipeline needs at least two operators, a source and a sink");
    DBCOMPILER_EXPECTS(pipeline.operators.back()->is_pipeline_sink(),
                       "compile_plan: a pipeline's last operator must be a sink");
  }
  DBCOMPILER_EXPECTS(query.pipelines_.back().operators.back()->is_result_sink(),
                     "compile_plan: the final pipeline must produce a table result");

  // Compiling everything together lets the whole query's code build in parallel.
  std::vector<CodeContainer*> containers;
  for (Pipeline const& pipeline : query.pipelines_) {
    for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipeline.operators) {
      CodeContainer* const container = blueprint->code_container();
      if (container != nullptr) { containers.push_back(container); }
    }
  }
  compile_in_parallel(containers);

  return query;
}

CompiledQuery compile_plan(PlanNode const& root,
                           Catalog const& catalog,
                           std::span<std::shared_ptr<GPURuntime> const> runtimes)
{
  DBCOMPILER_EXPECTS(!runtimes.empty(), "compile_plan requires at least one GPU runtime");
  std::vector<GPUDeviceId> devices;
  for (auto const& runtime : runtimes) {
    DBCOMPILER_EXPECTS(runtime != nullptr, "compile_plan requires non-null GPU runtimes");
    devices.push_back(runtime->device());
  }
  CUDADeviceGuard const guard{devices.front()};
  CompiledQuery query = compile_plan(root, catalog);
  query.prepare(devices);
  return query;
}

}  // namespace dbcompiler
