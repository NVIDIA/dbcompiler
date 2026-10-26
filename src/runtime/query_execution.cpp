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

#include "query_execution.hpp"

#include "concrete_operator_blueprints.hpp"
#include "cuda_exchange.hpp"
#include "pipeline_lifetime.hpp"
#include "stage_completion.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <rmm/cuda_device.hpp>

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace dbcompiler {

RunPlacement::RunPlacement(std::span<GPUDeviceId const> available, ExecuteOptions const& options)
  : gpus{options.gpus.value_or(std::vector<GPUDeviceId>{available.begin(), available.end()})},
    num_instances{options.num_instances.value_or(static_cast<SizeType>(gpus.size()))},
    num_threads{options.num_threads.value_or(static_cast<SizeType>(gpus.size()))},
    num_hash_partitions{options.num_hash_partitions.value_or(num_instances)},
    exchange_delivery{options.exchange_delivery}
{
  DBCOMPILER_EXPECTS(!gpus.empty(), "Execution GPU group must not be empty");
  DBCOMPILER_EXPECTS(num_instances > 0 && num_hash_partitions > 0,
                     "Instance and hash partition counts must be positive");
  DBCOMPILER_EXPECTS(num_instances >= gpus.size(),
                     "num_instances must provide at least one pipeline instance per selected GPU");
  DBCOMPILER_EXPECTS(num_threads >= gpus.size(),
                     "num_threads must provide at least one host worker per selected GPU");
  for (std::size_t gpu_idx = 0; gpu_idx < gpus.size(); ++gpu_idx) {
    DBCOMPILER_EXPECTS(
      std::find(available.begin(), available.end(), gpus[gpu_idx]) != available.end(),
      "Execution GPU is not enabled");
    DBCOMPILER_EXPECTS(
      std::find(gpus.begin(), gpus.begin() + gpu_idx, gpus[gpu_idx]) == gpus.begin() + gpu_idx,
      "Duplicate GPU in execution group");
  }
}

namespace {

class QueryExecution {
 public:
  QueryExecution(std::span<Pipeline const> pipelines,
                 std::span<Stage const> stages,
                 Catalog const& catalog,
                 RunPlacement const& placement,
                 std::span<ExecutionResource const> resources,
                 MachineTopology const& topology,
                 ExchangeLayout exchange_layout,
                 ExchangeRuntime* exchange_runtime)
    : pipelines_{pipelines},
      stages_{stages},
      catalog_{catalog},
      placement_{placement},
      resources_{resources},
      groups_(pipelines.size()),
      lifetime_{pipelines},
      exchange_runtime_{exchange_runtime}
  {
    DBCOMPILER_EXPECTS(!pipelines.empty(), "QueryExecution requires at least one pipeline");
    DBCOMPILER_EXPECTS(resources.size() == placement.gpus.size(), "Missing execution resources");
    for (SizeType gpu_idx = 0; gpu_idx < resources.size(); ++gpu_idx) {
      auto const& resource = resources[gpu_idx];
      DBCOMPILER_EXPECTS(resource.device == placement.gpus[gpu_idx], "Execution resource mismatch");
      DBCOMPILER_EXPECTS(
        resource.input_cache == nullptr || resource.input_cache->is_bound_to(resource.mr),
        "Execution cache must use its GPU's memory resource");
      worker_groups_.push_back({resource.workers, resource.stream});
    }
    if (exchange_runtime_ == nullptr) {
      std::vector<CUDAExchangeResource> exchange_resources;
      for (auto const& resource : resources_) {
        exchange_resources.push_back({resource.device, resource.mr, resource.transport});
      }
      owned_exchange_runtime_ = std::make_unique<CUDAExchangeRuntime>(
        exchange_resources,
        resolve_exchange_delivery(
          placement.gpus, topology, exchange_layout, placement.exchange_delivery));
      exchange_runtime_ = owned_exchange_runtime_.get();
    }
    DBCOMPILER_EXPECTS(
      pipelines.back().width == PipelineWidth::single || placement.num_instances == 1,
      "The final pipeline needs a gather to instance 0",
      NotImplementedError);
    bool const has_parallel =
      std::any_of(pipelines.begin(), pipelines.end(), [](Pipeline const& pipeline) {
        return pipeline.width == PipelineWidth::parallel;
      });
    DBCOMPILER_EXPECTS(has_parallel || (placement.num_instances == 1 && placement.gpus.size() == 1),
                       "This plan has no explicit parallel distribution or gather",
                       NotImplementedError);
    for (PipelineId pipeline_id = 0; pipeline_id < pipelines.size(); ++pipeline_id) {
      Pipeline const& pipeline = pipelines[pipeline_id];
      DBCOMPILER_EXPECTS(pipeline.operators.size() >= 2, "A pipeline needs a source and sink");
      SizeType const width =
        pipeline.width == PipelineWidth::parallel ? placement.num_instances : 1;
      groups_[pipeline_id].instances.resize(width);
      groups_[pipeline_id].remaining_instances.store(width, std::memory_order_relaxed);
      for (auto& instance : groups_[pipeline_id].instances) {
        instance = std::make_unique<PipelineInstance>();
      }
      std::vector<GPUDeviceId> scan_gpus;
      for (SizeType instance_idx = 0; instance_idx < std::min<SizeType>(width, resources.size());
           ++instance_idx) {
        scan_gpus.push_back(placement.gpus[instance_idx]);
      }
      for (auto const& blueprint : pipeline.operators) {
        auto const* scan = dynamic_cast<TableScanBlueprint const*>(blueprint.get());
        if (scan == nullptr) { continue; }
        ScanWorkAssignment assignment{catalog, scan->table_name(), scan_gpus, topology};
        auto& work = scan_work_[scan];
        for (SizeType instance_idx = 0; instance_idx < width; ++instance_idx) {
          work.push_back(assignment.for_device(placement.gpus[placement.gpu_index(instance_idx)]));
        }
      }
    }
  }

  ~QueryExecution()
  {
    if (!succeeded_) {
      // Stop host work before this destructor. Preserve all operators and pins through GPU and
      // off-stream transfer cleanup, even when construction or publication failed partway through.
      for (auto const& resource : resources_) {
        try {
          CUDADeviceGuard guard{resource.device};
          resource.stream.sync();
        } catch (...) {
        }
        try {
          resource.workers->synchronize();
        } catch (...) {
        }
      }
      completion_.drain();
    }
    for (std::size_t reverse_idx = groups_.size(); reverse_idx > 0; --reverse_idx) {
      destroy_group(static_cast<PipelineId>(reverse_idx - 1));
    }
  }

  Operator& get(PipelineEndpointId endpoint) const
  {
    DBCOMPILER_EXPECTS(endpoint.pipeline < groups_.size() &&
                         endpoint.instance < groups_[endpoint.pipeline].instances.size(),
                       "Invalid pipeline endpoint identity");
    PipelineGroup const& group = groups_[endpoint.pipeline];
    DBCOMPILER_EXPECTS(group.instances[endpoint.instance]->state.load(std::memory_order_acquire) ==
                           PipelineInstanceState::endpoint_ready &&
                         group.state != PipelineGroupState::released,
                       "Pipeline endpoint is not ready or was released");
    return *group.instances[endpoint.instance]->operators.back();
  }

  SizeType size(PipelineId pipeline) const
  {
    DBCOMPILER_EXPECTS(pipeline < groups_.size(), "Invalid pipeline ID");
    return static_cast<SizeType>(groups_[pipeline].instances.size());
  }

  std::unique_ptr<Table> run()
  {
    for (Stage const& stage : stages_) {
      run_stage(stage);
    }
    PipelineId const final_pipeline = static_cast<PipelineId>(pipelines_.size() - 1);
    auto* sink                      = dynamic_cast<ResultSink*>(&get({final_pipeline, 0}));
    DBCOMPILER_EXPECTS(sink != nullptr, "Final pipeline has no table result");
    CUDADeviceGuard const guard{resources_.front().device};
    std::unique_ptr<Table> result = sink->release_result();
    {
      std::lock_guard const coordinator_lock{coordinator_mutex_};
      final_result_pending_ = false;
      sweep();
    }
    DBCOMPILER_EXPECTS(std::all_of(groups_.begin(),
                                   groups_.end(),
                                   [](PipelineGroup const& group) {
                                     return group.state == PipelineGroupState::released;
                                   }),
                       "Pipeline residues remain after extracting the final result");
    // Worker streams belong to runtimes, but the legacy entry point retires its team after this
    // call. Preserve shared catalog position-list release streams while retargeting owned results.
    std::unordered_map<PositionList*, long> position_references;
    for (SizeType column_idx = 0; column_idx < result->num_columns(); ++column_idx) {
      Column* column = result->column(column_idx);
      column->set_stream(resources_.front().stream, data_buffer | varlen_buffer | validity_buffer);
      if (column->pos_list() != nullptr) { ++position_references[column->pos_list().get()]; }
    }
    for (SizeType column_idx = 0; column_idx < result->num_columns(); ++column_idx) {
      auto const& positions = result->column(column_idx)->pos_list();
      if (positions != nullptr &&
          positions.use_count() == position_references.at(positions.get())) {
        positions->set_stream(resources_.front().stream);
      }
    }
    succeeded_ = true;
    return result;
  }

 private:
  enum class PipelineInstanceState { unconstructed, accepting_chunks, finishing, endpoint_ready };

  struct PipelineInstance {
    std::vector<std::unique_ptr<Operator>> operators;
    std::vector<Operator*> operator_view;
    std::vector<ReadyPipelineEndpoint> local_endpoints;
    CachedColumnPinSet cache_pins;
    std::atomic<PipelineInstanceState> state{PipelineInstanceState::unconstructed};
  };

  enum class PipelineGroupState { executing, endpoints_ready, storage_retained, released };

  struct PipelineGroup {
    std::vector<std::unique_ptr<PipelineInstance>> instances;
    std::atomic<SizeType> remaining_instances{0};
    PipelineGroupState state = PipelineGroupState::executing;
  };

  void construct(PipelineId pipeline_id, SizeType instance_idx)
  {
    // Blueprint construction remains serialized even while GPUs progress independently. In
    // particular, ExchangeRuntime maintains a coordinator-owned publication directory.
    std::lock_guard const coordinator_lock{coordinator_mutex_};
    PipelineGroup& group       = groups_[pipeline_id];
    PipelineInstance& instance = *group.instances[instance_idx];
    DBCOMPILER_EXPECTS(
      instance.operators.empty() &&
        instance.state.load(std::memory_order_relaxed) == PipelineInstanceState::unconstructed &&
        group.state == PipelineGroupState::executing,
      "Pipeline instance executed twice");
    auto const& resource = resources_[placement_.gpu_index(instance_idx)];
    CUDADeviceGuard const guard{resource.device};
    CPUAffinityGuard const affinity{resource.cpus};
    instance.local_endpoints.reserve(
      pipelines_[pipeline_id].execution_dependencies.size() +
      pipelines_[pipeline_id].retained_provenance_dependencies.size());
    auto bind_dependency = [&](PipelineId producer) {
      DBCOMPILER_EXPECTS(producer < pipeline_id, "Invalid pipeline dependency");
      auto const existing = std::find_if(instance.local_endpoints.begin(),
                                         instance.local_endpoints.end(),
                                         [producer](ReadyPipelineEndpoint const& endpoint) {
                                           return endpoint.pipeline == producer;
                                         });
      if (existing != instance.local_endpoints.end()) { return; }
      PipelineGroup const& producer_group = groups_[producer];
      SizeType const producer_instance    = producer_group.instances.size() == 1 ? 0 : instance_idx;
      DBCOMPILER_EXPECTS(producer_instance < producer_group.instances.size(),
                         "Pipeline dependency has incompatible instance width");
      instance.local_endpoints.push_back({producer, &get({producer, producer_instance})});
    };
    for (PipelineId producer : pipelines_[pipeline_id].execution_dependencies) {
      bind_dependency(producer);
    }
    for (PipelineId producer : pipelines_[pipeline_id].retained_provenance_dependencies) {
      bind_dependency(producer);
    }
    RunContext context{&catalog_,
                       resource.staging_mr,
                       instance.local_endpoints,
                       resource.stream,
                       resource.mr,
                       resource.input_cache,
                       &instance.cache_pins};
    context.io_cache            = resource.io_cache;
    context.transport           = resource.transport;
    context.endpoint            = {pipeline_id, instance_idx};
    context.num_instances       = placement_.num_instances;
    context.num_hash_partitions = placement_.num_hash_partitions;
    context.stage_completion    = &completion_;
    context.exchange_runtime    = exchange_runtime_;
    for (auto const& blueprint : pipelines_[pipeline_id].operators) {
      auto const scan   = scan_work_.find(blueprint.get());
      context.scan_work = scan == scan_work_.end() ? nullptr : &scan->second[instance_idx];
      instance.operators.push_back(blueprint->make_operator(context));
      DBCOMPILER_EXPECTS(instance.operators.back() != nullptr,
                         "Blueprint returned a null operator");
      instance.operator_view.push_back(instance.operators.back().get());
    }
    instance.state.store(PipelineInstanceState::accepting_chunks, std::memory_order_relaxed);
  }

  [[nodiscard]] std::vector<PipelineInstance*> construct_gpu_instances(PipelineId pipeline_id,
                                                                       SizeType gpu_idx)
  {
    std::vector<PipelineInstance*> instances;
    for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
      if (placement_.gpu_index(instance_idx) != gpu_idx) { continue; }
      construct(pipeline_id, instance_idx);
      instances.push_back(groups_[pipeline_id].instances[instance_idx].get());
    }
    return instances;
  }

  [[nodiscard]] SizeType num_gpu_threads(SizeType gpu_idx) const
  { return (placement_.num_threads - 1 - gpu_idx) / resources_.size() + 1; }

  void publish_pipeline_instances(PipelineId pipeline_id,
                                  std::span<PipelineInstance* const> instances)
  {
    for (PipelineInstance* instance : instances) {
      instance->state.store(PipelineInstanceState::endpoint_ready, std::memory_order_release);
    }
    PipelineGroup& group               = groups_[pipeline_id];
    SizeType const completed_instances = static_cast<SizeType>(instances.size());
    SizeType const previous =
      group.remaining_instances.fetch_sub(completed_instances, std::memory_order_acq_rel);
    DBCOMPILER_EXPECTS(previous >= completed_instances, "Pipeline instance completed twice");
    if (previous != completed_instances) { return; }

    std::lock_guard const coordinator_lock{coordinator_mutex_};
    for (auto const& instance : group.instances) {
      DBCOMPILER_EXPECTS(
        instance->state.load(std::memory_order_acquire) == PipelineInstanceState::endpoint_ready,
        "Pipeline completed before one of its instances");
    }
    DBCOMPILER_EXPECTS(group.state == PipelineGroupState::executing,
                       "Pipeline group completed twice");
    for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
      CUDADeviceGuard const guard{resources_[placement_.gpu_index(instance_idx)].device};
      PipelineInstance& instance = *group.instances[instance_idx];
      auto endpoint              = std::move(instance.operators.back());
      instance.operators.clear();
      instance.operators.push_back(std::move(endpoint));
      instance.operator_view.clear();
    }
    group.state = PipelineGroupState::endpoints_ready;
    lifetime_.release_completion_dependencies(pipeline_id);
    sweep();
  }

  void run_pipeline_on_gpu(PipelineId pipeline_id, SizeType gpu_idx, std::atomic<bool>& cancelled)
  {
    std::vector<PipelineInstance*> instances = construct_gpu_instances(pipeline_id, gpu_idx);
    if (instances.empty() || cancelled.load(std::memory_order_relaxed)) { return; }

    WorkerGroup const& worker_group   = worker_groups_[gpu_idx];
    SizeType const num_threads        = num_gpu_threads(gpu_idx);
    ExecutionResource const& resource = resources_[gpu_idx];
    ExecutionWorkers::run(
      std::span{&worker_group, 1},
      num_threads,
      [&](SizeType, SizeType worker_idx, cuda::stream_ref stream) {
        std::size_t next = worker_idx % instances.size();
        try {
          while (!cancelled.load(std::memory_order_relaxed)) {
            bool found_work = false;
            for (std::size_t attempt = 0; attempt < instances.size(); ++attempt) {
              PipelineInstance& instance = *instances[next];
              next                       = (next + 1) % instances.size();
              if (instance.state.load(std::memory_order_relaxed) !=
                  PipelineInstanceState::accepting_chunks) {
                continue;
              }
              found_work = true;
              if (!execute_pipeline_chunk(instance.operator_view, stream, resource.mr)) {
                instance.state.store(PipelineInstanceState::finishing, std::memory_order_relaxed);
              }
              break;
            }
            if (!found_work) { return; }
          }
        } catch (...) {
          cancelled.store(true, std::memory_order_relaxed);
          throw;
        }
      });
    if (cancelled.load(std::memory_order_relaxed)) { return; }

    std::atomic<std::size_t> next_finalize{0};
    ExecutionWorkers::run(
      std::span{&worker_group, 1}, num_threads, [&](SizeType, SizeType, cuda::stream_ref stream) {
        try {
          while (!cancelled.load(std::memory_order_relaxed)) {
            std::size_t const next = next_finalize.fetch_add(1, std::memory_order_relaxed);
            if (next >= instances.size()) { return; }
            drain_and_finalize_pipeline(instances[next]->operator_view, stream, resource.mr);
          }
        } catch (...) {
          cancelled.store(true, std::memory_order_relaxed);
          throw;
        }
      });
    if (cancelled.load(std::memory_order_relaxed)) { return; }
    publish_pipeline_instances(pipeline_id, instances);
  }

  void run_gpu_stage(Stage const& stage, SizeType gpu_idx, std::atomic<bool>& cancelled)
  {
    for (PipelineId pipeline_id : stage.pipelines) {
      if (cancelled.load(std::memory_order_relaxed)) { return; }
      run_pipeline_on_gpu(pipeline_id, gpu_idx, cancelled);
    }
  }

  void run_single_thread_stage(Stage const& stage)
  {
    ExecutionResource const& resource = resources_.front();
    CUDADeviceGuard const guard{resource.device};
    CPUAffinityGuard const affinity{resource.cpus};
    for (PipelineId pipeline_id : stage.pipelines) {
      std::vector<PipelineInstance*> instances = construct_gpu_instances(pipeline_id, 0);
      for (PipelineInstance* instance : instances) {
        execute_single_thread(instance->operator_view, resource.stream, resource.mr);
        resource.stream.sync();
        instance->state.store(PipelineInstanceState::finishing, std::memory_order_relaxed);
      }
      publish_pipeline_instances(pipeline_id, instances);
    }
  }

  void run_stage(Stage const& stage)
  {
    for (PipelineId pipeline_id : stage.pipelines) {
      DBCOMPILER_EXPECTS(pipeline_id < pipelines_.size(), "Invalid stage pipeline");
    }
    bool const use_single_thread_fast_path =
      resources_.size() == 1 && placement_.num_instances == 1 && placement_.num_threads == 1;
    if (use_single_thread_fast_path) {
      run_single_thread_stage(stage);
      completion_.wait();
      return;
    }

    std::atomic<bool> cancelled{false};
    std::mutex error_mutex;
    std::exception_ptr first_error;
    auto record_error = [&](std::exception_ptr error) {
      std::lock_guard const lock{error_mutex};
      if (!first_error) { first_error = std::move(error); }
    };
    auto run_gpu = [&](SizeType gpu_idx) {
      try {
        run_gpu_stage(stage, gpu_idx, cancelled);
      } catch (...) {
        cancelled.store(true, std::memory_order_relaxed);
        record_error(std::current_exception());
      }
    };
    std::vector<std::thread> controllers;
    try {
      for (SizeType gpu_idx = 1; gpu_idx < resources_.size(); ++gpu_idx) {
        controllers.emplace_back(run_gpu, gpu_idx);
      }
    } catch (...) {
      cancelled.store(true, std::memory_order_relaxed);
      record_error(std::current_exception());
    }
    run_gpu(0);
    for (std::thread& controller : controllers) {
      controller.join();
    }
    if (first_error) { std::rethrow_exception(first_error); }
    completion_.wait();
  }

  void destroy_group(PipelineId pipeline_id) noexcept
  {
    PipelineGroup& group = groups_[pipeline_id];
    for (SizeType instance_idx = 0; instance_idx < group.instances.size(); ++instance_idx) {
      rmm::cuda_set_device_raii const guard{
        rmm::cuda_device_id{resources_[placement_.gpu_index(instance_idx)].device.value}};
      PipelineInstance& instance = *group.instances[instance_idx];
      instance.operators.clear();
      instance.cache_pins.clear();
    }
  }

  void sweep()
  {
    for (std::size_t reverse_idx = groups_.size(); reverse_idx > 0; --reverse_idx) {
      PipelineId const pipeline_id = static_cast<PipelineId>(reverse_idx - 1);
      PipelineGroup& group         = groups_[pipeline_id];
      if (group.state == PipelineGroupState::executing ||
          group.state == PipelineGroupState::released) {
        continue;
      }
      bool const pending_result = final_result_pending_ && pipeline_id + 1 == groups_.size();
      if (!pending_result && lifetime_.can_release(pipeline_id)) {
        destroy_group(pipeline_id);
        group.state = PipelineGroupState::released;
        lifetime_.release_retained_dependencies(pipeline_id);
      } else if (group.state == PipelineGroupState::endpoints_ready &&
                 lifetime_.can_release_execution_state(pipeline_id)) {
        for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
          CUDADeviceGuard const guard{resources_[placement_.gpu_index(instance_idx)].device};
          group.instances[instance_idx]->operators.back()->release_execution_state();
        }
        group.state = PipelineGroupState::storage_retained;
      }
    }
  }

  std::span<Pipeline const> pipelines_;
  std::span<Stage const> stages_;
  Catalog const& catalog_;
  RunPlacement const& placement_;
  std::span<ExecutionResource const> resources_;
  std::vector<PipelineGroup> groups_;
  PipelineLifetimeTracker lifetime_;
  std::unordered_map<OperatorBlueprint const*, std::vector<ScanWork>> scan_work_;
  std::vector<WorkerGroup> worker_groups_;
  std::mutex coordinator_mutex_;
  StageCompletion completion_;
  std::unique_ptr<CUDAExchangeRuntime> owned_exchange_runtime_;
  ExchangeRuntime* exchange_runtime_;
  bool final_result_pending_ = true;
  bool succeeded_            = false;
};

}  // namespace

std::unique_ptr<Table> execute_pipeline_stages(std::span<Pipeline const> pipelines,
                                               std::span<Stage const> stages,
                                               Catalog const& catalog,
                                               RunPlacement const& placement,
                                               std::span<ExecutionResource const> resources,
                                               MachineTopology const& topology,
                                               ExchangeLayout exchange_layout,
                                               ExchangeRuntime* exchange_runtime)
{
  return QueryExecution{
    pipelines, stages, catalog, placement, resources, topology, exchange_layout, exchange_runtime}
    .run();
}

}  // namespace dbcompiler
