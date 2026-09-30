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
#include <unordered_map>

namespace dbcompiler {

RunPlacement::RunPlacement(std::span<GPUDeviceId const> available, ExecuteOptions const& options)
  : gpus{options.gpus.value_or(std::vector<GPUDeviceId>{available.begin(), available.end()})},
    num_instances{options.num_instances.value_or(static_cast<SizeType>(gpus.size()))},
    num_threads{options.num_threads.value_or(static_cast<SizeType>(gpus.size()))},
    num_hash_partitions{options.num_hash_partitions.value_or(num_instances)}
{
  DBCOMPILER_EXPECTS(!gpus.empty(), "Execution GPU group must not be empty");
  DBCOMPILER_EXPECTS(num_instances > 0 && num_hash_partitions > 0,
                     "Instance and hash partition counts must be positive");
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

class QueryExecution : public PipelineEndpoints {
 public:
  QueryExecution(std::span<Pipeline const> pipelines,
                 std::span<Stage const> stages,
                 Catalog const& catalog,
                 RunPlacement const& placement,
                 std::span<ExecutionResource const> resources,
                 MachineTopology const& topology)
    : pipelines_{pipelines},
      stages_{stages},
      catalog_{catalog},
      placement_{placement},
      resources_{resources},
      groups_(pipelines.size()),
      lifetime_{pipelines}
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
    DBCOMPILER_EXPECTS(pipelines.back().width == PipelineWidth::single,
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
      for (auto& instance : groups_[pipeline_id].instances) {
        instance = std::make_unique<Instance>();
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
          resource.stream.synchronize();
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

  Operator& get(PipelineEndpointId endpoint) const override
  {
    DBCOMPILER_EXPECTS(endpoint.pipeline < groups_.size() &&
                         endpoint.instance < groups_[endpoint.pipeline].instances.size(),
                       "Invalid pipeline endpoint identity");
    Group const& group = groups_[endpoint.pipeline];
    DBCOMPILER_EXPECTS(group.completed && !group.released,
                       "Pipeline endpoint is not ready or was released");
    return *group.instances[endpoint.instance]->operators.back();
  }

  SizeType size(PipelineId pipeline) const override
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
    final_result_pending_         = false;
    sweep();
    DBCOMPILER_EXPECTS(
      std::all_of(
        groups_.begin(), groups_.end(), [](Group const& group) { return group.released; }),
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
  struct Instance {
    std::vector<std::unique_ptr<Operator>> operators;
    std::vector<Operator*> operator_view;
    std::vector<Operator*> local_endpoints;
    CachedColumnPinSet cache_pins;
    std::atomic<bool> exhausted{false};
  };
  struct Group {
    std::vector<std::unique_ptr<Instance>> instances;
    bool completed                = false;
    bool released                 = false;
    bool execution_state_released = false;
  };

  void construct(PipelineId pipeline_id, SizeType instance_idx)
  {
    Group& group       = groups_[pipeline_id];
    Instance& instance = *group.instances[instance_idx];
    DBCOMPILER_EXPECTS(instance.operators.empty() && !group.completed,
                       "Pipeline instance executed twice");
    auto const& resource = resources_[placement_.gpu_index(instance_idx)];
    CUDADeviceGuard const guard{resource.device};
    CPUAffinityGuard const affinity{resource.cpus};
    instance.local_endpoints.resize(pipelines_.size(), nullptr);
    for (PipelineId producer = 0; producer < pipeline_id; ++producer) {
      Group const& producer_group = groups_[producer];
      if (!producer_group.completed || producer_group.released) { continue; }
      SizeType const producer_instance = producer_group.instances.size() == 1 ? 0 : instance_idx;
      if (producer_instance < producer_group.instances.size()) {
        instance.local_endpoints[producer] = &get({producer, producer_instance});
      }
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
    context.endpoints           = this;
    context.endpoint            = {pipeline_id, instance_idx};
    context.num_instances       = placement_.num_instances;
    context.num_hash_partitions = placement_.num_hash_partitions;
    context.stage_completion    = &completion_;
    for (auto const& blueprint : pipelines_[pipeline_id].operators) {
      auto const scan   = scan_work_.find(blueprint.get());
      context.scan_work = scan == scan_work_.end() ? nullptr : &scan->second[instance_idx];
      instance.operators.push_back(blueprint->make_operator(context));
      DBCOMPILER_EXPECTS(instance.operators.back() != nullptr,
                         "Blueprint returned a null operator");
      instance.operator_view.push_back(instance.operators.back().get());
    }
  }

  void run_stage(Stage const& stage)
  {
    std::vector<std::vector<Instance*>> ready(resources_.size());
    for (PipelineId pipeline_id : stage.pipelines) {
      DBCOMPILER_EXPECTS(pipeline_id < pipelines_.size(), "Invalid stage pipeline");
      // Validate actual readiness as well as template stage edges before constructing consumers.
      auto require_ready = [&](std::span<PipelineId const> producers) {
        for (PipelineId producer : producers) {
          DBCOMPILER_EXPECTS(groups_[producer].completed && !groups_[producer].released,
                             "Pipeline producer is not ready");
        }
      };
      require_ready(pipelines_[pipeline_id].execution_dependencies);
      require_ready(pipelines_[pipeline_id].retained_provenance_dependencies);
      for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
        construct(pipeline_id, instance_idx);
        ready[placement_.gpu_index(instance_idx)].push_back(
          groups_[pipeline_id].instances[instance_idx].get());
      }
    }
    bool const use_single_thread_fast_path =
      resources_.size() == 1 && placement_.num_instances == 1 && placement_.num_threads == 1;
    if (use_single_thread_fast_path) {
      ExecutionResource const& resource = resources_.front();
      CUDADeviceGuard const guard{resource.device};
      CPUAffinityGuard const affinity{resource.cpus};
      for (Instance* instance : ready.front()) {
        execute_single_thread(instance->operator_view, resource.stream, resource.mr);
        instance->exhausted.store(true, std::memory_order_relaxed);
      }
      resource.stream.synchronize();
      completion_.wait();
      complete_stage(stage);
      return;
    }
    std::atomic<bool> cancelled{false};
    ExecutionWorkers::run(
      worker_groups_,
      placement_.num_threads,
      [&](SizeType gpu_idx, SizeType worker_idx, rmm::cuda_stream_view stream) {
        std::vector<Instance*> const& instances = ready[gpu_idx];
        if (instances.empty()) { return; }
        std::size_t next = worker_idx % instances.size();
        try {
          while (!cancelled.load(std::memory_order_relaxed)) {
            bool found_work = false;
            for (std::size_t attempt = 0; attempt < instances.size(); ++attempt) {
              Instance& instance = *instances[next];
              next               = (next + 1) % instances.size();
              if (instance.exhausted.load(std::memory_order_relaxed)) { continue; }
              found_work = true;
              if (!execute_pipeline_chunk(instance.operator_view, stream, resources_[gpu_idx].mr)) {
                instance.exhausted.store(true, std::memory_order_relaxed);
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
    // All chunk work has completed on every GPU. Finalize each instance once, distributing
    // instances across that GPU's existing workers instead of allocating another thread team.
    std::vector<std::atomic<std::size_t>> next_finalize(resources_.size());
    ExecutionWorkers::run(
      worker_groups_,
      placement_.num_threads,
      [&](SizeType gpu_idx, SizeType, rmm::cuda_stream_view stream) {
        try {
          while (!cancelled.load(std::memory_order_relaxed)) {
            std::size_t const next = next_finalize[gpu_idx].fetch_add(1, std::memory_order_relaxed);
            if (next >= ready[gpu_idx].size()) { return; }
            drain_and_finalize_pipeline(
              ready[gpu_idx][next]->operator_view, stream, resources_[gpu_idx].mr);
          }
        } catch (...) {
          cancelled.store(true, std::memory_order_relaxed);
          throw;
        }
      });
    completion_.wait();
    complete_stage(stage);
  }

  void complete_stage(Stage const& stage)
  {
    for (PipelineId pipeline_id : stage.pipelines) {
      Group& group = groups_[pipeline_id];
      for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
        CUDADeviceGuard const guard{resources_[placement_.gpu_index(instance_idx)].device};
        Instance& instance = *group.instances[instance_idx];
        auto endpoint      = std::move(instance.operators.back());
        instance.operators.clear();
        instance.operators.push_back(std::move(endpoint));
        instance.operator_view.clear();
      }
      group.completed = true;
      lifetime_.release_completion_dependencies(pipeline_id);
    }
    sweep();
  }

  void destroy_group(PipelineId pipeline_id) noexcept
  {
    Group& group = groups_[pipeline_id];
    for (SizeType instance_idx = 0; instance_idx < group.instances.size(); ++instance_idx) {
      rmm::cuda_set_device_raii const guard{
        rmm::cuda_device_id{resources_[placement_.gpu_index(instance_idx)].device.value}};
      Instance& instance = *group.instances[instance_idx];
      instance.operators.clear();
      instance.cache_pins.clear();
    }
  }

  void sweep()
  {
    for (std::size_t reverse_idx = groups_.size(); reverse_idx > 0; --reverse_idx) {
      PipelineId const pipeline_id = static_cast<PipelineId>(reverse_idx - 1);
      Group& group                 = groups_[pipeline_id];
      if (!group.completed || group.released) { continue; }
      bool const pending_result = final_result_pending_ && pipeline_id + 1 == groups_.size();
      if (!pending_result && lifetime_.can_release(pipeline_id)) {
        destroy_group(pipeline_id);
        group.released = true;
        lifetime_.release_retained_dependencies(pipeline_id);
      } else if (!group.execution_state_released &&
                 lifetime_.can_release_execution_state(pipeline_id)) {
        for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
          CUDADeviceGuard const guard{resources_[placement_.gpu_index(instance_idx)].device};
          group.instances[instance_idx]->operators.back()->release_execution_state();
        }
        group.execution_state_released = true;
      }
    }
  }

  std::span<Pipeline const> pipelines_;
  std::span<Stage const> stages_;
  Catalog const& catalog_;
  RunPlacement const& placement_;
  std::span<ExecutionResource const> resources_;
  std::vector<Group> groups_;
  PipelineLifetimeTracker lifetime_;
  std::unordered_map<OperatorBlueprint const*, std::vector<ScanWork>> scan_work_;
  std::vector<WorkerGroup> worker_groups_;
  StageCompletion completion_;
  bool final_result_pending_ = true;
  bool succeeded_            = false;
};

}  // namespace

std::unique_ptr<Table> execute_pipeline_stages(std::span<Pipeline const> pipelines,
                                               std::span<Stage const> stages,
                                               Catalog const& catalog,
                                               RunPlacement const& placement,
                                               std::span<ExecutionResource const> resources,
                                               MachineTopology const& topology)
{ return QueryExecution{pipelines, stages, catalog, placement, resources, topology}.run(); }

}  // namespace dbcompiler
