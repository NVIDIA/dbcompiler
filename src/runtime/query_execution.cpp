/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "query_execution.hpp"

#include "byte_codec.hpp"
#include "cluster_exchange.hpp"
#include "concrete_operator_blueprints.hpp"
#include "cuda_exchange.hpp"
#include "pipeline_lifetime.hpp"
#include "stage_completion.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/runtime/cluster_control_plane.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <rmm/cuda_device.hpp>

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace dbcompiler {

namespace {

/// Describes an exception for the other ranks of a failed run.
std::string describe_failure(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& exception) {
    return exception.what();
  } catch (...) {
    return "unknown exception";
  }
}

class QueryExecution {
 public:
  QueryExecution(std::span<Pipeline const> pipelines,
                 std::span<Stage const> stages,
                 Catalog const& catalog,
                 RunPlacement const& placement,
                 std::span<ExecutionResource const> resources,
                 MachineTopology const& topology,
                 ExchangeLayout exchange_layout,
                 ExchangeBackend* exchange_backend,
                 ClusterRunContext const* cluster)
    : pipelines_{pipelines},
      stages_{stages},
      catalog_{catalog},
      placement_{placement},
      resources_{resources},
      groups_(pipelines.size()),
      lifetime_{pipelines},
      exchange_backend_{exchange_backend},
      cluster_{placement.num_ranks > 1 ? cluster : nullptr},
      lease_end_stage_(pipelines.size()),
      leased_(pipelines.size(), false)
  {
    DBCOMPILER_EXPECTS(!pipelines.empty(), "QueryExecution requires at least one pipeline");
    DBCOMPILER_EXPECTS(resources.size() == placement.gpus.size(), "Missing execution resources");
    DBCOMPILER_EXPECTS(
      placement.num_ranks == 1 || (cluster != nullptr && cluster->control_plane != nullptr &&
                                   cluster->remote_memory != nullptr),
      "A run across ranks needs its cluster");
    DBCOMPILER_EXPECTS(cluster_ == nullptr || exchange_backend == nullptr,
                       "A run across ranks creates its own exchange delivery");
    DBCOMPILER_EXPECTS(cluster_ == nullptr || exchange_layout == ExchangeLayout::dense,
                       "A run across nodes needs a plan compiled with the dense exchange layout",
                       NotImplementedError);
    for (SizeType gpu_idx = 0; gpu_idx < resources.size(); ++gpu_idx) {
      auto const& resource = resources[gpu_idx];
      DBCOMPILER_EXPECTS(resource.device == placement.gpus[gpu_idx], "Execution resource mismatch");
      DBCOMPILER_EXPECTS(
        resource.input_cache == nullptr || resource.input_cache->is_bound_to(resource.mr),
        "Execution cache must use its GPU's memory resource");
      worker_groups_.push_back({resource.workers, resource.stream});
    }
    if (exchange_backend_ == nullptr) {
      std::vector<CUDAExchangeResource> exchange_resources;
      for (auto const& resource : resources_) {
        exchange_resources.push_back({resource.device, resource.mr});
      }
      ExchangeDeliveryMatrix delivery = resolve_exchange_delivery(
        placement.gpus, topology, exchange_layout, placement.exchange_delivery);
      if (cluster_ != nullptr) {
        auto backend = std::make_unique<ClusterExchangeBackend>(exchange_resources,
                                                                std::move(delivery),
                                                                placement,
                                                                *cluster_->remote_memory,
                                                                *cluster_->control_plane);
        cluster_exchange_backend_ = backend.get();
        owned_exchange_backend_   = std::move(backend);
      } else {
        owned_exchange_backend_ =
          std::make_unique<CUDAExchangeBackend>(exchange_resources, std::move(delivery));
      }
      exchange_backend_ = owned_exchange_backend_.get();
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
    std::vector<SizeType> pipeline_stages(pipelines.size());
    for (SizeType stage_idx = 0; stage_idx < stages.size(); ++stage_idx) {
      for (PipelineId pipeline_id : stages[stage_idx].pipelines) {
        DBCOMPILER_EXPECTS(pipeline_id < pipelines.size(), "Invalid stage pipeline");
        pipeline_stages[pipeline_id] = stage_idx;
      }
    }
    if (cluster_ != nullptr && cluster_->remote_memory->supports_borrow()) {
      extend_join_build_leases(pipeline_stages);
    }
    for (PipelineId pipeline_id = 0; pipeline_id < pipelines.size(); ++pipeline_id) {
      Pipeline const& pipeline = pipelines[pipeline_id];
      DBCOMPILER_EXPECTS(pipeline.operators.size() >= 2, "A pipeline needs a source and sink");
      SizeType const width =
        pipeline.width == PipelineWidth::parallel ? placement.num_instances : 1;
      groups_[pipeline_id].instances.resize(width);
      SizeType num_local_instances = 0;
      for (SizeType instance_idx = 0; instance_idx < width; ++instance_idx) {
        groups_[pipeline_id].instances[instance_idx] = std::make_unique<PipelineInstance>();
        num_local_instances += placement.is_local(instance_idx) ? 1 : 0;
      }
      groups_[pipeline_id].num_local_instances = num_local_instances;
      groups_[pipeline_id].remaining_instances.store(num_local_instances,
                                                     std::memory_order_relaxed);
      for (auto const& blueprint : pipeline.operators) {
        for (PipelineId producer : blueprint->exchange_dependencies()) {
          // Another rank may read the producer's chunks until every consumer instance is done,
          // which only the barrier that ends the consumer's stage proves.
          DBCOMPILER_EXPECTS(producer < pipeline_id, "Invalid exchange dependency");
          leased_[producer] = cluster_ != nullptr;
          lease_end_stage_[producer] =
            std::max(lease_end_stage_[producer], pipeline_stages[pipeline_id]);
        }
      }
      if (num_local_instances == 0) { continue; }
      std::vector<GPUDeviceId> scan_gpus;
      for (SizeType instance_idx = 0; instance_idx < std::min<SizeType>(width, resources.size());
           ++instance_idx) {
        scan_gpus.push_back(placement.gpus[instance_idx]);
      }

      // Each rank scans its own share of a file-backed table in a parallel pipeline. A single
      // pipeline runs only on rank 0, so it scans the whole table.
      bool const rank_sliced = pipeline.width == PipelineWidth::parallel;
      for (auto const& blueprint : pipeline.operators) {
        auto const* scan = dynamic_cast<TableScanBlueprint const*>(blueprint.get());
        if (scan == nullptr) { continue; }
        // Each rank holds its own rows of an in-memory table, so a scan that runs only on rank 0
        // would silently miss the other ranks' rows.
        DBCOMPILER_EXPECTS(
          cluster_ == nullptr || rank_sliced || catalog.is_file_backed(scan->table_name()),
          "In a run across nodes, the in-memory table " + scan->table_name() +
            " is scanned by a single pipeline, which sees only rank 0's rows. "
            "Scan it in parallel and gather the result.",
          NotImplementedError);
        ScanWorkAssignment assignment{catalog,
                                      scan->table_name(),
                                      scan_gpus,
                                      topology,
                                      rank_sliced ? placement.rank : 0,
                                      rank_sliced ? placement.num_ranks : 1};
        std::vector<std::shared_ptr<ScanWorkQueue>>& work_queues = scan_work_queues_[scan];
        for (SizeType instance_idx = 0; instance_idx < width; ++instance_idx) {
          // An instance on another rank gets an empty queue, so it could never scan this rank's
          // partitions.
          work_queues.push_back(
            placement.is_local(instance_idx)
              ? assignment.for_device(placement.gpus[placement.gpu_index(instance_idx)])
              : std::make_shared<ScanWorkQueue>(std::vector<SizeType>{}));
        }
      }
    }
  }

  ~QueryExecution()
  {
    if (!succeeded_) {
      // Stop host work before this destructor. Preserve all operators and pins through GPU
      // cleanup, even when construction or publication failed partway through.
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
    for (SizeType stage_idx = 0; stage_idx < stages_.size(); ++stage_idx) {
      run_stage(stages_[stage_idx], stage_idx);
    }
    PipelineId const final_pipeline = static_cast<PipelineId>(pipelines_.size() - 1);
    if (!placement_.is_local(0)) {
      // The final pipeline is a single instance on rank 0, which returns the result.
      std::lock_guard const coordinator_lock{coordinator_mutex_};
      final_result_pending_ = false;
      sweep();
      require_all_groups_released();
      succeeded_ = true;
      return nullptr;
    }
    auto* sink = dynamic_cast<ResultSink*>(&get({final_pipeline, 0}));
    DBCOMPILER_EXPECTS(sink != nullptr, "Final pipeline has no table result");
    CUDADeviceGuard const guard{resources_.front().device};
    std::unique_ptr<Table> result = sink->release_result();
    {
      std::lock_guard const coordinator_lock{coordinator_mutex_};
      final_result_pending_ = false;
      sweep();
    }
    require_all_groups_released();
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

  /// Every instance of a pipeline, of which only the local ones are ever constructed.
  struct PipelineGroup {
    std::vector<std::unique_ptr<PipelineInstance>> instances;
    SizeType num_local_instances = 0;
    std::atomic<SizeType> remaining_instances{0};
    PipelineGroupState state = PipelineGroupState::executing;
  };

  void extend_join_build_leases(std::vector<SizeType> const& pipeline_stages)
  {
    // Pipeline IDs are topologically ordered. A reader needs its inputs through its own stage.
    // An endpoint retaining input storage also needs that storage through its last reader.
    std::vector<SizeType> last_use_stage = pipeline_stages;
    for (std::size_t end = pipelines_.size(); end > 0; --end) {
      std::size_t const pipeline_id = end - 1;
      Pipeline const& pipeline      = pipelines_[pipeline_id];
      for (PipelineId producer : pipeline.execution_dependencies) {
        last_use_stage[producer] = std::max(last_use_stage[producer], pipeline_stages[pipeline_id]);
      }
      // A multi-chunk build keeps its input buffers for probes. Carry that deadline back to
      // their owners along retained-storage edges. Only exchange producers acquire a lease.
      SizeType deadline = lease_end_stage_[pipeline_id];
      if (!pipeline.operators.empty() &&
          dynamic_cast<JoinBuildBlueprint const*>(pipeline.operators.back().get()) != nullptr) {
        deadline = std::max(deadline, last_use_stage[pipeline_id]);
      }
      for (PipelineId producer : pipeline.retained_provenance_dependencies) {
        last_use_stage[producer] = std::max(last_use_stage[producer], last_use_stage[pipeline_id]);
        lease_end_stage_[producer] = std::max(lease_end_stage_[producer], deadline);
      }
    }
  }

  void require_all_groups_released() const
  {
    DBCOMPILER_EXPECTS(std::all_of(groups_.begin(),
                                   groups_.end(),
                                   [](PipelineGroup const& group) {
                                     return group.state == PipelineGroupState::released;
                                   }),
                       "Pipeline residues remain after extracting the final result");
  }

  void construct(PipelineId pipeline_id, SizeType instance_idx)
  {
    // Blueprint construction remains serialized even while GPUs progress independently. In
    // particular, ExchangeBackend maintains a coordinator-owned publication directory.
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
      if (!placement_.is_local(producer_instance)) {
        // Exchange inputs reach producers on other ranks through the exchange backend alone.
        // Multi-node lowering already rejects any other dependency on another rank's producer.
        return;
      }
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
    context.endpoint            = {pipeline_id, instance_idx};
    context.num_instances       = placement_.num_instances;
    context.num_hash_partitions = placement_.num_hash_partitions;
    context.stage_completion    = &completion_;
    context.exchange_backend    = exchange_backend_;
    for (auto const& blueprint : pipelines_[pipeline_id].operators) {
      auto const scan = scan_work_queues_.find(blueprint.get());
      context.scan_work_queue =
        scan == scan_work_queues_.end() ? nullptr : scan->second[instance_idx];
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
      if (!placement_.is_local(instance_idx) || placement_.gpu_index(instance_idx) != gpu_idx) {
        continue;
      }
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
    for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
      DBCOMPILER_EXPECTS(!placement_.is_local(instance_idx) ||
                           group.instances[instance_idx]->state.load(std::memory_order_acquire) ==
                             PipelineInstanceState::endpoint_ready,
                         "Pipeline completed before one of its instances");
    }
    DBCOMPILER_EXPECTS(group.state == PipelineGroupState::executing,
                       "Pipeline group completed twice");
    for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
      if (!placement_.is_local(instance_idx)) { continue; }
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

  void run_stage(Stage const& stage, SizeType stage_idx)
  {
    if (cluster_ == nullptr) {
      run_local_stage(stage);
      return;
    }
    try {
      complete_pipelines_without_local_instances(stage);
      run_local_stage(stage);
      cluster_barrier(stage_idx);
    } catch (...) {
      // The other ranks would otherwise wait at this stage's barrier forever.
      cluster_->control_plane->abort(describe_failure(std::current_exception()));
      throw;
    }
  }

  /// A rank completes its share of a pipeline that has no instance on it, such as a single
  /// pipeline on a rank other than 0, without running anything. That releases what the pipeline
  /// held on this rank. Exchange producers it read from stay leased until the stage's barrier.
  void complete_pipelines_without_local_instances(Stage const& stage)
  {
    std::lock_guard const coordinator_lock{coordinator_mutex_};
    for (PipelineId pipeline_id : stage.pipelines) {
      PipelineGroup& group = groups_[pipeline_id];
      if (group.num_local_instances > 0) { continue; }
      DBCOMPILER_EXPECTS(group.state == PipelineGroupState::executing,
                         "Pipeline group completed twice");
      group.state = PipelineGroupState::endpoints_ready;
      lifetime_.release_completion_dependencies(pipeline_id);
    }
    sweep();
  }

  /**
   * @brief Ends a stage on every rank and exchanges the stage's announcements.
   *
   * Each rank sends every other rank the announcements of chunks it published for that rank's
   * receivers, behind a header that names the run and the stage, so a rank that compiled another
   * plan or chose other options fails here before any chunk crosses ranks. After the barrier,
   * publications whose last reader was in this stage can be released.
   */
  void cluster_barrier(SizeType stage_idx)
  {
    std::vector<ClusterPayload> announcements = cluster_exchange_backend_->take_announcements();
    std::vector<ClusterPayload> outgoing(placement_.num_ranks);
    // Changing this message's layout needs a new cluster_protocol_version, which ranks compare
    // when they join.
    for (SizeType rank = 0; rank < placement_.num_ranks; ++rank) {
      ByteWriter writer{outgoing[rank]};
      writer.write(cluster_->run_fingerprint);
      writer.write(static_cast<std::uint64_t>(stage_idx));
      writer.write_bytes(announcements[rank]);
    }
    std::vector<ClusterPayload> const incoming =
      cluster_->control_plane->barrier(std::move(outgoing));
    for (SizeType rank = 0; rank < placement_.num_ranks; ++rank) {
      ByteReader reader{incoming[rank]};
      DBCOMPILER_EXPECTS(reader.read<std::uint64_t>() == cluster_->run_fingerprint &&
                           reader.read<std::uint64_t>() == stage_idx,
                         "Rank " + std::to_string(rank) +
                           " runs a different plan, build, or run options than rank " +
                           std::to_string(placement_.rank));
      cluster_exchange_backend_->receive_announcements(rank, reader.remaining());
    }
    std::lock_guard const coordinator_lock{coordinator_mutex_};
    for (PipelineId pipeline_id = 0; pipeline_id < pipelines_.size(); ++pipeline_id) {
      if (leased_[pipeline_id] && lease_end_stage_[pipeline_id] <= stage_idx) {
        leased_[pipeline_id] = false;
      }
    }
    sweep();
  }

  void run_local_stage(Stage const& stage)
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
        for (PipelineId pipeline_id : stage.pipelines) {
          if (cancelled.load(std::memory_order_relaxed)) { return; }
          run_pipeline_on_gpu(pipeline_id, gpu_idx, cancelled);
        }
      } catch (...) {
        cancelled.store(true, std::memory_order_relaxed);
        record_error(std::current_exception());
      }
    };
    // Each GPU gets its own controller thread, which goes through the stage's pipelines in order on
    // that one GPU. These threads only coordinate the work, the actual execution is done by that
    // GPU's worker group. Because each GPU has its own controller, GPUs move through the stage
    // independently. For example, GPU 1 can start the stage's second pipeline while GPU 0 is still
    // on the first.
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
      if (!pending_result && !leased_[pipeline_id] && lifetime_.can_release(pipeline_id)) {
        // Full release:
        // The tracker's can_release is true: the pipeline has completed and no later pipeline holds
        // an execution claim or a retained-storage claim on it.
        // The group is not leased to other ranks.
        destroy_group(pipeline_id);
        group.state = PipelineGroupState::released;
        lifetime_.release_retained_dependencies(pipeline_id);
      } else if (group.state == PipelineGroupState::endpoints_ready &&
                 lifetime_.can_release_execution_state(pipeline_id)) {
        // Partial release (release_execution_state):
        // Nothing still running needs the endpoint, but later endpoints still hold table views into
        // its storage.
        for (SizeType instance_idx = 0; instance_idx < size(pipeline_id); ++instance_idx) {
          if (!placement_.is_local(instance_idx)) { continue; }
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
  std::unordered_map<OperatorBlueprint const*, std::vector<std::shared_ptr<ScanWorkQueue>>>
    scan_work_queues_;
  std::vector<WorkerGroup> worker_groups_;
  std::mutex coordinator_mutex_;
  StageCompletion completion_;
  std::unique_ptr<ExchangeBackend> owned_exchange_backend_;
  ExchangeBackend* exchange_backend_;
  ClusterExchangeBackend* cluster_exchange_backend_ = nullptr;
  /// Null for a run on one rank.
  ClusterRunContext const* cluster_;
  /// Last stage in which a consumer reads each exchange producer's publications.
  std::vector<SizeType> lease_end_stage_;
  /// Exchange producers whose publications other ranks may still read, in a run across ranks.
  std::vector<bool> leased_;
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
                                               ExchangeBackend* exchange_backend,
                                               ClusterRunContext const* cluster)
{
  try {
    return QueryExecution{pipelines,
                          stages,
                          catalog,
                          placement,
                          resources,
                          topology,
                          exchange_layout,
                          exchange_backend,
                          cluster}
      .run();
  } catch (...) {
    // A failure outside a stage, such as invalid options on this rank only, must also release
    // the other ranks. Aborting twice keeps the first reason.
    if (placement.num_ranks > 1 && cluster != nullptr && cluster->control_plane != nullptr) {
      cluster->control_plane->abort(describe_failure(std::current_exception()));
    }
    throw;
  }
}

}  // namespace dbcompiler
