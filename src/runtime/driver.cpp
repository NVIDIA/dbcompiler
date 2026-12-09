/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "concrete_operator_blueprints.hpp"
#include "cuda_exchange.hpp"
#include "operator_blueprint.hpp"
#include "plan_lowering.hpp"
#include "query_execution.hpp"
#include "stage_schedule.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/runtime/cluster_runtime.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/fingerprint.hpp>

#include <algorithm>
#include <exception>
#include <memory>
#include <span>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

/// Retires every runtime of a run across nodes that failed with `error`.
void retire_runtimes(std::span<std::shared_ptr<GPURuntime> const> runtimes,
                     std::exception_ptr const& error) noexcept
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& exception) {
    for (auto const& runtime : runtimes) {
      runtime->retire(exception.what());
    }
  } catch (...) {
    for (auto const& runtime : runtimes) {
      runtime->retire("unknown exception");
    }
  }
}

/// Identifies a run of a query by everything the ranks of a cluster must agree on: the compiled
/// plan and the options that decide placement and delivery. The thread budget is per rank and is
/// left out.
std::uint64_t run_fingerprint(std::uint64_t structure_fingerprint,
                              ExchangeLayout exchange_layout,
                              RunPlacement const& placement)
{
  Fingerprint fingerprint;
  fingerprint.add(structure_fingerprint);
  fingerprint.add(static_cast<std::uint8_t>(exchange_layout));
  fingerprint.add(static_cast<std::uint64_t>(placement.gpus.size()));
  fingerprint.add(static_cast<std::uint64_t>(placement.num_ranks));
  fingerprint.add(static_cast<std::uint64_t>(placement.num_instances));
  fingerprint.add(static_cast<std::uint64_t>(placement.num_hash_partitions));
  fingerprint.add(static_cast<std::int32_t>(
    placement.exchange_delivery.has_value() ? static_cast<int>(*placement.exchange_delivery) : -1));
  return fingerprint.value();
}

/// Identifies the files that parallel scans split among ranks. Ranks scan the row groups whose
/// index matches their rank, so registering the same files in another order, or files with other
/// contents, would scan some rows twice and others never. Paths are hashed whole, because files
/// in different directories can share a name and a layout, so every rank must register the files
/// under the same paths.
std::uint64_t input_fingerprint(std::span<Pipeline const> pipelines, Catalog const& catalog)
{
  Fingerprint fingerprint;
  for (Pipeline const& pipeline : pipelines) {
    if (pipeline.width != PipelineWidth::parallel) { continue; }
    for (auto const& blueprint : pipeline.operators) {
      auto const* scan = dynamic_cast<TableScanBlueprint const*>(blueprint.get());
      if (scan == nullptr || !catalog.is_file_backed(scan->table_name())) { continue; }
      io::FileTableMetadata const& files = catalog.get_file_metadata(scan->table_name());
      fingerprint.add(std::string_view{scan->table_name()});
      fingerprint.add(static_cast<std::uint64_t>(files.paths.size()));
      for (std::string const& path : files.paths) {
        fingerprint.add(std::string_view{path});
      }
      fingerprint.add(static_cast<std::uint64_t>(files.row_groups.size()));
      for (io::FileRowGroupMetadata const& row_group : files.row_groups) {
        fingerprint.add(static_cast<std::uint64_t>(row_group.file_idx));
        fingerprint.add(row_group.num_rows);
        for (io::FileColumnChunkMetadata const& chunk : row_group.column_chunks) {
          fingerprint.add(chunk.total_compressed_size);
        }
      }
    }
  }
  return fingerprint.value();
}

}  // namespace

CompiledQuery::CompiledQuery(CompiledQuery&&) noexcept            = default;
CompiledQuery& CompiledQuery::operator=(CompiledQuery&&) noexcept = default;
CompiledQuery::~CompiledQuery()                                   = default;

std::unique_ptr<Table> CompiledQuery::execute(Catalog const& catalog,
                                              cuda::stream_ref stream,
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
  RunPlacement const placement{std::span{&selected, 1}, options};
  prepare(placement.gpus);
  ExecutionWorkers workers{selected, cpus};
  ExecutionResource const resource{selected,
                                   stream,
                                   mr,
                                   &workers,
                                   cpus,
                                   options.staging_mr,
                                   options.input_cache,
                                   options.io_cache};
  try {
    auto result = execute_pipeline_stages(
      pipelines_, stages_, catalog, placement, std::span{&resource, 1}, topology, exchange_layout_);
    if (options.input_cache != nullptr) { options.input_cache->retarget_unpinned_entries(stream); }
    return result;
  } catch (...) {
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
  RunPlacement const placement{std::span{&selected, 1}, options};
  prepare(placement.gpus);
  DBCOMPILER_EXPECTS(options.input_cache == nullptr || options.input_cache == runtime.input_cache(),
                     "CompiledQuery requires the selected runtime's input cache");
  ExecutionResource resource{
    selected,
    runtime.stream(),
    runtime.mr(),
    &runtime.workers(),
    runtime.host_runtime() == nullptr ? std::vector<int>{} : runtime.host_runtime()->cpus(),
    options.staging_mr,
    runtime.input_cache(),
    options.io_cache};
  for (Pipeline const& pipeline : pipelines_) {
    for (auto const& blueprint : pipeline.operators) {
      auto const* scan = dynamic_cast<TableScanBlueprint const*>(blueprint.get());
      if (scan != nullptr && catalog.is_file_backed(scan->table_name())) {
        DBCOMPILER_EXPECTS(runtime.host_runtime() != nullptr,
                           "File scan requires a known CPU NUMA home",
                           NotImplementedError);
        resource.staging_mr = runtime.host_runtime()->staging_mr();
        resource.io_cache   = runtime.host_runtime()->io_cache();
      }
    }
  }
  std::unique_ptr<Table> result = execute_pipeline_stages(pipelines_,
                                                          stages_,
                                                          catalog,
                                                          placement,
                                                          std::span{&resource, 1},
                                                          runtime.topology(),
                                                          exchange_layout_);
  runtime.synchronize();
  return result;
}

std::unique_ptr<Table> CompiledQuery::execute(Catalog const& catalog,
                                              std::span<std::shared_ptr<GPURuntime> const> runtimes,
                                              ExecuteOptions options) const
{ return execute_on_ranks(catalog, runtimes, options, 0, 1, nullptr); }

std::unique_ptr<Table> CompiledQuery::execute(Catalog const& catalog,
                                              ClusterRuntime const& cluster,
                                              ExecuteOptions options) const
{
  if (!options.num_threads.has_value()) { options.num_threads = cluster.num_threads(); }
  if (cluster.world_size() == 1) { return execute(catalog, cluster.runtimes(), options); }
  auto const run = cluster.acquire_run();

  // A failed control plane cannot carry another run. The cluster may have failed between runs, so
  // this check is needed even though a failed run also retires its runtimes.
  if (auto const failure = cluster.control_plane().failure()) {
    throw ClusterError{"The cluster failed in an earlier run and must be joined again: " +
                       *failure};
  }

  try {
    DBCOMPILER_EXPECTS(multi_node_,
                       "Compile the query with CompileOptions::multi_node to run it across nodes");
    DBCOMPILER_EXPECTS(!options.gpus.has_value(),
                       "A run across nodes uses the GPUs that each rank joined the cluster with");
    return execute_on_ranks(catalog,
                            cluster.runtimes(),
                            options,
                            static_cast<SizeType>(cluster.rank()),
                            static_cast<SizeType>(cluster.world_size()),
                            &cluster);
  } catch (...) {
    // The other ranks would otherwise wait for this one at their first barrier.
    try {
      std::rethrow_exception(std::current_exception());
    } catch (std::exception const& error) {
      cluster.control_plane().abort(error.what());
    } catch (...) {
      cluster.control_plane().abort("unknown exception");
    }
    throw;
  }
}

std::unique_ptr<Table> CompiledQuery::execute_on_ranks(
  Catalog const& catalog,
  std::span<std::shared_ptr<GPURuntime> const> runtimes,
  ExecuteOptions const& options,
  SizeType rank,
  SizeType num_ranks,
  ClusterRuntime const* cluster) const
{
  std::vector<GPUDeviceId> available;
  for (auto const& runtime : runtimes) {
    DBCOMPILER_EXPECTS(runtime != nullptr, "CompiledQuery requires non-null runtimes");
    DBCOMPILER_EXPECTS(
      std::find(available.begin(), available.end(), runtime->device()) == available.end(),
      "Duplicate runtime GPU");
    available.push_back(runtime->device());
  }
  RunPlacement const placement{available, options, rank, num_ranks};
  std::vector<std::shared_ptr<GPURuntime>> selected;
  for (GPUDeviceId device : placement.gpus) {
    selected.push_back(
      *std::find_if(runtimes.begin(), runtimes.end(), [device](auto const& runtime) {
        return runtime->device() == device;
      }));
  }
  auto ordered = selected;
  std::sort(ordered.begin(), ordered.end(), [](auto const& left, auto const& right) {
    return left->device().value < right->device().value;
  });
  std::vector<std::unique_lock<std::mutex>> leases;
  for (auto const& runtime : ordered) {
    leases.push_back(runtime->acquire_execution());
  }

  // prepare() loads the query's already-linked GPU code onto each GPU of the run
  prepare(placement.gpus);

  std::vector<ExecutionResource> resources;
  for (auto const& runtime : selected) {
    CUDADeviceGuard const guard{runtime->device()};
    std::span<GPUDeviceId const> const group = runtime->group_devices();
    for (GPUDeviceId device : placement.gpus) {
      DBCOMPILER_EXPECTS(std::find(group.begin(), group.end(), device) != group.end(),
                         "Selected runtimes must belong to one runtime group");
    }
    DBCOMPILER_EXPECTS(
      options.input_cache == nullptr || options.input_cache == runtime->input_cache(),
      "CompiledQuery requires the selected runtime's input cache");
    ExecutionResource resource{
      runtime->device(),
      runtime->stream(),
      runtime->mr(),
      &runtime->workers(),
      runtime->host_runtime() == nullptr ? std::vector<int>{} : runtime->host_runtime()->cpus(),
      options.staging_mr,
      runtime->input_cache(),
      options.io_cache};
    for (Pipeline const& pipeline : pipelines_) {
      for (auto const& blueprint : pipeline.operators) {
        auto const* scan = dynamic_cast<TableScanBlueprint const*>(blueprint.get());
        if (scan != nullptr && catalog.is_file_backed(scan->table_name())) {
          DBCOMPILER_EXPECTS(runtime->host_runtime() != nullptr,
                             "File scan requires a CPU NUMA home",
                             NotImplementedError);
          resource.staging_mr = runtime->host_runtime()->staging_mr();
          resource.io_cache   = runtime->host_runtime()->io_cache();
        }
      }
    }
    resources.push_back(resource);
  }

  std::optional<ClusterRunContext> run_context;
  if (cluster != nullptr) {
    cluster->warn_if_run_exceeds_threads(placement.num_threads);
    Fingerprint fingerprint;
    fingerprint.add(run_fingerprint(structure_fingerprint_, exchange_layout_, placement));
    fingerprint.add(input_fingerprint(pipelines_, catalog));
    run_context =
      ClusterRunContext{&cluster->control_plane(), cluster->remote_memory(), fingerprint.value()};
  }
  try {
    return execute_pipeline_stages(pipelines_,
                                   stages_,
                                   catalog,
                                   placement,
                                   resources,
                                   selected.front()->topology(),
                                   exchange_layout_,
                                   nullptr,
                                   run_context.has_value() ? &*run_context : nullptr);
  } catch (...) {
    // Other ranks may still read chunks that this run published and has now freed. The abort
    // reaches them asynchronously, and with VMM their kernels read this rank's pool directly until
    // they stop their stage. If later work on these runtimes were given those blocks, it would
    // overwrite them under the readers. Retiring the runtimes while this call still holds their
    // query slots keeps every later caller out.
    if (cluster != nullptr) { retire_runtimes(selected, std::current_exception()); }
    throw;
  }
}

std::vector<CodeContainer*> CompiledQuery::code_containers() const
{
  std::vector<CodeContainer*> containers;
  for (Pipeline const& pipeline : pipelines_) {
    for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipeline.operators) {
      CodeContainer* const container = blueprint->code_container();
      if (container != nullptr) { containers.push_back(container); }
    }
  }
  return containers;
}

void CompiledQuery::prepare(std::span<GPUDeviceId const> devices) const
{
  for (CodeContainer* container : code_containers()) {
    for (GPUDeviceId device : devices) {
      container->prepare(device);
    }
  }
}

std::vector<LinkUnitTimings> CompiledQuery::link_unit_timings() const
{
  // Walks the operators in the same order as code_containers(), which defines container_idx.
  std::vector<LinkUnitTimings> link_units;
  SizeType container_idx = 0;
  for (SizeType pipeline_idx = 0; pipeline_idx < pipelines_.size(); ++pipeline_idx) {
    auto const& operators = pipelines_[pipeline_idx].operators;
    for (SizeType operator_idx = 0; operator_idx < operators.size(); ++operator_idx) {
      CodeContainer const* const container = operators[operator_idx]->code_container();
      if (container == nullptr) { continue; }
      std::vector<JitTimings> const unit_timings              = container->unit_timings();
      std::vector<std::vector<std::string>> unit_kernel_names = container->unit_kernel_names();
      for (SizeType unit_idx = 0; unit_idx < unit_timings.size(); ++unit_idx) {
        link_units.push_back(LinkUnitTimings{.container_idx = container_idx,
                                             .pipeline_idx  = pipeline_idx,
                                             .operator_idx  = operator_idx,
                                             .unit_idx      = unit_idx,
                                             .kernel_names = std::move(unit_kernel_names[unit_idx]),
                                             .timings      = unit_timings[unit_idx]});
      }
      ++container_idx;
    }
  }
  return link_units;
}

CompiledQuery CompiledQuery::lower(PlanNode const& root,
                                   Catalog const& catalog,
                                   ExchangeLayout exchange_layout,
                                   bool multi_node)
{
  initialize_jit_compiler();

  CompiledQuery query;
  query.exchange_layout_ = exchange_layout;
  query.multi_node_      = multi_node;
  query.pipelines_       = PlanLowering{catalog, exchange_layout, multi_node}.lower(root);
  query.stages_          = make_stages(query.pipelines_);
  if (multi_node) {
    require_node_local_dependencies(query.pipelines_);
    reject_dictionary_id_conversions(query.pipelines_);
  }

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

  // Ranks of a cluster each compile the plan themselves, so they compare this before running.
  // Compiling releases the generated sources, so the code is hashed now.
  Fingerprint fingerprint;
  fingerprint.add(static_cast<std::uint8_t>(exchange_layout));
  fingerprint.add(multi_node);
  for (Pipeline const& pipeline : query.pipelines_) {
    fingerprint.add(static_cast<std::uint8_t>(pipeline.width));
    fingerprint.add(pipeline.requires_global_barrier_before);
    for (std::vector<PipelineId> const* dependencies :
         {&pipeline.execution_dependencies, &pipeline.retained_provenance_dependencies}) {
      fingerprint.add(static_cast<std::uint64_t>(dependencies->size()));
      for (PipelineId dependency : *dependencies) {
        fingerprint.add(static_cast<std::uint64_t>(dependency));
      }
    }
    for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipeline.operators) {
      fingerprint.add(std::string_view{typeid(*blueprint).name()});
      blueprint->add_to_fingerprint(fingerprint);
      CodeContainer const* const container = blueprint->code_container();
      fingerprint.add(container == nullptr ? std::uint64_t{0} : container->source_fingerprint());
    }
  }
  for (Stage const& stage : query.stages_) {
    fingerprint.add(static_cast<std::uint64_t>(stage.pipelines.size()));
    for (PipelineId pipeline_id : stage.pipelines) {
      fingerprint.add(static_cast<std::uint64_t>(pipeline_id));
    }
  }
  query.structure_fingerprint_ = fingerprint.value();
  return query;
}

PendingQuery::PendingQuery(CompiledQuery query,
                           JitCompileService::Handle handle,
                           std::vector<GPUDeviceId> devices)
  : query_{std::move(query)}, handle_{std::move(handle)}, devices_{std::move(devices)}
{
}

PendingQuery::PendingQuery(PendingQuery&& other) noexcept
  : query_{std::exchange(other.query_, std::nullopt)},
    handle_{std::move(other.handle_)},
    devices_{std::move(other.devices_)}
{
}

PendingQuery& PendingQuery::operator=(PendingQuery&& other) noexcept
{
  if (this != &other) {
    wait_quietly();
    query_   = std::exchange(other.query_, std::nullopt);
    handle_  = std::move(other.handle_);
    devices_ = std::move(other.devices_);
  }
  return *this;
}

PendingQuery::~PendingQuery() { wait_quietly(); }

void PendingQuery::wait_quietly() noexcept
{
  if (!query_.has_value()) { return; }
  try {
    handle_.wait();
  } catch (...) {
    // get() reports failures. A pending query destroyed without get() discards the outcome.
  }
}

bool PendingQuery::is_ready() const { return handle_.is_ready(); }

CompiledQuery PendingQuery::get()
{
  DBCOMPILER_EXPECTS(query_.has_value(), "PendingQuery::get: the query was already retrieved");
  std::exception_ptr failure;
  try {
    handle_.wait();
  } catch (...) {
    failure = std::current_exception();
  }
  // The workers are done with the query, so it can leave this object even after a failure.
  CompiledQuery query = std::move(*query_);
  query_.reset();
  if (failure) { std::rethrow_exception(failure); }
  query.prepare(devices_);
  return query;
}

PendingQuery compile_plan_async(PlanNode const& root,
                                Catalog const& catalog,
                                std::span<GPUDeviceId const> devices,
                                JitCompileService& service,
                                CompileOptions const& options)
{
  DBCOMPILER_EXPECTS(!devices.empty(), "compile_plan_async requires at least one GPU");
  // With the first GPU current, lowering validates the JIT target against it and the submission
  // records its context, so the code links and first loads there.
  CUDADeviceGuard const guard{devices.front()};
  // Multi-node plans require dense exchange.
  ExchangeLayout const exchange_layout = options.exchange_layout.value_or(
    options.multi_node    ? ExchangeLayout::dense
    : devices.size() == 1 ? ExchangeLayout::preserve
                          : choose_exchange_layout(devices, MachineTopology::discover()));
  DBCOMPILER_EXPECTS(!options.multi_node || exchange_layout == ExchangeLayout::dense,
                     "A plan compiled for several nodes needs the dense exchange layout",
                     NotImplementedError);
  CompiledQuery query = CompiledQuery::lower(root, catalog, exchange_layout, options.multi_node);
  std::vector<GPUDeviceId> device_list(devices.begin(), devices.end());
  JitCompileService::Handle handle = service.submit(query.code_containers());
  return PendingQuery{std::move(query), std::move(handle), std::move(device_list)};
}

}  // namespace dbcompiler
