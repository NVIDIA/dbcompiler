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
#include "plan_lowering.hpp"
#include "query_execution.hpp"
#include "stage_schedule.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <algorithm>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace dbcompiler {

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
                                   options.io_cache,
                                   options.transport};
  try {
    auto result = execute_pipeline_stages(
      pipelines_, stages_, catalog, placement, std::span{&resource, 1}, topology);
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
  DBCOMPILER_EXPECTS(options.transport == nullptr || options.transport == &runtime.transport(),
                     "CompiledQuery requires the selected runtime's transport");
  ExecutionResource resource{
    selected,
    runtime.stream(),
    runtime.mr(),
    &runtime.workers(),
    runtime.host_runtime() == nullptr ? std::vector<int>{} : runtime.host_runtime()->cpus(),
    options.staging_mr,
    runtime.input_cache(),
    options.io_cache,
    &runtime.transport()};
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
  std::unique_ptr<Table> result = execute_pipeline_stages(
    pipelines_, stages_, catalog, placement, std::span{&resource, 1}, runtime.topology());
  runtime.synchronize();
  return result;
}

std::unique_ptr<Table> CompiledQuery::execute(Catalog const& catalog,
                                              std::span<std::shared_ptr<GPURuntime> const> runtimes,
                                              ExecuteOptions options) const
{
  std::vector<GPUDeviceId> available;
  for (auto const& runtime : runtimes) {
    DBCOMPILER_EXPECTS(runtime != nullptr, "CompiledQuery requires non-null runtimes");
    DBCOMPILER_EXPECTS(
      std::find(available.begin(), available.end(), runtime->device()) == available.end(),
      "Duplicate runtime GPU");
    available.push_back(runtime->device());
  }
  RunPlacement const placement{available, options};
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
  prepare(placement.gpus);
  std::vector<ExecutionResource> resources;
  for (auto const& runtime : selected) {
    CUDADeviceGuard const guard{runtime->device()};
    DBCOMPILER_EXPECTS(&runtime->transport() == &selected.front()->transport(),
                       "Selected runtimes must belong to one shared transport group");
    DBCOMPILER_EXPECTS(
      options.input_cache == nullptr || options.input_cache == runtime->input_cache(),
      "CompiledQuery requires the selected runtime's input cache");
    DBCOMPILER_EXPECTS(options.transport == nullptr || options.transport == &runtime->transport(),
                       "CompiledQuery requires the selected runtime's transport");
    ExecutionResource resource{
      runtime->device(),
      runtime->stream(),
      runtime->mr(),
      &runtime->workers(),
      runtime->host_runtime() == nullptr ? std::vector<int>{} : runtime->host_runtime()->cpus(),
      options.staging_mr,
      runtime->input_cache(),
      options.io_cache,
      &runtime->transport()};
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
  auto result = execute_pipeline_stages(
    pipelines_, stages_, catalog, placement, resources, selected.front()->topology());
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
  query.stages_    = make_stages(query.pipelines_);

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
