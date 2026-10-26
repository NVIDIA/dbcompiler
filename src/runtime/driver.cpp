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
#include "cuda_exchange.hpp"
#include "operator_blueprint.hpp"
#include "plan_lowering.hpp"
#include "query_execution.hpp"
#include "stage_schedule.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <algorithm>
#include <exception>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace dbcompiler {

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
                                   options.io_cache,
                                   options.transport};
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
  auto result = execute_pipeline_stages(pipelines_,
                                        stages_,
                                        catalog,
                                        placement,
                                        resources,
                                        selected.front()->topology(),
                                        exchange_layout_);
  return result;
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
                                   ExchangeLayout exchange_layout)
{
  initialize_jit_compiler();

  CompiledQuery query;
  query.exchange_layout_ = exchange_layout;
  query.pipelines_       = PlanLowering{catalog, exchange_layout}.lower(root);
  query.stages_          = make_stages(query.pipelines_);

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
  // One GPU has no links to inspect, so it skips the topology discovery.
  ExchangeLayout const exchange_layout = options.exchange_layout.value_or(
    devices.size() == 1 ? ExchangeLayout::preserve
                        : choose_exchange_layout(devices, MachineTopology::discover()));
  CompiledQuery query = CompiledQuery::lower(root, catalog, exchange_layout);
  std::vector<GPUDeviceId> device_list(devices.begin(), devices.end());
  JitCompileService::Handle handle = service.submit(query.code_containers());
  return PendingQuery{std::move(query), std::move(handle), std::move(device_list)};
}

}  // namespace dbcompiler
