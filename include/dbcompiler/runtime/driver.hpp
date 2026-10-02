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

#pragma once

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/base.hpp>
#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace dbcompiler {

struct Pipeline;
class BufferTransport;
struct Stage;
class GPURuntime;
namespace io {
class IOCache;
}

/**
 * @brief Per-run resources and tuning options for `CompiledQuery::execute`.
 *
 * These are properties of a particular run, not of the compiled code. This is helpful, for
 * example, by running a parameter sweep without regenerating the compiled code.
 */
struct ExecuteOptions {
  /// Total execution threads, including the caller. Defaults to one per selected GPU.
  /// Must be positive and provide at least one worker per selected GPU.
  std::optional<SizeType> num_threads;
  /// Pinned host resource used to stage file-backed data before copying it to the device.
  std::optional<rmm::host_device_async_resource_ref> staging_mr;
  /**
   * @brief Optional device input cache.
   *
   * It must be bound to the `mr` passed to `execute`, outlive the run, and be destroyed before the
   * memory resource.
   */
  DeviceInputCache* input_cache = nullptr;
  /// Optional node-local file cache. Its staging storage must outlive the run.
  io::IOCache* io_cache = nullptr;
  /// Optional transfer backend used with run-owned buffers and streams. Must outlive the run.
  BufferTransport const* transport = nullptr;
  /// Ordered subset of the supplied runtimes. Instances and workers map round-robin to this list.
  /// Omission uses all supplied runtimes. An explicitly empty selection is invalid.
  std::optional<std::vector<GPUDeviceId>> gpus;
  /// Parallel pipeline width. Defaults to the selected GPU count.
  std::optional<SizeType> num_instances;
  /// Hash partition count for exchange routing. Defaults to the parallel instance count.
  std::optional<SizeType> num_hash_partitions;
};

/**
 * @brief A compiled plan, ready to execute as often as wanted.
 *
 * Produced by `compile_plan`. A compiled query is a program, not a running one: it holds the
 * generated GPU code and nothing that belongs to any single run, which is what lets one query be
 * timed over repeated runs or shared by runs on separate streams (safe as long as `mr` is
 * thread-safe). docs/runtime.md explains the reasoning behind that separation.
 */
class CompiledQuery {
 public:
  // We can only declare but not define these functions here because pipelines_ holds Pipeline,
  // which is only forward-declared. Destroying or replacing it requires the complete class
  // definition. Therefore, the destructor and move operations are defaulted in driver.cpp
  CompiledQuery(CompiledQuery&&) noexcept;
  CompiledQuery& operator=(CompiledQuery&&) noexcept;
  ~CompiledQuery();

  CompiledQuery(CompiledQuery const&)            = delete;
  CompiledQuery& operator=(CompiledQuery const&) = delete;

  /**
   * @brief Runs the query and returns its result.
   *
   * Each call executes the query afresh and leaves nothing behind, so the same compiled query can
   * serve a benchmarking loop or several runs at once. The catalog need not be the instance the
   * plan was compiled against, as long as it registers the same schema; a query can therefore
   * outlive the data it was compiled for and run again over reloaded or swapped tables.
   *
   * The result never points into the query's internal state, so it stays valid once the call
   * returns and outlives the query itself. It may still reference catalog storage. Internal
   * pipeline results are reclaimed at deterministic completion boundaries once their execution
   * and data-provenance dependencies are gone.
   *
   * Each GPU independently executes the local pipelines in a stage. Stage barriers synchronize
   * cross-instance work and submitted deliveries before constructing the next stage. The caller
   * still owns the supplied stream and memory resource.
   *
   * @param[in] catalog Tables the query reads; must outlive the call and the returned table.
   * @param[in] stream  CUDA stream for coordination and finalization. Must outlive the result and
   *                    any input cache supplied in options.
   * @param[in] mr      Device memory resource for temporary and result allocations; must outlive
   *                    the returned table and be thread-safe when `options.num_threads > 1`.
   * @param[in] options Per-run resources and tuning options.
   *
   * @return The result table.
   */
  [[nodiscard]] std::unique_ptr<Table> execute(Catalog const& catalog,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr,
                                               ExecuteOptions const& options = {}) const;

  /**
   * @brief Runs on one runtime and returns a ready result.
   *
   * Serializes queries using this runtime while allowing its workers to process chunks
   * concurrently. Different runtimes can execute this same compiled query concurrently. The catalog
   * and runtime must remain alive while the result uses their storage. options.input_cache and
   * options.transport must be null or refer to this runtime's corresponding resources. The
   * caller's selected device is restored on success and failure.
   */
  [[nodiscard]] std::unique_ptr<Table> execute(Catalog const& catalog,
                                               GPURuntime& runtime,
                                               ExecuteOptions options = {}) const;

  /**
   * @brief Runs stage templates on an ordered selection of a shared runtime group.
   *
   * Acquires each selected GPU once in device order. Workers share instances on their GPU within
   * the total thread budget, and each GPU advances through local pipelines independently until a
   * cross-instance stage boundary. The final pipeline must be single-instance. The selected
   * runtimes and catalog must outlive the returned table. Plans without explicit parallel
   * distribution reject cooperative runs. Per-device caches, staging pools, and transport come
   * from the runtimes.
   */
  [[nodiscard]] std::unique_ptr<Table> execute(
    Catalog const& catalog,
    std::span<std::shared_ptr<GPURuntime> const> runtimes,
    ExecuteOptions options = {}) const;

  /// Loads shared cubins and resolves handles on these devices without recompiling or relinking.
  void prepare(std::span<GPUDeviceId const> devices) const;
  [[nodiscard]] JitTimings jit_timings() const;

 private:
  friend CompiledQuery compile_plan(PlanNode const& root, Catalog const& catalog);

  CompiledQuery() = default;

  /// Pipelines in execution order; the last one produces the query result.
  std::vector<Pipeline> pipelines_;
  std::vector<Stage> stages_;
};

/**
 * @brief Compiles a plan into a query that can be executed repeatedly.
 *
 * Compiling generates GPU code for the plan. Nothing about the compiled query depends on the data,
 * so a plan can be compiled before its tables are loaded, and only the registered schema is
 * consulted here. Column names are resolved and every column reference is type-checked while
 * compiling, so a malformed plan is rejected up front instead of producing wrong answers during
 * execution.
 *
 * Requires an initialized CUDA context on the calling thread.
 *
 * @param[in] root    Root of the plan to compile.
 * @param[in] catalog Catalog registering the schemas the plan reads. Its tables do not need to
 *                    hold any data yet.
 * @return The compiled query.
 *
 * @throw NotImplementedError if the plan uses a node the driver cannot compile yet, or reads a
 *        column whose compression format it cannot handle yet.
 * @throw LogicError if a column name is not part of the table's schema, or a column reference is
 *        out of range or mistyped against the schema it reads.
 */
[[nodiscard]] CompiledQuery compile_plan(PlanNode const& root, Catalog const& catalog);

/// Compiles once on the first runtime and prepares the binary on every runtime in the group.
/// Preserves the caller's selected device. The group must be nonempty and use identical GPUs.
[[nodiscard]] CompiledQuery compile_plan(PlanNode const& root,
                                         Catalog const& catalog,
                                         std::span<std::shared_ptr<GPURuntime> const> runtimes);

}  // namespace dbcompiler
