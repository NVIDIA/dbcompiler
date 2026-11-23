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
#include <dbcompiler/runtime/exchange.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace dbcompiler {

struct Pipeline;
class CodeContainer;
class ClusterRuntime;
class PendingQuery;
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
  /// Total execution threads, including the caller. Defaults to one per selected GPU, or on a
  /// cluster to ClusterRuntime::num_threads(). Must provide at least one worker per selected GPU.
  std::optional<SizeType> num_threads;
  /// Pinned host resource used to stage file-backed data before copying it to the device.
  std::optional<rmm::host_device_async_resource_ref> staging_mr;
  /// Optional device input cache. It must be bound to the `mr` passed to `execute`, outlive the
  /// run, and be destroyed before the memory resource.
  DeviceInputCache* input_cache = nullptr;
  /// Optional node-local file cache. Its staging storage must outlive the run.
  io::IOCache* io_cache = nullptr;
  /// Ordered subset of the supplied runtimes. Instances and workers map round-robin to this list.
  /// Omission uses all supplied runtimes. An explicitly empty selection is invalid.
  std::optional<std::vector<GPUDeviceId>> gpus;
  /// Parallel pipeline width. Defaults to the selected GPU count.
  std::optional<SizeType> num_instances;
  /// Hash partition count for exchange routing. Defaults to the parallel instance count.
  std::optional<SizeType> num_hash_partitions;
  /// How exchange receivers obtain chunks published on a GPU. A query compiled with the preserve
  /// exchange layout always borrows. For a dense query, a receiver by default borrows chunks from
  /// its own GPU and from GPUs connected to it by NVLink, and copies chunks from GPUs connected
  /// only by PCIe. Setting this applies one class to every pair of GPUs, including a receiver on
  /// the producer's own GPU. Requesting copy for a preserve query throws NotImplementedError.
  std::optional<ExchangeDeliveryClass> exchange_delivery;
};

/**
 * @brief Options for `compile_plan_async` that change the generated code.
 *
 * Unlike `ExecuteOptions`, these are fixed once a plan is compiled, because kernels are built for
 * the exact column shapes they decide.
 */
struct CompileOptions {
  /// Column shape of the chunks that broadcast and gather deliver. Defaults to dense when any two
  /// of the compile GPUs are connected only by PCIe or the plan is compiled for several nodes,
  /// and to preserve otherwise.
  std::optional<ExchangeLayout> exchange_layout;
  /**
   * @brief Compiles the plan for runs that span several nodes.
   *
   * Receivers on another node always copy chunks, so such a plan has the dense exchange layout.
   * Lowering also rejects any dependency between a single pipeline and a parallel pipeline that
   * does not go through an exchange. A single pipeline runs only on the first node, a parallel
   * pipeline has instances on every node, and only exchanges move data between nodes. A query
   * compiled this way can still run on a single node.
   */
  bool multi_node = false;
};

/**
 * @brief How long one link unit of a compiled query took to compile and link, and where the unit
 * comes from.
 *
 * A link unit is one nvJitLink invocation. Each operator that runs generated code owns one code
 * container, and a container holds one or more link units.
 */
struct LinkUnitTimings {
  /// Index of the unit's container among the query's containers, counted in pipeline order and then
  /// operator order.
  SizeType container_idx;
  /// Pipeline of the operator that owns the container, in execution order.
  SizeType pipeline_idx;
  /// Position of that operator within its pipeline, where 0 is the pipeline's source.
  SizeType operator_idx;
  /// Position of the unit within its container, in the order the container added its units.
  SizeType unit_idx;
  /// Names of the precompiled kernel objects the unit links, such as "project_kernel".
  std::vector<std::string> kernel_names;
  /// The unit's timings. `compile_ms` sums the unit's fragment compile times, which may overlap.
  JitTimings timings;
};

/**
 * @brief A compiled plan, ready to execute as often as wanted.
 *
 * Produced by `compile_plan_async`. A compiled query is a program, not a running one: it holds the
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
   *
   * @throw LogicError if `options` is invalid, for example if it selects a GPU other than the
   *        current device or asks for fewer instances or threads than selected GPUs.
   */
  [[nodiscard]] std::unique_ptr<Table> execute(Catalog const& catalog,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr,
                                               ExecuteOptions const& options = {}) const;

  /**
   * @brief Runs the query on one runtime and returns its result after all of its GPU work has
   * finished.
   *
   * Serializes queries using this runtime while allowing its workers to process chunks
   * concurrently. Different runtimes can execute this same compiled query concurrently. The
   * caller's selected device is restored on success and failure.
   *
   * @param[in] catalog Tables the query reads. Must remain alive while the result uses its storage.
   * @param[in] runtime Runtime that supplies the GPU, stream, memory resource, workers, and input
   * cache. Must remain alive while the result uses its storage.
   * @param[in] options Per-run options. `options.input_cache` must be null or refer to this
   *                    runtime's own cache.
   *
   * @return The result table. The runtime's stream has been synchronized, so it is ready to read.
   *
   * @throw LogicError if `options` is invalid or refers to another runtime's cache.
   * @throw NotImplementedError if the query scans a file-backed table and the runtime's GPU has no
   *        known CPU NUMA home.
   */
  [[nodiscard]] std::unique_ptr<Table> execute(Catalog const& catalog,
                                               GPURuntime& runtime,
                                               ExecuteOptions options = {}) const;

  /**
   * @brief Runs the query across an ordered selection of GPUs from one runtime group.
   *
   * Acquires each selected runtime once, in device order, so concurrent runs over overlapping
   * selections cannot deadlock. Workers share instances on their GPU within the total thread
   * budget, and each GPU advances through local pipelines independently until a cross-instance
   * stage boundary. The final pipeline must be single-instance. Per-device caches and staging
   * pools come from the runtimes.
   *
   * @param[in] catalog  Tables the query reads. Must outlive the returned table.
   * @param[in] runtimes Runtimes to choose GPUs from. They must be non-null, use distinct GPUs, and
   *                     belong to one group from `GPURuntime::create_group`. The selected runtimes
   *                     must outlive the returned table.
   * @param[in] options  Per-run options. `options.gpus` selects and orders a subset of `runtimes`.
   *                     `options.input_cache` must be null or be the cache that every selected
   *                     runtime uses.
   *
   * @return The result table.
   *
   * @throw LogicError if a runtime is null, two runtimes share a GPU, the selected runtimes belong
   *        to different groups, or `options` is invalid.
   * @throw NotImplementedError if the query scans a file-backed table and a selected GPU has no
   *        known CPU NUMA home.
   */
  [[nodiscard]] std::unique_ptr<Table> execute(
    Catalog const& catalog,
    std::span<std::shared_ptr<GPURuntime> const> runtimes,
    ExecuteOptions options = {}) const;

  /**
   * @brief Runs the query across every rank of a cluster, and returns the result on rank 0.
   *
   * Every rank calls this with the same query and options, and rank 0 receives the result while
   * every other rank receives null. Each rank runs the instances on the GPUs it joined the
   * cluster with. `options.num_instances` and `options.num_hash_partitions` count instances and
   * partitions across all ranks, and default to the total GPU count. `options.num_threads` is
   * this rank's worker budget and defaults to the cluster's num_threads(). A file-backed table must
   * be registered with the same files on every rank, and each rank scans its own share of its row
   * groups. An in-memory table holds what this rank loaded, and this rank scans all of it.
   *
   * A cluster of one rank runs exactly like the overload that takes runtimes. When any rank
   * fails, every rank's call throws, and the cluster must be joined again.
   *
   * @throw LogicError if the query was not compiled with CompileOptions::multi_node and the
   *        cluster has several ranks, or `options` selects GPUs, or ranks disagree about the plan
   *        or the options.
   * @throw ClusterError if another rank fails.
   */
  [[nodiscard]] std::unique_ptr<Table> execute(Catalog const& catalog,
                                               ClusterRuntime const& cluster,
                                               ExecuteOptions options = {}) const;

  /**
   * @brief Loads the compiled code on each of the given GPUs.
   *
   * The code is compiled and linked once and shared by every GPU. This loads the shared cubins and
   * resolves kernel handles on each GPU without recompiling or relinking, and skips GPUs that are
   * already prepared. `execute` prepares the GPUs it runs on, so calling this beforehand only moves
   * the loading cost out of the first run.
   *
   * @param[in] devices GPUs to load the code on. They must have the same architecture as the GPU
   *                    the code was compiled for.
   */
  void prepare(std::span<GPUDeviceId const> devices) const;

  /**
   * @brief Reports how long each link unit of the query took to compile and link, and where each
   * unit comes from.
   *
   * A query cannot finish compiling before its slowest link, so the largest `jitlink_ms` is a lower
   * bound on its compile latency. The entries are durations of work, not a schedule. A unit's
   * fragments may compile in parallel, and so may a container's units, so summing entries gives
   * host CPU time rather than elapsed time.
   *
   * @return One entry per link unit, ordered by container and then by unit.
   */
  [[nodiscard]] std::vector<LinkUnitTimings> link_unit_timings() const;

  /**
   * @brief Reports the column shape the query gives the chunks that broadcast and gather deliver.
   *
   * The layout is fixed at compile time and decides whether runs of this query may copy chunks
   * between GPUs. Only a dense query accepts `ExchangeDeliveryClass::copy`.
   *
   * @return The exchange layout the query was compiled with.
   */
  [[nodiscard]] ExchangeLayout exchange_layout() const { return exchange_layout_; }

 private:
  friend PendingQuery compile_plan_async(PlanNode const& root,
                                         Catalog const& catalog,
                                         std::span<GPUDeviceId const> devices,
                                         JitCompileService& service,
                                         CompileOptions const& options);

  CompiledQuery() = default;

  /// Lowers and validates `root` into pipelines whose code is not compiled yet.
  [[nodiscard]] static CompiledQuery lower(PlanNode const& root,
                                           Catalog const& catalog,
                                           ExchangeLayout exchange_layout,
                                           bool multi_node);

  /// Code containers of the operators that run generated code, in pipeline and operator order.
  [[nodiscard]] std::vector<CodeContainer*> code_containers() const;

  /// Runs on `runtimes` as rank `rank` of `num_ranks`. `cluster` is null for one rank.
  [[nodiscard]] std::unique_ptr<Table> execute_on_ranks(
    Catalog const& catalog,
    std::span<std::shared_ptr<GPURuntime> const> runtimes,
    ExecuteOptions const& options,
    SizeType rank,
    SizeType num_ranks,
    ClusterRuntime const* cluster) const;

  /// Pipelines in execution order; the last one produces the query result.
  std::vector<Pipeline> pipelines_;
  std::vector<Stage> stages_;
  ExchangeLayout exchange_layout_ = ExchangeLayout::preserve;
  bool multi_node_                = false;
  /// Hash of the lowered pipelines and their generated code, which ranks compare before running.
  std::uint64_t structure_fingerprint_ = 0;
};

/**
 * @brief A plan whose generated code is still compiling.
 *
 * Returned by `compile_plan_async`. While the code compiles, the caller can submit more plans or
 * run other queries, and then call `get` for the compiled query.
 *
 * Destroying a pending query that was never retrieved waits for its compilation to finish, because
 * the compile workers write into the query's code until then.
 */
class PendingQuery {
 public:
  /**
   * @brief Takes over another pending query's compilation.
   *
   * @param[in,out] other Pending query to take over. It is left empty. Its `is_ready` and `get`
   *                      throw `LogicError`, and destroying it does not wait.
   */
  PendingQuery(PendingQuery&& other) noexcept;

  /**
   * @brief Waits for this query's unretrieved compilation, if any, then takes over `other`'s.
   *
   * The outcome of the replaced compilation is discarded, including any failure.
   *
   * @param[in,out] other Pending query to take over. It is left empty, as after move construction.
   *
   * @return This pending query.
   */
  PendingQuery& operator=(PendingQuery&& other) noexcept;

  /**
   * @brief Waits for compilation to finish if the query was never retrieved.
   *
   * The outcome is discarded, including any failure.
   */
  ~PendingQuery();

  PendingQuery(PendingQuery const&)            = delete;
  PendingQuery& operator=(PendingQuery const&) = delete;

  /**
   * @brief Returns whether compilation has finished, whether or not it succeeded.
   *
   * Does not block. Once this returns `true`, `get` no longer waits for compilation, but it still
   * loads the code on every GPU.
   *
   * @return `true` once compilation has finished.
   *
   * @throw LogicError if this pending query was moved from.
   */
  [[nodiscard]] bool is_ready() const;

  /**
   * @brief Waits for compilation, prepares the code on every GPU passed to `compile_plan_async`,
   * and returns the query.
   *
   * Preparation runs on the calling thread and restores its selected device. Like
   * `std::future::get`, this can be called only once, even if compilation failed.
   *
   * @return The compiled query.
   *
   * @throw LogicError if the query was already retrieved or this pending query was moved from.
   * @throw The first compilation or link failure, such as a `CUDAError`.
   */
  [[nodiscard]] CompiledQuery get();

 private:
  friend PendingQuery compile_plan_async(PlanNode const& root,
                                         Catalog const& catalog,
                                         std::span<GPUDeviceId const> devices,
                                         JitCompileService& service,
                                         CompileOptions const& options);

  PendingQuery(CompiledQuery query,
               JitCompileService::Handle handle,
               std::vector<GPUDeviceId> devices);

  // Waits until the workers are done with an unretrieved query, ignoring the outcome.
  void wait_quietly() noexcept;

  std::optional<CompiledQuery> query_;  ///< Empty once retrieved or moved from.
  JitCompileService::Handle handle_;
  std::vector<GPUDeviceId> devices_;  ///< GPUs that get() prepares.
};

/**
 * @brief Compiles a plan into a query that can be executed repeatedly, without waiting for the
 * compilation.
 *
 * Compiling generates GPU code for the plan. Nothing about the compiled query depends on the data,
 * so a plan can be compiled before its tables are loaded, and only the registered schema is
 * consulted. Column names are resolved and every column reference is type-checked while lowering,
 * so a malformed plan is rejected up front instead of producing wrong answers during execution.
 *
 * Lowering, which also emits the LLVM IR, runs on the calling thread, so plan errors are thrown
 * here. Compiling and linking then run on `service`, which links the code on the first GPU in
 * `devices`. Plans pending compile at the same time, which keeps more host cores busy than
 * compiling them one after another.
 *
 * @param[in] root    Root of the plan to compile.
 * @param[in] catalog Catalog registering the schemas the plan reads. Its tables do not need to
 *                    hold any data yet.
 * @param[in] devices GPUs the compiled query will run on. They must be nonempty and of one model.
 *                    `PendingQuery::get` prepares the code on each of them.
 * @param[in] service Service that compiles and links the code. Destroying it finishes the
 *                    compilation first, so it may go away before the pending query.
 * @param[in] options Options that change the generated code.
 *
 * @return The pending query. Compilation and link failures are reported by `PendingQuery::get`.
 *
 * @throw LogicError if `devices` is empty, a column name is not part of the table's schema, or a
 *        column reference is out of range or mistyped against the schema it reads.
 * @throw NotImplementedError if the plan uses a node the driver cannot compile yet, or reads a
 *        column whose compression format it cannot handle yet.
 */
[[nodiscard]] PendingQuery compile_plan_async(PlanNode const& root,
                                              Catalog const& catalog,
                                              std::span<GPUDeviceId const> devices,
                                              JitCompileService& service,
                                              CompileOptions const& options = {});

}  // namespace dbcompiler
