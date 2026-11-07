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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/runtime/scan_work_queue.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/fingerprint.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace dbcompiler {

class Catalog;
namespace io {
class IOCache;
}

using PipelineId = SizeType;

/// Identifies operator state without coupling logical identity to GPU placement.
struct PipelineEndpointId {
  PipelineId pipeline;
  SizeType instance;
};

struct ReadyPipelineEndpoint {
  PipelineId pipeline;
  Operator* operator_instance;
};

class StageCompletion;
class ExchangeBackend;

/**
 * @brief Everything an operator needs from the run it is being built for.
 *
 * Grouped into one struct so that a new per-run input -- a later pipeline's reference to an
 * earlier one's build operator, for instance -- is added in one place rather than in every
 * blueprint's signature.
 */
struct RunContext {
  /// Catalog the run reads; must outlive the operators built from it.
  Catalog const* catalog;
  /// Pinned host resource for file-backed scans; empty when the run has no staging resource.
  std::optional<rmm::host_device_async_resource_ref> staging_mr;
  /**
   * @brief Declared dependency endpoints ready for this instance.
   *
   * A parallel producer selects this instance index. A singleton producer selects instance 0.
   *
   * A later pipeline may refer to a typed endpoint such as a join build or probe, while a generic
   * continuation source narrows its endpoint to `ResultSink`. A blueprint that consults an earlier
   * endpoint must declare the corresponding execution dependency so the endpoint remains alive
   * while the constructed operator uses it.
   */
  std::span<ReadyPipelineEndpoint const> pipeline_endpoints;
  [[nodiscard]] Operator& get_pipeline_endpoint(PipelineId pipeline) const
  {
    auto const found = std::find_if(
      pipeline_endpoints.begin(),
      pipeline_endpoints.end(),
      [pipeline](ReadyPipelineEndpoint const& endpoint) { return endpoint.pipeline == pipeline; });
    DBCOMPILER_EXPECTS(found != pipeline_endpoints.end(),
                       "RunContext: undeclared or unavailable pipeline dependency");
    return *found->operator_instance;
  }
  /// Stream for construction-time device work, such as initializing an operator's global state.
  /// execute() receives its stream separately from the pipeline driver.
  cuda::stream_ref stream;
  /// Memory resource for device allocations the operator makes at construction.
  rmm::device_async_resource_ref mr;
  /// Optional device-memory input cache. It must be bound to `mr`.
  DeviceInputCache* input_cache;
  /// Cache pins keeping buffers referenced by retained endpoint storage alive.
  CachedColumnPinSet* escaping_cache_pins;
  /// Local work for this source, owned by the query run.
  ScanWork const* scan_work = nullptr;
  io::IOCache* io_cache     = nullptr;
  PipelineEndpointId endpoint{0, 0};
  SizeType num_instances       = 1;
  SizeType num_hash_partitions = 1;
  /// Barrier of this stage, which runs deferred delivery work after the producers complete.
  StageCompletion* stage_completion = nullptr;
  ExchangeBackend* exchange_backend = nullptr;
};

/// How long an operator may retain an input column's buffers.
enum class InputRetention { none, until_finalize };

/**
 * @brief How to build one operator, described once and reused by every run.
 *
 * Operators are cheap to create but the code they run is not, so the two are separated: a
 * blueprint holds the compiled code and the settings the operator was compiled with, and hands out
 * a new operator whenever a run needs one.
 *
 * Blueprints never change once compilation finishes, so runs may build from them concurrently.
 */
class OperatorBlueprint {
 public:
  virtual ~OperatorBlueprint() = default;

  OperatorBlueprint(OperatorBlueprint const&)            = delete;
  OperatorBlueprint& operator=(OperatorBlueprint const&) = delete;

  /**
   * @brief Returns the code this operator needs compiled, so a query can compile it all at once.
   *
   * Null for operators that run no generated code, such as a table scan. An operator never needs
   * more than one of these: a container already holds every kernel the operator runs, and those
   * are compiled together within it.
   */
  [[nodiscard]] virtual CodeContainer* code_container() { return nullptr; }

  /**
   * @brief Whether an operator built from this blueprint must end its pipeline.
   *
   * A pipeline sink consumes the complete upstream stream and must be the pipeline's final
   * operator. After execution, the runtime retains the sink as the pipeline endpoint so later
   * pipelines can access its table result or operator-specific state.
   */
  [[nodiscard]] virtual bool is_pipeline_sink() const { return false; }

  /**
   * @brief Whether the completed sink supports transferring ownership of a table result.
   *
   * A result sink must also be a pipeline sink and implement `ResultSink`. Lowering may consume its
   * result to start a continuation pipeline, and the final pipeline must end with one so query
   * execution can return its result.
   */
  [[nodiscard]] virtual bool is_result_sink() const { return false; }

  /**
   * @brief Whether the completed sink supports borrowing table views without consuming its result.
   *
   * A borrowable result sink must also be a pipeline sink and implement `BorrowableResultSink`.
   * Lowering uses it as the source of reusable continuation pipelines. The sink must remain alive
   * until every pipeline consuming one of its views has finished.
   */
  [[nodiscard]] virtual bool is_borrowable_result_sink() const { return false; }

  /**
   * @brief Lists earlier pipelines whose endpoints or storage this operator may access.
   *
   * Include every earlier endpoint used while constructing, executing, or finalizing the operator,
   * as well as every earlier endpoint that owns input buffers the operator reads. Lowering supplies
   * input-storage owners from per-column provenance. The physical pipeline builder validates that
   * each ID refers to a completed earlier pipeline and keeps the dependency until the containing
   * pipeline finishes.
   *
   * @return Pipeline IDs required through completion of the containing pipeline.
   */
  [[nodiscard]] virtual std::vector<PipelineId> execution_dependencies() const { return {}; }

  /**
   * @brief Lists earlier pipelines whose output this operator reads only through an exchange input.
   *
   * In a run across several ranks, this operator's instances on other ranks may read a producer's
   * chunks until the barrier that ends this operator's stage. A producer listed here therefore
   * stays alive until that barrier, whereas an execution dependency alone would free it as soon as
   * this rank's consumers finish.
   *
   * An exchange input reads chunks from every instance of the producer, so it may cross ranks
   * whatever the widths of the two pipelines. An endpoint dependency binds each instance of this
   * operator to the producer's instance with the same index, or to instance 0 of a single pipeline.
   * A multi-node run rejects any dependency between pipelines of different widths unless it is
   * listed here. List a producer here only if the operator never touches its endpoint, and list it
   * in execution_dependencies() as well.
   */
  [[nodiscard]] virtual std::vector<PipelineId> exchange_dependencies() const { return {}; }

  /**
   * @brief Adds to `fingerprint` everything that decides what this operator computes.
   *
   * Every rank of a cluster lowers the plan itself, and the ranks compare a fingerprint of the
   * result before running it, so two ranks with different plans fail instead of mixing results.
   * The fingerprint already covers each operator's type and generated code. A blueprint adds
   * everything else that two plans of the same shape could disagree on, such as a scan's table
   * and columns, a sort's keys, or which earlier pipeline a probe reads.
   */
  virtual void add_to_fingerprint(Fingerprint& fingerprint) const = 0;

  /**
   * @brief Returns how long this operator may retain one input column's buffers.
   *
   * The conservative default is `until_finalize`; stateless operators override it with `none`.
   */
  [[nodiscard]] virtual InputRetention input_retention(SizeType /*input_column_idx*/) const
  { return InputRetention::until_finalize; }

  /**
   * @brief Builds a fresh operator for one run.
   *
   * @param[in] context Inputs specific to this run; must outlive the returned operator.
   */
  [[nodiscard]] virtual std::unique_ptr<Operator> make_operator(
    RunContext const& context) const = 0;

 protected:
  OperatorBlueprint() = default;
};

enum class PipelineWidth { single, parallel };

/**
 * @brief One immutable chain of operators, instantiated according to its run width.
 */
struct Pipeline {
  std::vector<std::unique_ptr<OperatorBlueprint>> operators;
  /**
   * @brief Earlier pipelines whose endpoint or storage may be accessed before this one completes.
   *
   * The physical builder stores the deduplicated union of the operators'
   * `execution_dependencies()` declarations here.
   */
  std::vector<PipelineId> execution_dependencies;
  /**
   * @brief Earlier pipelines owning storage retained by this pipeline's completed endpoint.
   *
   * These dependencies remain after pipeline completion and end when the endpoint is destroyed.
   */
  std::vector<PipelineId> retained_provenance_dependencies;
  /// Symbolic scope only. The runtime resolves parallel width from the run configuration.
  PipelineWidth width = PipelineWidth::single;
  /// Whether the immediately preceding pipeline needs a completed stage before this starts.
  bool requires_global_barrier_before = false;
};

/// Ordered local pipelines followed by one cross-instance completion barrier.
struct Stage {
  std::vector<PipelineId> pipelines;
};

}  // namespace dbcompiler
