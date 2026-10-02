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

#include "operator_blueprint.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/types.hpp>

#include <limits>
#include <span>
#include <vector>

namespace dbcompiler {

/**
 * @brief Counts the dependencies that keep pipeline endpoints alive during one execution.
 *
 * A logical pipeline can have several concrete instances. One count conservatively protects the
 * entire endpoint group. Completion means every instance and its worker-stream work finished.
 * Endpoint destruction means every instance has been destroyed. A later stage's dependency keeps
 * an exchange publication alive through deferred delivery.
 *
 * Each compiled `Pipeline` lists earlier pipelines required until its own completion and earlier
 * pipelines whose storage its completed endpoint retains. For every dependency from pipeline Q to
 * pipeline P, the tracker increments the corresponding incoming count on P. Completing Q releases
 * its execution dependencies; destroying Q's endpoint releases its retained provenance
 * dependencies.
 *
 * A completed endpoint may be destroyed when both incoming counts reach zero. Tracking the
 * execution count separately also identifies when an endpoint can discard resources that retained
 * table views do not need while preserving their underlying storage.
 *
 * Pipeline IDs are stable topological indices into `pipelines`, so every dependency must refer to a
 * smaller ID. Independent pipelines need not execute in ID order. This class neither owns nor
 * releases operators; the caller performs the lifecycle actions and reports their completion here.
 * It must also account for reasons outside the compiled graph, such as a final result awaiting
 * extraction. Lifecycle methods are not thread-safe and are intended to run on the serialized
 * query coordinator path.
 */
class PipelineLifetimeTracker {
 public:
  /**
   * @brief Builds the incoming dependency counts for one execution of `pipelines`.
   *
   * Each entry in an execution dependency list increments the named pipeline's execution count;
   * each retained provenance entry increments its retained count. The pipeline span and all
   * dependency lists must outlive the tracker and must not be modified while it is in use.
   *
   * @param[in] pipelines Compiled pipelines in stable topological order.
   *
   * @throw LogicError if a dependency does not refer to an earlier pipeline or either dependency
   *        count overflows.
   */
  explicit PipelineLifetimeTracker(std::span<Pipeline const> pipelines)
    : pipelines_{pipelines},
      remaining_execution_claims_(pipelines.size(), 0),
      remaining_retained_claims_(pipelines.size(), 0),
      completion_released_(pipelines.size(), false),
      retained_released_(pipelines.size(), false)
  {
    for (PipelineId pipeline_id = 0; pipeline_id < pipelines_.size(); ++pipeline_id) {
      Pipeline const& pipeline = pipelines_[pipeline_id];
      add_references(pipeline_id, pipeline.execution_dependencies, remaining_execution_claims_);
      add_references(
        pipeline_id, pipeline.retained_provenance_dependencies, remaining_retained_claims_);
    }
  }

  /**
   * @brief Records pipeline completion and releases its execution dependencies.
   *
   * Call exactly once after all instances drain, finalize, and complete their worker-stream work.
   * This marks the pipeline's own endpoint as completed and decrements the execution counts of
   * the earlier pipelines it depended on. Its retained provenance dependencies remain active
   * until `release_retained_dependencies()` records destruction of this pipeline's endpoint.
   *
   * No operator is destroyed by this call. The update may make this pipeline or one of its earlier
   * dependencies eligible for full or partial release.
   *
   * @param[in] pipeline_id Pipeline that has completed.
   *
   * @throw LogicError if `pipeline_id` is invalid or its completion dependencies were already
   *        released.
   */
  void release_completion_dependencies(PipelineId pipeline_id)
  {
    validate_pipeline_id(pipeline_id);
    DBCOMPILER_EXPECTS(!completion_released_[pipeline_id],
                       "pipeline lifetime: completion dependencies already released");
    completion_released_[pipeline_id] = true;
    release_references(pipelines_[pipeline_id].execution_dependencies, remaining_execution_claims_);
  }

  /**
   * @brief Records endpoint destruction and releases its retained provenance dependencies.
   *
   * After `can_release(pipeline_id)` returns true, destroy the endpoint and call this exactly once.
   * The method decrements retained counts on the earlier storage owners and records that this
   * endpoint no longer exists. It is required even when the pipeline has no retained provenance so
   * subsequent `can_release()` calls do not report the endpoint again.
   *
   * @param[in] pipeline_id Pipeline whose endpoint residue was destroyed.
   *
   * @throw LogicError if `pipeline_id` is invalid, the pipeline has not completed, or its retained
   *        dependencies were already released.
   */
  void release_retained_dependencies(PipelineId pipeline_id)
  {
    validate_pipeline_id(pipeline_id);
    DBCOMPILER_EXPECTS(completion_released_[pipeline_id],
                       "pipeline lifetime: cannot destroy a pipeline before it completes");
    DBCOMPILER_EXPECTS(!retained_released_[pipeline_id],
                       "pipeline lifetime: retained dependencies already released");
    retained_released_[pipeline_id] = true;
    release_references(pipelines_[pipeline_id].retained_provenance_dependencies,
                       remaining_retained_claims_);
  }

  /**
   * @brief Reports whether the compiled dependency graph permits endpoint destruction.
   *
   * The result is true only after the pipeline completes, before its endpoint is reported
   * destroyed, and when both incoming dependency counts are zero. It does not account for external
   * ownership, such as the final endpoint whose result has not yet been extracted.
   *
   * @param[in] pipeline_id Pipeline to query.
   * @return `true` if the caller may destroy the endpoint residue and then call
   *         `release_retained_dependencies()`; otherwise `false`.
   *
   * @throw LogicError if `pipeline_id` is invalid.
   */
  [[nodiscard]] bool can_release(PipelineId pipeline_id) const
  {
    validate_pipeline_id(pipeline_id);
    return completion_released_[pipeline_id] && !retained_released_[pipeline_id] &&
           remaining_execution_claims_[pipeline_id] == 0 &&
           remaining_retained_claims_[pipeline_id] == 0;
  }

  /**
   * @brief Reports whether an endpoint has no remaining execution dependencies.
   *
   * The result is true after the pipeline completes, while its endpoint still exists, and when its
   * incoming execution count is zero. Retained provenance is deliberately ignored, allowing the
   * caller to discard state that retained table views do not use. If the retained count is also
   * zero, `can_release()` is true and destroying the endpoint supersedes partial release.
   *
   * This query does not record that partial release occurred and may continue returning true. The
   * caller is responsible for invoking a one-shot cleanup hook at most once.
   *
   * @param[in] pipeline_id Pipeline to query.
   * @return `true` if the caller may release the residue's execution-only state.
   *
   * @throw LogicError if `pipeline_id` is invalid.
   */
  [[nodiscard]] bool can_release_execution_state(PipelineId pipeline_id) const
  {
    validate_pipeline_id(pipeline_id);
    return completion_released_[pipeline_id] && !retained_released_[pipeline_id] &&
           remaining_execution_claims_[pipeline_id] == 0;
  }

  /**
   * @brief Returns the total number of incoming dependencies on an endpoint.
   *
   * This is the sum of the execution and retained provenance counts. It excludes external reasons
   * for keeping the endpoint alive. A zero count alone is insufficient for release: the pipeline
   * must also be complete and the endpoint must not already have been reported destroyed.
   *
   * @param[in] pipeline_id Pipeline whose incoming dependencies should be counted.
   * @return Number of unreleased dependencies from later pipelines.
   *
   * @throw LogicError if `pipeline_id` is invalid.
   */
  [[nodiscard]] SizeType remaining_references(PipelineId pipeline_id) const
  {
    validate_pipeline_id(pipeline_id);
    return remaining_execution_claims_[pipeline_id] + remaining_retained_claims_[pipeline_id];
  }

 private:
  void validate_pipeline_id(PipelineId pipeline_id) const
  { DBCOMPILER_EXPECTS(pipeline_id < pipelines_.size(), "pipeline lifetime: invalid pipeline ID"); }

  void add_references(PipelineId dependent_pipeline_id,
                      std::vector<PipelineId> const& dependencies,
                      std::vector<SizeType>& remaining_claims)
  {
    for (PipelineId const dependency : dependencies) {
      DBCOMPILER_EXPECTS(dependency < dependent_pipeline_id,
                         "pipeline lifetime: dependencies must refer to earlier pipelines");
      DBCOMPILER_EXPECTS(remaining_claims[dependency] < std::numeric_limits<SizeType>::max(),
                         "pipeline lifetime: dependency count overflow");
      ++remaining_claims[dependency];
    }
  }

  void release_references(std::vector<PipelineId> const& dependencies,
                          std::vector<SizeType>& remaining_claims)
  {
    for (PipelineId const dependency : dependencies) {
      DBCOMPILER_EXPECTS(remaining_claims[dependency] > 0,
                         "pipeline lifetime: dependency count underflow");
      --remaining_claims[dependency];
    }
  }

  std::span<Pipeline const> pipelines_;
  std::vector<SizeType> remaining_execution_claims_;
  std::vector<SizeType> remaining_retained_claims_;
  std::vector<bool> completion_released_;
  std::vector<bool> retained_released_;
};

}  // namespace dbcompiler
