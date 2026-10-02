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

#include <algorithm>
#include <span>
#include <vector>

namespace dbcompiler {

/// Groups ordered local pipelines between cross-instance synchronization boundaries.
inline std::vector<Stage> make_stages(std::span<Pipeline const> pipelines)
{
  std::vector<Stage> stages;
  std::vector<SizeType> pipeline_stages(pipelines.size());
  for (PipelineId pipeline_id = 0; pipeline_id < pipelines.size(); ++pipeline_id) {
    SizeType stage_id = 0;
    if (pipelines[pipeline_id].requires_global_barrier_before) {
      DBCOMPILER_EXPECTS(pipeline_id > 0,
                         "The first pipeline cannot require a preceding stage barrier");
      PipelineId const barrier_producer = pipeline_id - 1;
      DBCOMPILER_EXPECTS(
        std::find(pipelines[pipeline_id].execution_dependencies.begin(),
                  pipelines[pipeline_id].execution_dependencies.end(),
                  barrier_producer) != pipelines[pipeline_id].execution_dependencies.end(),
        "A global barrier pipeline must depend on the immediately preceding pipeline");
      stage_id = pipeline_stages[pipeline_id - 1] + 1;
    }
    auto apply_dependency_constraints = [&](std::span<PipelineId const> dependencies) {
      for (PipelineId producer : dependencies) {
        DBCOMPILER_EXPECTS(producer < pipeline_id,
                           "Stage dependency must name an earlier pipeline");
        // Matching-width instances may run their dependent pipelines locally in the same stage.
        // Different widths cannot pair corresponding instances, so they need a completed stage.
        bool const needs_barrier = pipelines[producer].width != pipelines[pipeline_id].width;
        stage_id =
          std::max(stage_id, pipeline_stages[producer] + static_cast<SizeType>(needs_barrier));
      }
    };
    apply_dependency_constraints(pipelines[pipeline_id].execution_dependencies);
    apply_dependency_constraints(pipelines[pipeline_id].retained_provenance_dependencies);
    if (stages.size() <= stage_id) { stages.resize(stage_id + 1); }
    pipeline_stages[pipeline_id] = stage_id;
    stages[stage_id].pipelines.push_back(pipeline_id);
  }
  return stages;
}

}  // namespace dbcompiler
