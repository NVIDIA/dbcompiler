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

/// Groups independent pipelines into dependency layers without embedding a GPU or parallel width.
inline std::vector<Stage> make_stages(std::span<Pipeline const> pipelines)
{
  std::vector<Stage> stages;
  std::vector<SizeType> pipeline_stages(pipelines.size());
  for (PipelineId pipeline_id = 0; pipeline_id < pipelines.size(); ++pipeline_id) {
    SizeType stage_id     = 0;
    auto add_dependencies = [&](std::span<PipelineId const> dependencies) {
      for (PipelineId producer : dependencies) {
        DBCOMPILER_EXPECTS(producer < pipeline_id,
                           "Stage dependency must name an earlier pipeline");
        stage_id = std::max(stage_id, pipeline_stages[producer] + 1);
      }
    };
    add_dependencies(pipelines[pipeline_id].execution_dependencies);
    add_dependencies(pipelines[pipeline_id].retained_provenance_dependencies);
    if (stages.size() <= stage_id) { stages.resize(stage_id + 1); }
    pipeline_stages[pipeline_id] = stage_id;
    stages[stage_id].pipelines.push_back(pipeline_id);
  }
  return stages;
}

}  // namespace dbcompiler
