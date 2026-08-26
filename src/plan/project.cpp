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

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/project.hpp>

#include <algorithm>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

namespace dbcompiler {

ProjectNode::ProjectNode(std::shared_ptr<PlanNode const> input,
                         std::vector<SizeType> column_indices)
  : ProjectNode{std::move(input), to_projections(std::move(column_indices))}
{
}

ProjectNode::ProjectNode(std::shared_ptr<PlanNode const> input,
                         std::initializer_list<SizeType> column_indices)
  : ProjectNode{std::move(input), std::vector<SizeType>{column_indices}}
{
}

ProjectNode::ProjectNode(std::shared_ptr<PlanNode const> input,
                         std::vector<Projection> projections,
                         TmaPreloadConfig preload)
  : input_{std::move(input)}, projections_{std::move(projections)}, preload_{std::move(preload)}
{
  DBCOMPILER_EXPECTS(input_ != nullptr, "ProjectNode input must not be null");
  DBCOMPILER_EXPECTS(!projections_.empty(), "ProjectNode must produce at least one column");
  std::vector<SizeType> selected_indices;
  for (Projection const& projection : projections_) {
    if (SizeType const* column_idx = std::get_if<SizeType>(&projection)) {
      DBCOMPILER_EXPECTS(std::find(selected_indices.begin(), selected_indices.end(), *column_idx) ==
                           selected_indices.end(),
                         "ProjectNode input column positions must be unique");
      selected_indices.push_back(*column_idx);
    } else {
      DBCOMPILER_EXPECTS(std::get<std::shared_ptr<Expression const>>(projection) != nullptr,
                         "ProjectNode expressions must not be null");
    }
  }
}

PlanNode const& ProjectNode::input() const { return *input_; }

std::vector<ProjectNode::Projection> const& ProjectNode::projections() const
{ return projections_; }

TmaPreloadConfig const& ProjectNode::preload() const { return preload_; }

bool ProjectNode::is_index_only() const
{
  return std::all_of(projections_.begin(), projections_.end(), [](Projection const& projection) {
    return std::holds_alternative<SizeType>(projection);
  });
}

std::vector<ProjectNode::Projection> ProjectNode::to_projections(
  std::vector<SizeType> column_indices)
{
  std::vector<Projection> projections;
  projections.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    projections.emplace_back(column_idx);
  }
  return projections;
}

}  // namespace dbcompiler
