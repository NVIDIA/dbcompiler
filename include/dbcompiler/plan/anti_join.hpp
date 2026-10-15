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

#include <dbcompiler/plan/join.hpp>

#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Keeps each left row that has no matching right row.
 *
 * The output schema is exactly the left input schema. `build_strategy` changes only the physical
 * pipeline shape; both strategies implement left anti / NOT EXISTS semantics.
 * With `replicated_build`, the left input must be an immediate broadcast and the strategy must
 * be build-left. Match masks are combined across instances before each globally unmatched left
 * row is emitted once. Empty right input preserves all original left rows.
 */
class AntiJoinNode : public EqualityJoinNode {
 public:
  AntiJoinNode(std::shared_ptr<PlanNode const> left,
               std::shared_ptr<PlanNode const> right,
               std::vector<std::shared_ptr<Expression const>> left_keys,
               std::vector<std::shared_ptr<Expression const>> right_keys,
               std::shared_ptr<Expression const> residual_predicate = nullptr,
               JoinBuildStrategy build_strategy = JoinBuildStrategy::build_right,
               TmaPreloadConfig left_preload    = {},
               TmaPreloadConfig right_preload   = {},
               bool replicated_build            = false)
    : EqualityJoinNode{"AntiJoinNode",
                       std::move(left),
                       std::move(right),
                       std::move(left_keys),
                       std::move(right_keys),
                       std::move(residual_predicate),
                       std::move(left_preload),
                       std::move(right_preload)},
      build_strategy_{build_strategy},
      replicated_build_{replicated_build}
  {
  }

  [[nodiscard]] JoinBuildStrategy build_strategy() const { return build_strategy_; }

  /// Combine replica match masks and emit each globally unmatched left row once.
  [[nodiscard]] bool replicated_build() const { return replicated_build_; }

 private:
  JoinBuildStrategy build_strategy_;
  bool replicated_build_;
};

}  // namespace dbcompiler
