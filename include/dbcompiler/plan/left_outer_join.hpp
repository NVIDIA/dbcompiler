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
#include <optional>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Selects the probe algorithm for an outer join.
 *
 * `distinct_build_keys` requires the equality keys of the resolved physical build side to be
 * unique. It may return incorrect results when that precondition is violated.
 */
enum class OuterJoinStrategy { generic, distinct_build_keys };

/**
 * @brief Emits every matching pair and one NULL-extended row for each unmatched left row.
 *
 * Output columns are the complete logical left schema followed by the complete logical right
 * schema, with the right output columns made nullable. `build_strategy` is an optional physical
 * override and does not change these left outer join semantics. When it is absent, lowering builds
 * the non-preserved right side.
 */
class LeftOuterJoinNode : public EqualityJoinNode {
 public:
  LeftOuterJoinNode(std::shared_ptr<PlanNode const> left,
                    std::shared_ptr<PlanNode const> right,
                    std::vector<std::shared_ptr<Expression const>> left_keys,
                    std::vector<std::shared_ptr<Expression const>> right_keys,
                    std::shared_ptr<Expression const> residual_predicate = nullptr,
                    std::optional<JoinBuildStrategy> build_strategy      = std::nullopt,
                    OuterJoinStrategy strategy     = OuterJoinStrategy::generic,
                    TmaPreloadConfig left_preload  = {},
                    TmaPreloadConfig right_preload = {})
    : EqualityJoinNode{"LeftOuterJoinNode",
                       std::move(left),
                       std::move(right),
                       std::move(left_keys),
                       std::move(right_keys),
                       std::move(residual_predicate),
                       std::move(left_preload),
                       std::move(right_preload)},
      build_strategy_{build_strategy},
      strategy_{strategy}
  {
  }

  [[nodiscard]] std::optional<JoinBuildStrategy> build_strategy() const { return build_strategy_; }

  [[nodiscard]] OuterJoinStrategy strategy() const { return strategy_; }

  /**
   * @brief Resolves an absent physical override to building the non-preserved side.
   */
  [[nodiscard]] JoinBuildStrategy resolved_build_strategy() const
  { return build_strategy_.value_or(JoinBuildStrategy::build_right); }

 private:
  std::optional<JoinBuildStrategy> build_strategy_;
  OuterJoinStrategy strategy_;
};

}  // namespace dbcompiler
