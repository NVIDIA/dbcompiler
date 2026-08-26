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
               TmaPreloadConfig right_preload   = {})
    : EqualityJoinNode{"AntiJoinNode",
                       std::move(left),
                       std::move(right),
                       std::move(left_keys),
                       std::move(right_keys),
                       std::move(residual_predicate),
                       std::move(left_preload),
                       std::move(right_preload)},
      build_strategy_{build_strategy}
  {
  }

  [[nodiscard]] JoinBuildStrategy build_strategy() const { return build_strategy_; }

 private:
  JoinBuildStrategy build_strategy_;
};

}  // namespace dbcompiler
