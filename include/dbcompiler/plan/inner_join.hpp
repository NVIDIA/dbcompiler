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
 * @brief Emits every matching left-right row pair from an equality join.
 *
 * Output columns are the complete left schema followed by the complete right schema. The generic
 * strategy preserves duplicate matches. The distinct-right-keys strategy is faster when the
 * caller can guarantee that the right equality keys are unique. The optional residual predicate
 * may use side-scoped references to read either input.
 */
class InnerJoinNode : public EqualityJoinNode {
 public:
  InnerJoinNode(std::shared_ptr<PlanNode const> left,
                std::shared_ptr<PlanNode const> right,
                std::vector<std::shared_ptr<Expression const>> left_keys,
                std::vector<std::shared_ptr<Expression const>> right_keys,
                std::shared_ptr<Expression const> residual_predicate = nullptr,
                InnerJoinStrategy strategy                           = InnerJoinStrategy::generic,
                TmaPreloadConfig left_preload                        = {})
    : EqualityJoinNode{"InnerJoinNode",
                       std::move(left),
                       std::move(right),
                       std::move(left_keys),
                       std::move(right_keys),
                       std::move(residual_predicate),
                       std::move(left_preload)},
      strategy_{strategy}
  {
  }

  [[nodiscard]] InnerJoinStrategy strategy() const { return strategy_; }

 private:
  InnerJoinStrategy strategy_;
};

}  // namespace dbcompiler
