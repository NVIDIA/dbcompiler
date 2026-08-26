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
#include <dbcompiler/plan/base.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/tma_preload.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Selects which logical input is buffered into the hash table for semi and anti joins.
 *
 * This is a physical tuning choice only; both strategies produce the same logical result.
 */
enum class JoinBuildStrategy { build_left, build_right };

/**
 * @brief Selects the inner-join probe implementation.
 *
 * Inner join always builds the hash table from the right input and probes it with rows from the
 * left input. `distinct_right_keys` is valid only when the right equality keys are unique. It can
 * emit at most one pair per left row. `generic` preserves all matching pairs and makes no
 * uniqueness assumption.
 */
enum class InnerJoinStrategy { generic, distinct_right_keys };

/**
 * @brief Shared immutable inputs of equality semi, anti, and inner joins.
 *
 * A match requires equality of every paired key expression and, when present, a true residual
 * predicate. Every residual column reference explicitly selects the left or right input.
 */
class EqualityJoinNode : public PlanNode {
 public:
  [[nodiscard]] PlanNode const& left() const { return *left_; }

  [[nodiscard]] PlanNode const& right() const { return *right_; }

  [[nodiscard]] std::vector<std::shared_ptr<Expression const>> const& left_keys() const
  { return left_keys_; }

  [[nodiscard]] std::vector<std::shared_ptr<Expression const>> const& right_keys() const
  { return right_keys_; }

  [[nodiscard]] Expression const* residual_predicate() const { return residual_predicate_.get(); }

  /// Left-input TMA config, supported when the join builds from the right.
  [[nodiscard]] TmaPreloadConfig const& left_preload() const { return left_preload_; }

  /// Right-input TMA config, supported when the join builds from the left.
  [[nodiscard]] TmaPreloadConfig const& right_preload() const { return right_preload_; }

 protected:
  EqualityJoinNode(std::string_view node_name,
                   std::shared_ptr<PlanNode const> left,
                   std::shared_ptr<PlanNode const> right,
                   std::vector<std::shared_ptr<Expression const>> left_keys,
                   std::vector<std::shared_ptr<Expression const>> right_keys,
                   std::shared_ptr<Expression const> residual_predicate,
                   TmaPreloadConfig left_preload  = {},
                   TmaPreloadConfig right_preload = {})
    : left_{std::move(left)},
      right_{std::move(right)},
      left_keys_{std::move(left_keys)},
      right_keys_{std::move(right_keys)},
      residual_predicate_{std::move(residual_predicate)},
      left_preload_{std::move(left_preload)},
      right_preload_{std::move(right_preload)}
  {
    std::string const prefix{node_name};
    if (left_ == nullptr) { throw LogicError{prefix + " left input must not be null"}; }
    if (right_ == nullptr) { throw LogicError{prefix + " right input must not be null"}; }
    if (left_keys_.empty()) { throw LogicError{prefix + " must have at least one key"}; }
    if (left_keys_.size() != right_keys_.size()) {
      throw LogicError{prefix + " left and right key counts must match"};
    }
    for (std::shared_ptr<Expression const> const& key : left_keys_) {
      if (key == nullptr) { throw LogicError{prefix + " left key must not be null"}; }
    }
    for (std::shared_ptr<Expression const> const& key : right_keys_) {
      if (key == nullptr) { throw LogicError{prefix + " right key must not be null"}; }
    }
    if (residual_predicate_ != nullptr && residual_predicate_->type().type_id() != DataType::BOOL) {
      throw LogicError{prefix + " residual predicate must have BOOL type"};
    }
  }

 private:
  std::shared_ptr<PlanNode const> left_;
  std::shared_ptr<PlanNode const> right_;
  std::vector<std::shared_ptr<Expression const>> left_keys_;
  std::vector<std::shared_ptr<Expression const>> right_keys_;
  std::shared_ptr<Expression const> residual_predicate_;
  TmaPreloadConfig left_preload_;
  TmaPreloadConfig right_preload_;
};

}  // namespace dbcompiler
