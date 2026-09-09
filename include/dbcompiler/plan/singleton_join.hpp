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
#include <utility>

namespace dbcompiler {

/**
 * @brief Keeps each left row for which a predicate holds against the single right row.
 *
 * This is the join shape of a comparison against an uncorrelated scalar subquery. The right input
 * stands for that scalar. It must produce exactly one row, and the plan author must guarantee this.
 * Execution fails with `LogicError` if the right input produces any other row count.
 *
 * The output schema is exactly the left input schema. The predicate reads both inputs through
 * side-scoped column references, like a join residual, and every right-side reference reads the
 * one right row. There are no equality keys and no hash table: the right row is evaluated as a set
 * of constants against every left row.
 */
class SingletonJoinNode : public PlanNode {
 public:
  /**
   * @brief Constructs a singleton join.
   *
   * @param[in] left         Input whose rows are kept or dropped.
   * @param[in] right        Input that produces the single row the predicate compares against.
   * @param[in] predicate    BOOL expression over side-scoped references to both inputs.
   * @param[in] left_preload Left-input columns to stage in shared memory while probing.
   *
   * @throw LogicError if an input or the predicate is null, or the predicate is not BOOL.
   */
  SingletonJoinNode(std::shared_ptr<PlanNode const> left,
                    std::shared_ptr<PlanNode const> right,
                    std::shared_ptr<Expression const> predicate,
                    TmaPreloadConfig left_preload = {})
    : left_{std::move(left)},
      right_{std::move(right)},
      predicate_{std::move(predicate)},
      left_preload_{std::move(left_preload)}
  {
    DBCOMPILER_EXPECTS(left_ != nullptr, "SingletonJoinNode left input must not be null");
    DBCOMPILER_EXPECTS(right_ != nullptr, "SingletonJoinNode right input must not be null");
    DBCOMPILER_EXPECTS(predicate_ != nullptr, "SingletonJoinNode predicate must not be null");
    DBCOMPILER_EXPECTS(predicate_->type().type_id() == DataType::BOOL,
                       "SingletonJoinNode predicate must have BOOL type");
  }

  [[nodiscard]] PlanNode const& left() const { return *left_; }

  [[nodiscard]] PlanNode const& right() const { return *right_; }

  [[nodiscard]] Expression const& predicate() const { return *predicate_; }

  /// Left-input TMA config.
  [[nodiscard]] TmaPreloadConfig const& left_preload() const { return left_preload_; }

 private:
  std::shared_ptr<PlanNode const> left_;
  std::shared_ptr<PlanNode const> right_;
  std::shared_ptr<Expression const> predicate_;
  TmaPreloadConfig left_preload_;
};

}  // namespace dbcompiler
