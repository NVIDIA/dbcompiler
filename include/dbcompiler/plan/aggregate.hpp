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

#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Aggregate plan node with an optional fused filter predicate.
 */
class AggregationNode : public PlanNode {
 public:
  enum class AggregateFunction {
    SUM,
    COUNT,  ///< COUNT(*): counts rows in the group; its `Aggregate::expression_` is ignored.
    AVG,
    MIN,
    MAX,
  };

  struct Aggregate {
    std::shared_ptr<Expression const> expression_;
    AggregateFunction function_;
  };

  /**
   * @brief Constructs an aggregate node with an optional filter predicate.
   *
   * @param[in] input           Input plan node.
   * @param[in] predicate       Row-filter expression of BOOL type, or `nullptr` for an
   *                            unfiltered aggregate.
   * @param[in] aggregates      Aggregate descriptors.
   * @param[in] key_expressions Group-by key expressions. Empty for a non-grouping aggregate.
   */
  AggregationNode(std::shared_ptr<PlanNode const> input,
                  std::shared_ptr<Expression const> predicate,
                  std::vector<Aggregate> aggregates,
                  std::vector<std::shared_ptr<Expression const>> key_expressions = {})
    : input_{std::move(input)},
      predicate_{std::move(predicate)},
      aggregates_{std::move(aggregates)},
      key_expressions_{std::move(key_expressions)}
  { DBCOMPILER_EXPECTS(input_ != nullptr, "AggregationNode input must not be null"); }

  [[nodiscard]] PlanNode const& input() const { return *input_; }

  /// Filter predicate, or `nullptr` when the aggregate is unfiltered.
  [[nodiscard]] Expression const* predicate() const { return predicate_.get(); }

  [[nodiscard]] std::vector<Aggregate> const& aggregates() const { return aggregates_; }

  [[nodiscard]] std::vector<std::shared_ptr<Expression const>> const& key_expressions() const
  { return key_expressions_; }

 private:
  std::shared_ptr<PlanNode const> input_;
  std::shared_ptr<Expression const> predicate_;
  std::vector<Aggregate> aggregates_;
  std::vector<std::shared_ptr<Expression const>> key_expressions_;
};

}  // namespace dbcompiler
