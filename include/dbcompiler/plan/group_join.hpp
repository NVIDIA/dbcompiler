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

#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/outer_join.hpp>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Selects the physical execution strategy for a GroupJoin.
 */
enum class GroupJoinStrategy {
  generic,       ///< Build preserved keys, then update their state from non-preserved rows.
  preaggregate,  ///< Aggregate the non-preserved input before probing with preserved rows.
};

/**
 * @brief Physical settings for carrying out a GroupJoin.
 */
struct GroupJoinTuning {
  GroupJoinStrategy strategy = GroupJoinStrategy::generic;
  /// Hash function used only while preaggregating the non-preserved input.
  AggregationNode::HashFunction preaggregate_hash_function =
    AggregationNode::HashFunction::xxhash32;
  /**
   * @brief Catalog table whose row count bounds the number of preaggregated groups.
   *
   * Empty sizes the packed table from the raw input cardinality. The caller must guarantee that a
   * named table has at least as many rows as the non-preserved input has distinct join keys.
   */
  std::optional<std::string> preaggregate_cardinality_upper_bound_table;
};

/**
 * @brief Counts matching non-preserved rows directly into unique preserved-key groups.
 *
 * This physical plan node combines a preserved outer join with a grouped COUNT. The preserved
 * equality keys must be unique, and `group_keys` must be the same preserved columns as the
 * equality keys in the same order. Every aggregate must be COUNT(*) or COUNT of a bare column from
 * the non-preserved side. COUNT(*) counts actual matching rows, never the synthetic padding of an
 * outer-join rewrite.
 *
 * The output schema is `group_keys` followed by the COUNT results. Every preserved row emits one
 * group; a row with no matching non-preserved tuple contributes zero.
 */
class DistinctBuildKeyGroupJoinNode : public EqualityJoinNode {
 public:
  DistinctBuildKeyGroupJoinNode(std::shared_ptr<PlanNode const> left,
                                std::shared_ptr<PlanNode const> right,
                                std::vector<std::shared_ptr<Expression const>> left_keys,
                                std::vector<std::shared_ptr<Expression const>> right_keys,
                                std::vector<std::shared_ptr<Expression const>> group_keys,
                                std::vector<AggregationNode::Aggregate> aggregates,
                                std::shared_ptr<Expression const> residual_predicate = nullptr,
                                OuterJoinType join_type        = OuterJoinType::left,
                                TmaPreloadConfig left_preload  = {},
                                TmaPreloadConfig right_preload = {},
                                GroupJoinTuning tuning         = {})
    : EqualityJoinNode{"DistinctBuildKeyGroupJoinNode",
                       std::move(left),
                       std::move(right),
                       std::move(left_keys),
                       std::move(right_keys),
                       std::move(residual_predicate),
                       std::move(left_preload),
                       std::move(right_preload)},
      group_keys_{std::move(group_keys)},
      aggregates_{std::move(aggregates)},
      join_type_{join_type},
      tuning_{std::move(tuning)}
  {
    DBCOMPILER_EXPECTS(!group_keys_.empty(),
                       "DistinctBuildKeyGroupJoinNode must have at least one group key");
    DBCOMPILER_EXPECTS(!aggregates_.empty(),
                       "DistinctBuildKeyGroupJoinNode must have at least one aggregate");
    for (std::shared_ptr<Expression const> const& key : group_keys_) {
      DBCOMPILER_EXPECTS(key != nullptr,
                         "DistinctBuildKeyGroupJoinNode group key must not be null");
    }
  }

  [[nodiscard]] std::vector<std::shared_ptr<Expression const>> const& group_keys() const
  { return group_keys_; }

  [[nodiscard]] std::vector<AggregationNode::Aggregate> const& aggregates() const
  { return aggregates_; }

  [[nodiscard]] OuterJoinType join_type() const { return join_type_; }

  [[nodiscard]] GroupJoinStrategy strategy() const { return tuning_.strategy; }

  [[nodiscard]] GroupJoinTuning const& tuning() const { return tuning_; }

 private:
  std::vector<std::shared_ptr<Expression const>> group_keys_;
  std::vector<AggregationNode::Aggregate> aggregates_;
  OuterJoinType join_type_;
  GroupJoinTuning tuning_;
};

}  // namespace dbcompiler
