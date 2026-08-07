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
#include <dbcompiler/types.hpp>

#include <memory>
#include <optional>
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
   * @brief How a grouped aggregation turns input chunks into final groups.
   *
   * Input arrives one chunk at a time, so grouping is normally split in two: a local phase groups
   * each chunk on its own, and a global phase merges those partial results into the final groups.
   * What varies between these strategies is how much work the local phase does, trading redundant
   * aggregation against the number of rows the global phase has to merge. All three compute the
   * same answer.
   *
   * Non-grouped aggregation has no groups to build and lowers to a single reduce operator, so this
   * setting does not apply to it.
   */
  enum class GroupbyStrategy {
    /// Local phase with the shared-memory preaggregation fast path, then a global merge. Suits a
    /// low group count, where most rows collapse into a block-local table before ever reaching
    /// global memory.
    local_preagg_then_global,
    /// Local phase without preaggregation, then a global merge. Each chunk is grouped directly in
    /// a global-memory hash table, skipping preaggregation's setup and shared-memory budget when
    /// its table would overflow anyway.
    local_then_global,
    /// No local phase: raw chunks accumulate straight into one device-wide hash table. Suits a
    /// high group count, where a local phase emits close to one row per input row and so buys
    /// little for the hash build and materialization it costs. In exchange, every raw chunk stays
    /// resident until the merge so it could have higher memory pressure.
    global_only,
  };

  /**
   * @brief Physical settings for carrying out this aggregation.
   *
   * These choose between implementations that all produce the same result, so a plan stays correct
   * whichever way they are set -- with the one exception called out on `use_dict_preagg`.
   */
  struct Tuning {
    GroupbyStrategy strategy = GroupbyStrategy::local_preagg_then_global;
    /**
     * @brief Preaggregate on dictionary codes rather than on key values.
     *
     * Valid only when every group-by key column is dictionary-encoded: the fast path reads each
     * key column's position list as dictionary codes, so enabling it for a plain key silently
     * yields wrong results instead of failing. `compile_plan` therefore refuses any plan it cannot
     * show satisfies this. Requires `local_preagg_then_global`.
     */
    bool use_dict_preagg = false;
  };

  /**
   * @brief Constructs an aggregate node with an optional filter predicate.
   *
   * @param[in] input           Input plan node.
   * @param[in] predicate       Row-filter expression of BOOL type, or `nullptr` for an
   *                            unfiltered aggregate.
   * @param[in] aggregates      Aggregate descriptors.
   * @param[in] key_expressions Group-by key expressions. Empty for a non-grouping aggregate.
   * @param[in] tuning          How to carry the aggregation out; see `Tuning`. Ignored when
   *                            `key_expressions` is empty.
   */
  AggregationNode(std::shared_ptr<PlanNode const> input,
                  std::shared_ptr<Expression const> predicate,
                  std::vector<Aggregate> aggregates,
                  std::vector<std::shared_ptr<Expression const>> key_expressions,
                  Tuning tuning)
    : input_{std::move(input)},
      predicate_{std::move(predicate)},
      aggregates_{std::move(aggregates)},
      key_expressions_{std::move(key_expressions)},
      tuning_{tuning}
  { DBCOMPILER_EXPECTS(input_ != nullptr, "AggregationNode input must not be null"); }

  [[nodiscard]] PlanNode const& input() const { return *input_; }

  /// Filter predicate, or `nullptr` when the aggregate is unfiltered.
  [[nodiscard]] Expression const* predicate() const { return predicate_.get(); }

  [[nodiscard]] std::vector<Aggregate> const& aggregates() const { return aggregates_; }

  [[nodiscard]] std::vector<std::shared_ptr<Expression const>> const& key_expressions() const
  { return key_expressions_; }

  [[nodiscard]] Tuning const& tuning() const { return tuning_; }

 private:
  std::shared_ptr<PlanNode const> input_;
  std::shared_ptr<Expression const> predicate_;
  std::vector<Aggregate> aggregates_;
  std::vector<std::shared_ptr<Expression const>> key_expressions_;
  Tuning tuning_;
};

/**
 * @brief Type-checks an aggregate and returns its output column type.
 *
 * `COUNT` represents `COUNT(*)`, requires no input type, and returns INT64. Every other function
 * requires a non-nullable input. SUM accepts INT32, INT64, or DECIMAL64; INT32 widens to INT64,
 * INT64 remains INT64, and DECIMAL64 preserves its scale. AVG, MIN, and MAX currently accept only
 * DECIMAL64 and preserve its scale.
 *
 * @param[in] function   Aggregate function whose output is being described.
 * @param[in] input_type Input expression type, or `std::nullopt` for `COUNT(*)`.
 * @return The aggregate's output column type.
 *
 * @throw LogicError if a value aggregate has no input.
 * @throw NotImplementedError if `COUNT` has an input or the input is nullable or unsupported.
 */
[[nodiscard]] DataType aggregate_output_type(AggregationNode::AggregateFunction function,
                                             std::optional<DataType> input_type);

}  // namespace dbcompiler
