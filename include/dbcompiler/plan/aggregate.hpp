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
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/types.hpp>

#include <memory>
#include <optional>
#include <string>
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
    /// resident until the merge, so memory pressure can be higher. Setting
    /// `cardinality_upper_bound_table` avoids this for packed keys: each chunk is then folded in
    /// and dropped as it arrives.
    global_only,
  };

  /**
   * @brief Hash function used to place keys into hash tables.
   */
  enum class HashFunction {
    /// Hash every key component with xxHash32, chaining the previous component's hash as its seed.
    xxhash32,
    /// Return the low 32 bits of one fixed-width key expression without mixing them.
    identity,
  };

  /**
   * @brief Physical settings for carrying out this aggregation.
   *
   * These choose between implementations that all produce the same result when their documented
   * preconditions hold.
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
    /**
     * @brief Hasher function used.
     *
     * `identity` supports exactly one fixed-width INT32, INT64, DATE, or DECIMAL64 key. Hash-table
     * key comparison still resolves collisions, so this setting changes cost but not results.
     */
    HashFunction hash_function = HashFunction::xxhash32;
    /**
     * @brief Catalog table whose row count bounds the final number of groups.
     *
     * Empty uses the aggregate input's row count. When set, `compile_plan` resolves the named
     * table's current row count and passes it to the global group-by hash table. The caller must
     * guarantee that the table has at least as many rows as the aggregation has distinct groups.
     * This is helpful when we group by on a foreign key, so we know the upper bound is the number
     * of rows of the primary key table. It also lets a `global_only` group-by over packed keys
     * accumulate chunks as they arrive instead of holding them all until the merge.
     */
    std::optional<std::string> cardinality_upper_bound_table;
    /// Columns staged while evaluating the predicate and locating or comparing group keys.
    std::vector<SizeType> mapping_preload_columns;
    /// Columns staged while updating aggregate states.
    std::vector<SizeType> aggregate_preload_columns;
    /// Rows staged per bulk copy. Must be a positive multiple of `preload_tile_row_alignment`.
    SizeType preload_tile_rows = default_preload_tile_rows;
  };

  /**
   * @brief Constructs an aggregate node with an optional filter predicate.
   *
   * @param[in] input           Input plan node.
   * @param[in] predicate       Row-filter expression of BOOL type, or `nullptr` for an
   *                            unfiltered aggregate.
   * @param[in] aggregates      Aggregate descriptors.
   * @param[in] key_expressions Group-by key expressions. Empty for a non-grouping aggregate.
   * @param[in] tuning          How to carry the aggregation out; see `Tuning`. A non-grouping
   *                            aggregate uses only the preload fields.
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
      tuning_{std::move(tuning)}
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
