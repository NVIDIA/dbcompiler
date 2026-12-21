/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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
 * @brief Rejects repeated input column indices among direct group-by keys.
 *
 * Derived expressions may read any of the same columns.
 *
 * @throw LogicError if two direct column references name the same input column.
 */
void validate_groupby_key_references(std::vector<std::shared_ptr<Expression const>> const& keys);

/**
 * @brief Aggregate plan node with an optional fused filter predicate.
 */
class AggregationNode : public PlanNode {
 public:
  enum class AggregateFunction {
    SUM,
    COUNT,  ///< COUNT(*) counts rows; COUNT(column) counts valid values.
    AVG,
    MIN,
    MAX,
    AVG_FLOAT64,  ///< Uses a 128-bit integer sum and returns FLOAT64. Empty input yields NULL.
  };

  /// How a grouped aggregation combines input rows.
  enum class Algorithm {
    /// Combine all rows with equal grouping keys within this execution instance.
    /// GroupbyStrategy selects the hash aggregation implementation.
    hash,
    /// Combine rows within each encoded run of the grouping key.
    /// Emit one row per run. Equal keys in separate runs remain separate.
    /// The plan must merge these results to obtain complete groups.
    rle_run,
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
    /// One device-wide hash table. Input chunks accumulate directly. A preceding explicit
    /// run aggregation node can reduce dense RLE runs first. Suits a high group count, where local
    /// hashing removes few rows relative to its hash build and materialization costs.
    /// Without a cardinality bound, direct accumulation retains raw chunks until the merge,
    /// while run reduction retains only the run results. Setting `cardinality_upper_bound_table`
    /// enables eager accumulation for packed keys, so each raw or reduced chunk is folded into
    /// the hash table and dropped as it arrives.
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
   * The algorithm specifies execution and the output contract. Other fields tune the
   * implementation without changing that contract.
   */
  struct Tuning {
    /// Hash implementation strategy. Ignored by rle_run.
    GroupbyStrategy strategy = GroupbyStrategy::local_preagg_then_global;
    /**
     * @brief Preaggregate on dictionary codes rather than on key values.
     *
     * Valid only when every group-by key column is dictionary-encoded: the fast path reads each
     * key column's position list as dictionary codes, so enabling it for a plain key silently
     * yields wrong results instead of failing. Plan compilation therefore refuses any plan it
     * cannot show satisfies this. Requires `local_preagg_then_global`.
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
     * Empty uses the aggregate input's row count. When set, plan compilation resolves the named
     * table's current row count and passes it to the global group-by hash table. The caller must
     * guarantee that the table has at least as many rows as the aggregation has distinct groups.
     * This is helpful when we group by on a foreign key, so we know the upper bound is the number
     * of rows of the primary key table. It also lets a `global_only` group-by over packed keys
     * accumulate chunks as they arrive instead of holding them all until the merge.
     *
     * In a run across nodes, each rank resolves the row count from its own catalog. A file-backed
     * table gives every rank the count of all its files, while an in-memory table gives each rank
     * the count of its own rows, which must then bound the groups that the rank's own instances
     * see. Ranks may resolve different counts, because the bound only sizes the hash table.
     */
    std::optional<std::string> cardinality_upper_bound_table;
    /// Columns staged while evaluating the predicate and locating or comparing group keys.
    std::vector<SizeType> mapping_preload_columns;
    /// Columns staged while updating aggregate states.
    std::vector<SizeType> aggregate_preload_columns;
    /// Rows staged per bulk copy. Must be a positive multiple of `preload_tile_row_alignment`.
    SizeType preload_tile_rows = default_preload_tile_rows;
    Algorithm algorithm        = Algorithm::hash;
  };

  /**
   * @brief Constructs an aggregate node with an optional filter predicate.
   *
   * @param[in] input           Input plan node.
   * @param[in] predicate       Row-filter expression of BOOL type, or `nullptr` for an
   *                            unfiltered aggregate.
   * @param[in] aggregates      Aggregate descriptors.
   * @param[in] key_expressions Group-by keys, empty for a keyless aggregate. Direct references
   *                            must have unique column indices. Derived keys may share inputs.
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
  {
    DBCOMPILER_EXPECTS(input_ != nullptr, "AggregationNode input must not be null");
    validate_groupby_key_references(key_expressions_);
    validate_execution();
  }

  [[nodiscard]] PlanNode const& input() const { return *input_; }

  /// Filter predicate, or `nullptr` when the aggregate is unfiltered.
  [[nodiscard]] Expression const* predicate() const { return predicate_.get(); }

  [[nodiscard]] std::vector<Aggregate> const& aggregates() const { return aggregates_; }

  [[nodiscard]] std::vector<std::shared_ptr<Expression const>> const& key_expressions() const
  { return key_expressions_; }

  [[nodiscard]] Tuning const& tuning() const { return tuning_; }

 private:
  void validate_execution() const
  {
    if (tuning_.algorithm == Algorithm::hash) { return; }
    DBCOMPILER_EXPECTS(tuning_.algorithm == Algorithm::rle_run,
                       "Unsupported aggregation algorithm",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(key_expressions_.size() == 1 && predicate_ == nullptr,
                       "RLE run aggregation requires one key and no predicate",
                       NotImplementedError);
    for (Aggregate const& aggregate : aggregates_) {
      DBCOMPILER_EXPECTS(aggregate.function_ != AggregateFunction::AVG &&
                           aggregate.function_ != AggregateFunction::AVG_FLOAT64,
                         "RLE run AVG requires sum/count state output and is not implemented",
                         NotImplementedError);
    }
  }

  std::shared_ptr<PlanNode const> input_;
  std::shared_ptr<Expression const> predicate_;
  std::vector<Aggregate> aggregates_;
  std::vector<std::shared_ptr<Expression const>> key_expressions_;
  Tuning tuning_;
};

/**
 * @brief Type-checks an aggregate and returns its output column type.
 *
 * `COUNT` accepts no input for `COUNT(*)` or a column type for `COUNT(column)` and returns INT64.
 * Value aggregates require non-nullable inputs. SUM accepts integers or either decimal width;
 * INT32 widens to INT64 and other input widths and scales are preserved. Fixed-point AVG accepts
 * DECIMAL64. Floating AVG accepts integers and decimals with a scale from 0 through 18 and
 * returns nullable FLOAT64. MIN/MAX accept either decimal width and preserve it.
 *
 * SUM does not check for overflow. A DECIMAL64 or integer SUM wraps around when its total exceeds
 * 64 bits, so cast the input to DECIMAL128 when the total may not fit.
 *
 * @param[in] function   Aggregate function whose output is being described.
 * @param[in] input_type Input expression type, or `std::nullopt` for `COUNT(*)`.
 * @return The aggregate's output column type.
 *
 * @throw LogicError if a value aggregate has no input.
 * @throw NotImplementedError if a value aggregate input is nullable or unsupported.
 */
[[nodiscard]] DataType aggregate_output_type(AggregationNode::AggregateFunction function,
                                             std::optional<DataType> input_type);

}  // namespace dbcompiler
