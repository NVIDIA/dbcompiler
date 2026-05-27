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

// Forward declaration: Aggregate / AggregationNode only hold `shared_ptr<Expression const>`,
// so the complete Expression definition is not needed here. Pulls in a minimal header to
// declare the type.
class Expression;

/**
 * @brief Non-grouping aggregate plan node with an optional fused filter predicate.
 *
 * Carries the inputs that `LlvmIrEmitter::emit_fused_aggregate` consumes to produce the
 * aggregate + filter bitcode: a list of `Aggregate` descriptors and a (possibly null)
 * row-filtering predicate. When `predicate_` is non-null the lowered ReduceCodeContainer
 * binds the filtered accumulate kernel so the predicate is evaluated per row before the
 * aggregate update. `key_expressions_` is reserved for the upcoming group-by path and is
 * empty in the v1 non-grouping case. `child_` is a forward-looking input pointer for a
 * future PlanNode tree -> Operator pipeline lowering pass; the current call sites build
 * the operator pipeline by hand and leave `child_` null.
 *
 * The node is a passive data carrier on purpose -- it intentionally does not depend on
 * the LLVM emitter so `aggregate.hpp` stays light to include from query code. Callers
 * compose the codegen step explicitly:
 *
 * @code
 *   AggregationNode agg{predicate, {{revenue_expr, AggregateFunction::SUM}}};
 *   auto bc = LlvmIrEmitter{}.emit_fused_aggregate(*agg.predicate(), agg.aggregates());
 * @endcode
 */
class AggregationNode : public PlanNode {
 public:
  enum class AggregateFunction {
    SUM,
  };

  struct Aggregate {
    std::shared_ptr<Expression const> expression_;
    AggregateFunction function_;
  };

  /**
   * @brief Constructs an aggregate node with an optional filter predicate.
   *
   * @param[in] predicate       Row-filter expression of BOOL type, or `nullptr` for an
   *                            unfiltered aggregate. The emitter / lowering caller checks
   *                            null-ness before invoking the filtered codegen path.
   * @param[in] aggregates      Aggregate descriptors. `emit_fused_aggregate` in v1
   *                            additionally requires exactly one entry.
   * @param[in] key_expressions Group-by key expressions; empty for non-grouping aggregates
   *                            (the only mode supported today).
   * @param[in] child           Upstream PlanNode in the future plan tree; currently unused
   *                            because callers wire the operator pipeline directly.
   */
  AggregationNode(std::shared_ptr<Expression const> predicate,
                  std::vector<Aggregate> aggregates,
                  std::vector<std::shared_ptr<Expression const>> key_expressions = {},
                  std::shared_ptr<PlanNode const> child                          = nullptr)
    : predicate_{std::move(predicate)},
      aggregates_{std::move(aggregates)},
      key_expressions_{std::move(key_expressions)},
      child_{std::move(child)}
  {
    // v1 only implements non-grouping aggregation; the field is preserved on the node
    // so future group-by lowering does not need to revisit the public ctor signature.
    // Rejecting at construction time prevents callers from silently getting a global
    // aggregate when they meant to group.
    DBCOMPILER_EXPECTS(key_expressions_.empty(),
                       "v1 AggregationNode does not support group-by; key_expressions "
                       "must be empty until grouped aggregation lands",
                       NotImplementedError);
  }

  /// Filter predicate, or `nullptr` when the aggregate is unfiltered.
  [[nodiscard]] Expression const* predicate() const { return predicate_.get(); }

  [[nodiscard]] std::vector<Aggregate> const& aggregates() const { return aggregates_; }

  [[nodiscard]] std::vector<std::shared_ptr<Expression const>> const& key_expressions() const
  { return key_expressions_; }

  /// Upstream PlanNode in the future plan tree, or `nullptr` if not wired yet.
  [[nodiscard]] PlanNode const* child() const { return child_.get(); }

 private:
  std::shared_ptr<Expression const> predicate_;
  std::vector<Aggregate> aggregates_;
  std::vector<std::shared_ptr<Expression const>> key_expressions_;
  std::shared_ptr<PlanNode const> child_;
};

}  // namespace dbcompiler
