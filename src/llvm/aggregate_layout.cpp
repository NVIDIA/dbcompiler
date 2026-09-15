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

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace dbcompiler {

namespace {

// Extracts (is_column_ref, column_idx) without relying on RTTI, using the expression visitor
// the rest of the plan module already uses.
class ColumnRefProbe : public NoOpExpressionVisitor {
 public:
  using NoOpExpressionVisitor::visit;

  void visit(ColumnRefExpression const& node) override
  {
    is_column_ref_ = true;
    column_idx_    = node.column_idx();
  }

  [[nodiscard]] bool is_column_ref() const { return is_column_ref_; }
  [[nodiscard]] SizeType column_idx() const { return column_idx_; }

 private:
  bool is_column_ref_  = false;
  SizeType column_idx_ = 0;
};

// Two inputs share a partial when they are the same object, or both ColumnRefs naming the same
// column. Differing declared types never share: two same-index ColumnRefs with different scales
// must stay separate so their outputs keep distinct scales. Any other distinct expression is
// treated as unique (structural equality deferred).
bool expressions_equivalent(Expression const& lhs, Expression const& rhs)
{
  if (&lhs == &rhs) { return true; }
  if (!(lhs.type() == rhs.type())) { return false; }
  ColumnRefProbe lhs_probe;
  lhs.accept(lhs_probe);
  ColumnRefProbe rhs_probe;
  rhs.accept(rhs_probe);
  if (lhs_probe.is_column_ref() && rhs_probe.is_column_ref()) {
    return lhs_probe.column_idx() == rhs_probe.column_idx();
  }
  return false;
}

}  // namespace

AggregateLayout build_aggregate_layout(std::vector<AggregationNode::Aggregate> const& aggregates)
{
  AggregateLayout layout;
  layout.outputs.reserve(aggregates.size());

  auto const get_or_add_value = [&](PartialAccumulator::Kind kind,
                                    std::shared_ptr<Expression const> const& input) -> SizeType {
    for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
      PartialAccumulator const& partial = layout.partials[idx];
      if (partial.kind == kind && partial.input != nullptr &&
          expressions_equivalent(*partial.input, *input)) {
        return idx;
      }
    }
    layout.partials.push_back(PartialAccumulator{kind, input});
    return static_cast<SizeType>(layout.partials.size() - 1);
  };

  auto const get_or_add_count = [&](std::shared_ptr<Expression const> const& input) -> SizeType {
    for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
      PartialAccumulator const& partial = layout.partials[idx];
      if (partial.kind != PartialAccumulator::Kind::count) { continue; }
      if (partial.input == nullptr && input == nullptr) { return idx; }
      if (partial.input != nullptr && input != nullptr &&
          expressions_equivalent(*partial.input, *input)) {
        return idx;
      }
    }
    layout.partials.push_back(PartialAccumulator{PartialAccumulator::Kind::count, input});
    return static_cast<SizeType>(layout.partials.size() - 1);
  };

  using Fn                          = AggregationNode::AggregateFunction;
  constexpr SizeType unused_partial = AggregateOutput::unused_partial;

  for (AggregationNode::Aggregate const& agg : aggregates) {
    std::optional<DataType> const input_type =
      agg.expression_ == nullptr ? std::nullopt : std::optional<DataType>{agg.expression_->type()};
    DataType const output_type = aggregate_output_type(agg.function_, input_type);
    switch (agg.function_) {
      case Fn::SUM: {
        SizeType const sum_idx = get_or_add_value(PartialAccumulator::Kind::sum, agg.expression_);
        layout.outputs.push_back(AggregateOutput{Fn::SUM, sum_idx, unused_partial, output_type});
        break;
      }
      case Fn::COUNT: {
        if (agg.expression_ != nullptr) {
          DBCOMPILER_EXPECTS(
            dynamic_cast<ColumnRefExpression const*>(agg.expression_.get()) != nullptr,
            "COUNT(expr) currently requires a bare column reference",
            NotImplementedError);
        }
        SizeType const count_idx = get_or_add_count(agg.expression_);
        layout.outputs.push_back(
          AggregateOutput{Fn::COUNT, unused_partial, count_idx, output_type});
        break;
      }
      case Fn::AVG: {
        SizeType const sum_idx   = get_or_add_value(PartialAccumulator::Kind::sum, agg.expression_);
        SizeType const count_idx = get_or_add_count(nullptr);
        layout.outputs.push_back(AggregateOutput{Fn::AVG, sum_idx, count_idx, output_type});
        break;
      }
      case Fn::MIN: {
        SizeType const min_idx = get_or_add_value(PartialAccumulator::Kind::min, agg.expression_);
        layout.outputs.push_back(AggregateOutput{Fn::MIN, min_idx, unused_partial, output_type});
        break;
      }
      case Fn::MAX: {
        SizeType const max_idx = get_or_add_value(PartialAccumulator::Kind::max, agg.expression_);
        layout.outputs.push_back(AggregateOutput{Fn::MAX, max_idx, unused_partial, output_type});
        break;
      }
    }
  }

  layout.state_size_bytes = static_cast<SizeType>(layout.partials.size() * sizeof(int64_t));
  return layout;
}

std::vector<DataType> partial_column_types(AggregateLayout const& layout)
{
  using Fn = AggregationNode::AggregateFunction;

  std::vector<DataType> types;
  types.reserve(layout.partials.size());
  for (PartialAccumulator const& partial : layout.partials) {
    switch (partial.kind) {
      case PartialAccumulator::Kind::count:
        types.push_back(aggregate_output_type(Fn::COUNT, std::nullopt));
        break;
      case PartialAccumulator::Kind::sum:
        types.push_back(aggregate_output_type(Fn::SUM, partial.input->type()));
        break;
      case PartialAccumulator::Kind::min:
        types.push_back(aggregate_output_type(Fn::MIN, partial.input->type()));
        break;
      case PartialAccumulator::Kind::max:
        types.push_back(aggregate_output_type(Fn::MAX, partial.input->type()));
        break;
    }
  }
  return types;
}

}  // namespace dbcompiler
