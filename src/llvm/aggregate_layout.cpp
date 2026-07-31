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

namespace dbcompiler {

namespace {

// Extracts (is_column_ref, column_idx) without relying on RTTI, using the expression visitor
// the rest of the plan module already uses.
class ColumnRefProbe : public ExpressionVisitor {
 public:
  void visit(LiteralExpression const&) override {}
  void visit(ColumnRefExpression const& node) override
  {
    is_column_ref_ = true;
    column_idx_    = node.column_idx();
  }
  void visit(BinaryExpression const&) override {}
  void visit(UnaryExpression const&) override {}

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

// SUM output-type rule (matches the reduce emitter): INT32 widens to INT64, INT64 remains INT64,
// and DECIMAL64(s) keeps its scale. Other input types are not supported.
DataType sum_output_type(DataType const input)
{
  switch (input.type_id()) {
    case DataType::INT32: return DataType{DataType::INT64};
    case DataType::INT64: return DataType{DataType::INT64};
    case DataType::DECIMAL64: return DataType{DataType::DECIMAL64, input.scale()};
    default:
      throw NotImplementedError{"SUM aggregate supports INT32, INT64, or DECIMAL64 input only"};
  }
}

// AVG(e) = sum(e) / count, truncated toward zero (== floor for non-negative operands). For
// DECIMAL64(s) the i64 sum keeps scale s and the integer division by the scale-0 count yields a
// scale-s result. Non-decimal AVG is not needed by Q1.
DataType avg_output_type(DataType const input)
{
  switch (input.type_id()) {
    case DataType::DECIMAL64: return DataType{DataType::DECIMAL64, input.scale()};
    default: throw NotImplementedError{"AVG aggregate supports DECIMAL64 input only"};
  }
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

  auto const get_or_add_count = [&]() -> SizeType {
    for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
      if (layout.partials[idx].kind == PartialAccumulator::Kind::count) { return idx; }
    }
    layout.partials.push_back(PartialAccumulator{PartialAccumulator::Kind::count, nullptr});
    return static_cast<SizeType>(layout.partials.size() - 1);
  };

  using Fn                          = AggregationNode::AggregateFunction;
  constexpr SizeType unused_partial = AggregateOutput::unused_partial;

  for (AggregationNode::Aggregate const& agg : aggregates) {
    switch (agg.function_) {
      case Fn::SUM: {
        DBCOMPILER_EXPECTS(agg.expression_ != nullptr,
                           "SUM aggregate requires an input expression");
        DBCOMPILER_EXPECTS(!agg.expression_->type().nullable(),
                           "nullable SUM input is not supported (NULL rows would be summed as "
                           "their sentinel value)",
                           NotImplementedError);
        SizeType const sum_idx = get_or_add_value(PartialAccumulator::Kind::sum, agg.expression_);
        layout.outputs.push_back(AggregateOutput{
          Fn::SUM, sum_idx, unused_partial, sum_output_type(agg.expression_->type())});
        break;
      }
      case Fn::COUNT: {
        // Only COUNT(*) is supported; a COUNT(expr) would silently behave as COUNT(*) because the
        // single shared count partial ignores the expression, so reject it loudly.
        DBCOMPILER_EXPECTS(agg.expression_ == nullptr,
                           "COUNT(expr) is not implemented; only COUNT(*) (null expression) is "
                           "supported",
                           NotImplementedError);
        SizeType const count_idx = get_or_add_count();
        layout.outputs.push_back(
          AggregateOutput{Fn::COUNT, unused_partial, count_idx, DataType{DataType::INT64}});
        break;
      }
      case Fn::AVG: {
        DBCOMPILER_EXPECTS(agg.expression_ != nullptr,
                           "AVG aggregate requires an input expression");
        // AVG shares the single count partial with COUNT(*) and the other AVGs, which is only
        // SQL-correct when the input has no NULLs (otherwise the denominator would be the count
        // of non-null values, diverging per column).
        DBCOMPILER_EXPECTS(!agg.expression_->type().nullable(),
                           "nullable AVG input is not supported (its count would diverge from "
                           "COUNT(*))",
                           NotImplementedError);
        SizeType const sum_idx   = get_or_add_value(PartialAccumulator::Kind::sum, agg.expression_);
        SizeType const count_idx = get_or_add_count();
        layout.outputs.push_back(
          AggregateOutput{Fn::AVG, sum_idx, count_idx, avg_output_type(agg.expression_->type())});
        break;
      }
      case Fn::MIN: throw NotImplementedError{"MIN aggregate is not implemented"};
      case Fn::MAX: throw NotImplementedError{"MAX aggregate is not implemented"};
    }
  }

  layout.state_size_bytes = static_cast<SizeType>(layout.partials.size() * sizeof(int64_t));
  return layout;
}

std::vector<DataType> partial_column_types(AggregateLayout const& layout)
{
  std::vector<DataType> types;
  types.reserve(layout.partials.size());
  for (PartialAccumulator const& partial : layout.partials) {
    switch (partial.kind) {
      case PartialAccumulator::Kind::count: types.push_back(DataType{DataType::INT64}); break;
      case PartialAccumulator::Kind::sum:
        types.push_back(sum_output_type(partial.input->type()));
        break;
      case PartialAccumulator::Kind::min:
        throw NotImplementedError{"MIN partial column type is not implemented"};
      case PartialAccumulator::Kind::max:
        throw NotImplementedError{"MAX partial column type is not implemented"};
    }
  }
  return types;
}

}  // namespace dbcompiler
