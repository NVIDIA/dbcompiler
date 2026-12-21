/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace dbcompiler {

namespace {

// Two null inputs denote COUNT(*). Otherwise, two column references match if their indices and
// declared types (including decimal scale) match, and other expressions match by object identity.
bool expressions_equivalent(Expression const* lhs, Expression const* rhs)
{
  if (lhs == rhs) { return true; }
  auto const* left  = dynamic_cast<ColumnRefExpression const*>(lhs);
  auto const* right = dynamic_cast<ColumnRefExpression const*>(rhs);
  return left && right && left->column_idx() == right->column_idx() &&
         left->type() == right->type();
}

// Gives every value of `layout` its position in the state, and sets the size and the alignment of
// the state.
//
// The 128-bit minima and maxima come first, whatever their position among the aggregates, followed
// by the remaining values in the order of `partials`. Because only 128-bit extrema need a 16-byte
// aligned address, placing them first ensures each sits on a 16-byte boundary with no internal
// padding whenever the state starts on a 16-byte boundary. Rounding the state size up to a
// multiple of `state_alignment` keeps consecutive states in an array aligned too.
void place_partials(AggregateLayout& layout)
{
  constexpr SizeType wide_extremum_alignment = 16;
  if (std::any_of(layout.partials.begin(), layout.partials.end(), is_wide_extremum)) {
    layout.state_alignment = wide_extremum_alignment;
  }
  SizeType offset_bytes = 0;
  for (bool const place_wide_extrema : {true, false}) {
    for (PartialAccumulator& partial : layout.partials) {
      if (is_wide_extremum(partial) != place_wide_extrema) { continue; }
      partial.offset_bytes = offset_bytes;
      offset_bytes += partial.size_bytes;
    }
  }
  layout.state_size_bytes = align_up(offset_bytes, layout.state_alignment);
}

}  // namespace

AggregateLayout build_aggregate_layout(std::vector<AggregationNode::Aggregate> const& aggregates)
{
  AggregateLayout layout;
  layout.outputs.reserve(aggregates.size());

  using Kind                     = PartialAccumulator::Kind;
  constexpr SizeType narrow_size = sizeof(int64_t);
  constexpr SizeType wide_size   = 2 * sizeof(int64_t);
  auto const get_or_add_partial  = [&](Kind kind,
                                       SizeType size_bytes,
                                       std::shared_ptr<Expression const> const& input) -> SizeType {
    std::shared_ptr<Expression const> normalized = input;
    if (kind == Kind::sum && size_bytes == wide_size) {
      // Strip a scale-preserving cast to DECIMAL128 before matching so a widened SUM can share the
      // 128-bit numerator accumulated for AVG_FLOAT64.
      auto const* cast = dynamic_cast<CastExpression const*>(input.get());
      if (cast && cast->type().type_id() == DataType::DECIMAL128 &&
          cast->type().scale() == cast->child().type().scale()) {
        normalized = std::shared_ptr<Expression const>{input, &cast->child()};
      }
    }
    for (SizeType partial_idx = 0; partial_idx < static_cast<SizeType>(layout.partials.size());
         ++partial_idx) {
      PartialAccumulator const& partial = layout.partials[partial_idx];
      if (partial.kind == kind && partial.size_bytes == size_bytes &&
          expressions_equivalent(partial.input.get(), normalized.get())) {
        return partial_idx;
      }
    }
    // `place_partials` sets the offset once every partial is known.
    layout.partials.push_back(PartialAccumulator{kind, size_bytes, /*offset_bytes=*/0, normalized});
    return static_cast<SizeType>(layout.partials.size() - 1);
  };

  using Fn                          = AggregationNode::AggregateFunction;
  constexpr SizeType unused_partial = AggregateOutput::unused_partial;

  // Choose accumulator widths per aggregate: SUM, MIN, and MAX use 128 bits for DECIMAL128 inputs
  // and 64 bits for narrower inputs. Native AVG uses a 64-bit sum, while AVG_FLOAT64 uses a
  // 128-bit sum, and both share the 64-bit row count with COUNT(*). COUNT(column) tracks valid
  // values in its input column with a separate 64-bit count.
  for (AggregationNode::Aggregate const& agg : aggregates) {
    std::optional<DataType> const input_type =
      agg.expression_ == nullptr ? std::nullopt : std::optional<DataType>{agg.expression_->type()};
    DataType const output_type = aggregate_output_type(agg.function_, input_type);
    switch (agg.function_) {
      case Fn::SUM: {
        SizeType const sum_idx = get_or_add_partial(
          Kind::sum,
          input_type->type_id() == DataType::DECIMAL128 ? wide_size : narrow_size,
          agg.expression_);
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
        SizeType const count_idx = get_or_add_partial(Kind::count, narrow_size, agg.expression_);
        layout.outputs.push_back(
          AggregateOutput{Fn::COUNT, unused_partial, count_idx, output_type});
        break;
      }
      case Fn::AVG:
      case Fn::AVG_FLOAT64: {
        bool const floating = agg.function_ == Fn::AVG_FLOAT64;
        SizeType const sum_idx =
          get_or_add_partial(Kind::sum, floating ? wide_size : narrow_size, agg.expression_);
        SizeType const count_idx = get_or_add_partial(Kind::count, narrow_size, nullptr);
        layout.outputs.push_back(AggregateOutput{
          agg.function_, sum_idx, count_idx, output_type, floating ? input_type->scale() : 0});
        break;
      }
      case Fn::MIN:
      case Fn::MAX: {
        SizeType const partial_idx = get_or_add_partial(
          agg.function_ == Fn::MIN ? Kind::min : Kind::max,
          input_type->type_id() == DataType::DECIMAL128 ? wide_size : narrow_size,
          agg.expression_);
        layout.outputs.push_back(
          AggregateOutput{agg.function_, partial_idx, unused_partial, output_type});
        break;
      }
    }
  }

  place_partials(layout);
  return layout;
}

std::vector<DataType> partial_column_types(AggregateLayout const& layout)
{
  using Fn = AggregationNode::AggregateFunction;

  std::vector<DataType> types;
  types.reserve(layout.partials.size());
  for (PartialAccumulator const& partial : layout.partials) {
    if (partial.kind == PartialAccumulator::Kind::count) {
      types.push_back(aggregate_output_type(Fn::COUNT, std::nullopt));
      continue;
    }
    DataType const input_type = partial.input->type();
    if (is_wide(partial)) {
      // DataType has no INT128, so 128-bit values use DECIMAL128 at the input scale (0 for
      // integer inputs).
      types.push_back(DataType{DataType::DECIMAL128, input_type.scale()});
    } else if (input_type.type_id() == DataType::INT32 || input_type.type_id() == DataType::INT64) {
      types.push_back(DataType{DataType::INT64});
    } else {
      types.push_back(DataType{DataType::DECIMAL64, input_type.scale()});
    }
  }
  return types;
}

}  // namespace dbcompiler
