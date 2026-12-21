/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/types.hpp>

#include <optional>
#include <string>
#include <unordered_set>

namespace dbcompiler {

void validate_groupby_key_references(std::vector<std::shared_ptr<Expression const>> const& keys)
{
  if (keys.size() < 2) { return; }
  std::unordered_set<SizeType> seen_columns;
  for (std::shared_ptr<Expression const> const& key : keys) {
    ColumnRefExpression const* column = dynamic_cast<ColumnRefExpression const*>(key.get());
    if (column == nullptr) { continue; }
    DBCOMPILER_EXPECTS(
      seen_columns.insert(column->column_idx()).second,
      "Duplicate group-by key column index " + std::to_string(column->column_idx()));
  }
}

DataType aggregate_output_type(AggregationNode::AggregateFunction function,
                               std::optional<DataType> input_type)
{
  using AggregateFunction = AggregationNode::AggregateFunction;

  switch (function) {
    case AggregateFunction::SUM: {
      DBCOMPILER_EXPECTS(input_type.has_value(), "SUM aggregate requires an input expression");
      DataType const input = *input_type;
      DBCOMPILER_EXPECTS(!input.nullable(),
                         "nullable SUM input is not supported (NULL rows would be summed as "
                         "their sentinel value)",
                         NotImplementedError);
      switch (input.type_id()) {
        case DataType::INT32:
        case DataType::INT64: return DataType{DataType::INT64};
        case DataType::DECIMAL64: return DataType{DataType::DECIMAL64, input.scale()};
        case DataType::DECIMAL128: return DataType{DataType::DECIMAL128, input.scale()};
        default: throw NotImplementedError{"SUM aggregate supports integer or decimal input only"};
      }
    }
    case AggregateFunction::COUNT: return DataType{DataType::INT64};
    case AggregateFunction::AVG_FLOAT64: {
      DBCOMPILER_EXPECTS(input_type.has_value(), "AVG requires an input expression");
      DataType const input = *input_type;
      DBCOMPILER_EXPECTS(
        !input.nullable(), "nullable AVG input is not supported", NotImplementedError);
      DBCOMPILER_EXPECTS(input.type_id() == DataType::INT32 || input.type_id() == DataType::INT64 ||
                           input.type_id() == DataType::DECIMAL64 ||
                           input.type_id() == DataType::DECIMAL128,
                         "floating AVG requires an integer or decimal input",
                         NotImplementedError);
      DBCOMPILER_EXPECTS(input.scale() >= 0 && input.scale() <= 18,
                         "floating AVG supports decimal scales from 0 through 18",
                         NotImplementedError);
      return DataType{DataType::FLOAT64, /*nullable=*/true};
    }
    case AggregateFunction::AVG: {
      DBCOMPILER_EXPECTS(input_type.has_value(), "AVG aggregate requires an input expression");
      DataType const input = *input_type;
      DBCOMPILER_EXPECTS(!input.nullable(),
                         "nullable AVG input is not supported (its count would diverge from "
                         "COUNT(*))",
                         NotImplementedError);
      DBCOMPILER_EXPECTS(input.type_id() == DataType::DECIMAL64,
                         "AVG aggregate supports DECIMAL64 input only",
                         NotImplementedError);
      return DataType{DataType::DECIMAL64, input.scale()};
    }
    case AggregateFunction::MIN:
    case AggregateFunction::MAX: {
      DBCOMPILER_EXPECTS(input_type.has_value(), "MIN/MAX aggregate requires an input expression");
      DataType const input = *input_type;
      DBCOMPILER_EXPECTS(
        !input.nullable(), "nullable MIN/MAX input is not supported", NotImplementedError);
      DBCOMPILER_EXPECTS(
        input.type_id() == DataType::DECIMAL64 || input.type_id() == DataType::DECIMAL128,
        "MIN/MAX aggregate supports decimal input only",
        NotImplementedError);
      return input;
    }
  }
  throw LogicError{"unreachable: unhandled aggregate function in aggregate_output_type"};
}

}  // namespace dbcompiler
