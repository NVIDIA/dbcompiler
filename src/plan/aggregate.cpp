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
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/types.hpp>

#include <optional>

namespace dbcompiler {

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
        default:
          throw NotImplementedError{"SUM aggregate supports INT32, INT64, or DECIMAL64 input only"};
      }
    }
    case AggregateFunction::COUNT:
      DBCOMPILER_EXPECTS(!input_type.has_value(),
                         "COUNT(expr) is not implemented; only COUNT(*) (null expression) is "
                         "supported",
                         NotImplementedError);
      return DataType{DataType::INT64};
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
    case AggregateFunction::MIN: {
      DBCOMPILER_EXPECTS(input_type.has_value(), "MIN aggregate requires an input expression");
      DataType const input = *input_type;
      DBCOMPILER_EXPECTS(
        !input.nullable(), "nullable MIN input is not supported", NotImplementedError);
      DBCOMPILER_EXPECTS(input.type_id() == DataType::DECIMAL64,
                         "MIN aggregate supports DECIMAL64 input only",
                         NotImplementedError);
      return input;
    }
    case AggregateFunction::MAX: {
      DBCOMPILER_EXPECTS(input_type.has_value(), "MAX aggregate requires an input expression");
      DataType const input = *input_type;
      DBCOMPILER_EXPECTS(
        !input.nullable(), "nullable MAX input is not supported", NotImplementedError);
      DBCOMPILER_EXPECTS(input.type_id() == DataType::DECIMAL64,
                         "MAX aggregate supports DECIMAL64 input only",
                         NotImplementedError);
      return input;
    }
  }
  throw LogicError{"unreachable: unhandled aggregate function in aggregate_output_type"};
}

}  // namespace dbcompiler
