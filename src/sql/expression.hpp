/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/sql/parser.hpp>

namespace dbcompiler::sql::detail {

using Value  = std::shared_ptr<dbcompiler::Expression const>;
using Values = std::vector<Value>;

template <class Node>
Node const* get(Expr const& expression)
{ return expression ? std::get_if<Node>(&expression->value) : nullptr; }

// A field keeps its identity as joins and projections change its position.
struct Field {
  Expr ref;
  std::string name;
  DataType type;
  std::string qualifier;
};
using Fields = std::vector<Field>;

/** Columns visible to an expression. Join predicates can reference both inputs. */
struct Input {
  Fields const& left;
  Fields const* right = nullptr;

  /** Convert a bound SQL expression to a plan expression using the current column positions. */
  Value emit(Expr const& expression) const;
};

/** Align numeric operands in place for a binary operator or, when omitted, CASE branches. */
void coerce(Value& left, Value& right, std::optional<BinaryOp> op = std::nullopt);

/** Reference a column by position and type, specifying the input side for join predicates. */
Value column(SizeType position,
             DataType type,
             ExpressionInputSide side = ExpressionInputSide::unscoped);

}  // namespace dbcompiler::sql::detail
