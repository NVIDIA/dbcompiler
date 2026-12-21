/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "expression.hpp"

#include <dbcompiler/error.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <stdexcept>

namespace dbcompiler::sql::detail {
namespace {
using Op      = BinaryOperator;
using Literal = LiteralExpression;
using Type    = DataType;

Value literal(Literal value) { return std::make_shared<Literal>(std::move(value)); }
Value binary(Op op, Value left, Value right)
{ return std::make_shared<BinaryExpression>(op, left, right); }

[[noreturn]] void out_of_range()
{ throw NotImplementedError{"SQL numeric literal exceeds 64-bit storage"}; }

std::optional<int32_t> parse_int32(std::string_view text)
{
  int32_t value;
  auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) { return {}; }
  return value;
}

// Keep constants exact until the type of the other operand is known. The extra bit of
// magnitude allows parsing INT64_MIN before applying its unary minus.
struct Number {
  __int128 raw;
  int32_t scale;
  bool decimal;

  std::optional<int64_t> at_scale(int32_t target) const
  {
    __int128 value = raw;
    if (!value) { return 0; }
    for (int32_t scale_idx = scale; scale_idx > target; --scale_idx) {
      if (value % 10) { return {}; }
      value /= 10;
    }
    for (int32_t scale_idx = scale; scale_idx < target; ++scale_idx) {
      if (value > INT64_MAX / 10 || value < INT64_MIN / 10) { return {}; }
      value *= 10;
    }
    if (value > INT64_MAX || value < INT64_MIN) { return {}; }
    return static_cast<int64_t>(value);
  }

  Value emit() const
  {
    auto value = at_scale(scale);
    if (!value) { out_of_range(); }
    if (decimal) { return literal(Literal::decimal64(*value, scale)); }
    if (std::in_range<int32_t>(*value)) { return literal(Literal{static_cast<int32_t>(*value)}); }
    return literal(Literal::int64(*value));
  }
};

std::optional<Number> constant(Expr const& expression)
{
  if (auto number = get<NumberLiteral>(expression)) {
    auto const& text = number->text;
    auto exponent    = text.find_first_of("eE");
    int64_t scale    = 0;
    if (exponent != std::string::npos) {
      std::string_view digits = std::string_view{text}.substr(exponent + 1);
      // Integer from_chars accepts a leading minus but not a plus.
      if (digits.starts_with('+')) { digits.remove_prefix(1); }
      auto power = parse_int32(digits);
      if (!power) { throw NotImplementedError{"SQL numeric exponent exceeds INT32 range"}; }
      scale = -static_cast<int64_t>(*power);
    }
    __int128 raw  = 0;
    bool fraction = false;
    for (char digit : text.substr(0, exponent)) {
      if (digit == '.') {
        fraction = true;
        continue;
      }
      raw = raw * 10 + (digit - '0');
      if (raw > -static_cast<__int128>(INT64_MIN)) { out_of_range(); }
      if (fraction) { ++scale; }
    }
    if (scale > INT32_MAX) { throw NotImplementedError{"SQL decimal scale exceeds INT32 range"}; }
    while (scale < 0 && raw) {
      raw *= 10;
      if (raw > -static_cast<__int128>(INT64_MIN)) { out_of_range(); }
      ++scale;
    }
    return Number{raw,
                  static_cast<int32_t>(std::max<int64_t>(scale, 0)),
                  fraction || exponent != std::string::npos};
  }
  if (auto unary = get<UnaryExpr>(expression); unary && unary->op != UnaryOp::logical_not) {
    auto value = constant(unary->operand);
    if (value && unary->op == UnaryOp::minus) { value->raw = -value->raw; }
    return value;
  }
  auto node = get<BinaryExpr>(expression);
  if (!node || (node->op != BinaryOp::add && node->op != BinaryOp::subtract &&
                node->op != BinaryOp::multiply)) {
    return {};
  }
  auto left  = constant(node->left);
  auto right = constant(node->right);
  if (!left || !right) { return {}; }
  bool decimal = left->decimal || right->decimal;
  if (node->op == BinaryOp::multiply) {
    if (left->scale > INT32_MAX - right->scale || !left->at_scale(left->scale) ||
        !right->at_scale(right->scale)) {
      out_of_range();
    }
    return Number{left->raw * right->raw, left->scale + right->scale, decimal};
  }
  int32_t scale = std::max(left->scale, right->scale);
  auto first    = left->at_scale(scale);
  auto second   = right->at_scale(scale);
  if (!first || !second) { out_of_range(); }
  return Number{static_cast<__int128>(*first) +
                  (node->op == BinaryOp::add ? 1 : -1) * static_cast<__int128>(*second),
                scale,
                decimal};
}

void match_literal(Expr const& expression, Value& value, Type other, std::optional<BinaryOp> op)
{
  auto number = constant(expression);
  if (!number) { return; }
  if (other.type_id() == Type::DECIMAL64 && op != BinaryOp::multiply && op != BinaryOp::divide) {
    if (auto raw = number->at_scale(other.scale())) {
      value = literal(Literal::decimal64(*raw, other.scale()));
    }
  } else if (other.type_id() == Type::INT64) {
    if (auto raw = number->at_scale(0)) { value = literal(Literal::int64(*raw)); }
  }
}

Value like(Value value, StringLiteral const* pattern)
{
  if (!pattern) { throw NotImplementedError{"LIKE requires a constant pattern"}; }
  auto const& text = pattern->value;
  if (text.find_first_of("_\\") != std::string::npos) {
    throw NotImplementedError{"LIKE underscores and escapes are not implemented"};
  }
  if (text.find('%') == std::string::npos) {
    return binary(Op::EQUAL, value, literal(Literal::string(text)));
  }
  Names parts;
  for (auto start = text.find_first_not_of('%'); start != std::string::npos;) {
    auto end = text.find('%', start);
    parts.push_back(text.substr(start, end - start));
    start = text.find_first_not_of('%', end);
  }
  Value result;
  auto add = [&](Value test) { result = result ? binary(Op::LOGICAL_AND, result, test) : test; };
  if (text.front() != '%') {
    add(binary(Op::STARTS_WITH, value, literal(Literal::string(parts.front()))));
  }
  if (text.back() != '%') {
    add(binary(Op::ENDS_WITH, value, literal(Literal::string(parts.back()))));
  }
  if (parts.size() > 1 || (!parts.empty() && !result)) {
    add(std::make_shared<StringMatchExpression>(value, parts));
  }
  return result ? result : binary(Op::EQUAL, value, value);
}

Value date_literal(std::string const& text)
{
  using namespace std::chrono;
  if (text.size() != 10 || text[4] != '-' || text[7] != '-' || std::ranges::count(text, '-') != 2 ||
      text.find_first_not_of("0123456789-") != std::string::npos) {
    throw std::invalid_argument{"Invalid date literal"};
  }
  year_month_day date{year{std::stoi(text.substr(0, 4))},
                      month{static_cast<unsigned>(std::stoi(text.substr(5, 2)))},
                      day{static_cast<unsigned>(std::stoi(text.substr(8)))}};
  if (!date.ok() || int(date.year()) < 1) { throw std::invalid_argument{"Invalid date literal"}; }
  return literal(Literal::date(sys_days{date}.time_since_epoch().count()));
}
}  // namespace

Value column(SizeType position, Type type, ExpressionInputSide side)
{ return std::make_shared<ColumnRefExpression>(position, type, side); }

void coerce(Value& left, Value& right, std::optional<BinaryOp> op)
{
  auto numeric = [](Type::TypeId type) {
    return type == Type::INT32 || type == Type::INT64 || type == Type::DECIMAL64 ||
           type == Type::DECIMAL128 || type == Type::FLOAT64;
  };
  Type first = left->type(), second = right->type();
  if (!numeric(first.type_id()) || !numeric(second.type_id())) { return; }
  auto has = [&](Type::TypeId type) { return first.type_id() == type || second.type_id() == type; };
  auto convert = [&](Value& value) {
    Type type   = value->type();
    Type target = type;
    if (op == BinaryOp::divide || has(Type::FLOAT64)) {
      target = Type{Type::FLOAT64};
    } else if (has(Type::DECIMAL128) || has(Type::DECIMAL64)) {
      int32_t scale =
        op == BinaryOp::multiply ? type.scale() : std::max(first.scale(), second.scale());
      target = Type{has(Type::DECIMAL128) ? Type::DECIMAL128 : Type::DECIMAL64, scale};
    } else if (has(Type::INT64)) {
      target = Type{Type::INT64};
    }
    if (target != type.with_nullability(false)) {
      value = std::make_shared<CastExpression>(value, target);
    }
  };
  convert(left);
  convert(right);
}

Value Input::emit(Expr const& expression) const
{
  if (get<BoundColumn>(expression)) {
    auto lookup = [&](Fields const& fields, ExpressionInputSide side) -> Value {
      for (SizeType position = 0; position < fields.size(); ++position) {
        if (fields[position].ref == expression) {
          return column(position, fields[position].type, side);
        }
      }
      return {};
    };
    if (auto value =
          lookup(left, right ? ExpressionInputSide::left : ExpressionInputSide::unscoped)) {
      return value;
    }
    if (right) {
      if (auto value = lookup(*right, ExpressionInputSide::right)) { return value; }
    }
    throw std::invalid_argument{"Column must appear in GROUP BY or an aggregate"};
  }
  if (get<NullLiteral>(expression)) {
    throw NotImplementedError{
      "SQL NULL literals, including implicit ELSE NULL in CASE, are not implemented"};
  }
  if (auto number = constant(expression)) { return number->emit(); }
  if (auto text = get<StringLiteral>(expression)) { return literal(Literal::string(text->value)); }
  if (auto boolean = get<BooleanLiteral>(expression)) {
    return binary(Op::EQUAL, literal(Literal{1}), literal(Literal{int(boolean->value)}));
  }
  if (auto unary = get<UnaryExpr>(expression)) {
    if (unary->op == UnaryOp::minus) {
      return emit(make(BinaryExpr{BinaryOp::subtract, make(NumberLiteral{"0"}), unary->operand}));
    }
    Value child = emit(unary->operand);
    return unary->op == UnaryOp::logical_not
             ? std::make_shared<UnaryExpression>(UnaryOperator::LOGICAL_NOT, child)
             : child;
  }
  if (auto node = get<BinaryExpr>(expression)) {
    Value first = emit(node->left);
    Op op;
    switch (node->op) {
      case BinaryOp::add: op = Op::ADD; break;
      case BinaryOp::subtract: op = Op::SUB; break;
      case BinaryOp::multiply: op = Op::MUL; break;
      case BinaryOp::divide: op = Op::DIV; break;
      case BinaryOp::equal: op = Op::EQUAL; break;
      case BinaryOp::not_equal: op = Op::NOT_EQUAL; break;
      case BinaryOp::less: op = Op::LESS; break;
      case BinaryOp::less_equal: op = Op::LESS_EQUAL; break;
      case BinaryOp::greater: op = Op::GREATER; break;
      case BinaryOp::greater_equal: op = Op::GREATER_EQUAL; break;
      case BinaryOp::logical_and: op = Op::LOGICAL_AND; break;
      case BinaryOp::logical_or: op = Op::LOGICAL_OR; break;
      case BinaryOp::like: return like(first, get<StringLiteral>(node->right));
      case BinaryOp::modulo: throw NotImplementedError{"SQL modulo is not implemented"};
      default: throw NotImplementedError{"Unsupported SQL binary operator"};
    }
    Value second  = emit(node->right);
    Type original = first->type();
    match_literal(node->left, first, second->type(), node->op);
    match_literal(node->right, second, original, node->op);
    coerce(first, second, node->op);
    return binary(op, first, second);
  }
  if (auto in = get<InExpr>(expression); in && std::holds_alternative<Expressions>(in->choices)) {
    Value result;
    for (auto const& choice : std::get<Expressions>(in->choices)) {
      Value test = emit(make(BinaryExpr{BinaryOp::equal, in->operand, choice}));
      result     = result ? binary(Op::LOGICAL_OR, result, test) : test;
    }
    if (result) { return result; }
  }
  if (auto test = get<IsNullExpr>(expression)) {
    return std::make_shared<UnaryExpression>(
      test->negated ? UnaryOperator::IS_NOT_NULL : UnaryOperator::IS_NULL, emit(test->operand));
  }
  if (auto cast = get<CastExpr>(expression)) {
    if (cast->type_name == "date" && get<StringLiteral>(cast->operand)) {
      return date_literal(get<StringLiteral>(cast->operand)->value);
    }
    Value child = emit(cast->operand);
    if (cast->type_name == "double") {
      return std::make_shared<CastExpression>(child, Type{Type::FLOAT64});
    }
    if (cast->type_name == "date" && child->type().type_id() == Type::DATE) { return child; }
    throw NotImplementedError{"SQL CAST to " + cast->type_name + " is not implemented"};
  }
  if (auto call = get<FunctionCall>(expression)) {
    if (call->distinct) { throw std::invalid_argument{"DISTINCT is only valid in an aggregate"}; }
    auto const& args = call->arguments;
    if (call->name == "year" && args.size() == 1) {
      return std::make_shared<UnaryExpression>(UnaryOperator::YEAR, emit(args[0]));
    }
    if ((call->name == "substr" || call->name == "substring") && args.size() == 3) {
      auto bound = [](Expr const& arg) {
        auto number = get<NumberLiteral>(arg);
        if (!number) { throw NotImplementedError{"SUBSTRING requires integer literal bounds"}; }
        auto value = parse_int32(number->text);
        if (!value) { throw std::invalid_argument{"SUBSTRING bounds must be INT32 integers"}; }
        return *value;
      };
      int32_t const start  = bound(args[1]);
      int32_t const length = bound(args[2]);
      if (start < 1 || !std::in_range<uint16_t>(length)) {
        throw std::invalid_argument{
          "SUBSTRING start must be at least 1 and length must be 0 to 65535"};
      }
      return std::make_shared<SubstringExpression>(emit(args[0]), start, length);
    }
    throw NotImplementedError{"Unsupported SQL function " + call->name};
  }
  if (auto choice = get<CaseExpr>(expression)) {
    Expressions children;
    for (auto const& branch : choice->branches) {
      children.push_back(branch.second);
    }
    children.push_back(choice->otherwise);
    Values results;
    for (auto const& child : children) {
      results.push_back(emit(child));
    }
    if (std::ranges::any_of(
          results, [](Value const& value) { return value->type().type_id() == Type::INT64; })) {
      for (size_t branch = 0; branch < results.size(); ++branch) {
        match_literal(children[branch], results[branch], Type{Type::INT64}, std::nullopt);
      }
    }
    Value result = results.back();
    for (size_t branch = choice->branches.size(); branch-- > 0;) {
      Value value = results[branch];
      coerce(value, result);
      result =
        std::make_shared<IfThenElseExpression>(emit(choice->branches[branch].first), value, result);
    }
    return result;
  }
  throw NotImplementedError{"Unsupported SQL expression"};
}
}  // namespace dbcompiler::sql::detail
