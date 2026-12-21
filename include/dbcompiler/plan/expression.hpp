/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/error.hpp>
#include <dbcompiler/types.hpp>

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace dbcompiler {

class LiteralExpression;
class ColumnRefExpression;
class BinaryExpression;
class CastExpression;
class IfThenElseExpression;
class UnaryExpression;
class SubstringExpression;
class StringMatchExpression;

/**
 * @brief ExpressionVisitor interface for traversing expression ASTs.
 *
 * Concrete emitters (e.g. an LLVM IR emitter or a CUDA source emitter) inherit from this
 * and implement one `visit` overload per node type.
 */
class ExpressionVisitor {
 public:
  virtual ~ExpressionVisitor()                     = default;
  virtual void visit(LiteralExpression const&)     = 0;
  virtual void visit(ColumnRefExpression const&)   = 0;
  virtual void visit(BinaryExpression const&)      = 0;
  virtual void visit(CastExpression const&)        = 0;
  virtual void visit(IfThenElseExpression const&)  = 0;
  virtual void visit(UnaryExpression const&)       = 0;
  virtual void visit(SubstringExpression const&)   = 0;
  virtual void visit(StringMatchExpression const&) = 0;
};

/**
 * @brief Base class for expression AST nodes.
 *
 * Nodes are immutable once constructed. Children are held as `shared_ptr<Expression const>`
 * so subtrees can be shared across plans without deep-copying.
 */
class Expression {
 public:
  virtual ~Expression() = default;
  [[nodiscard]] DataType type() const { return type_; }
  virtual void accept(ExpressionVisitor& visitor) const = 0;

 protected:
  explicit Expression(DataType type) : type_{type} {}

 private:
  DataType const type_;
};

namespace detail {

/** Returns an expression child after enforcing the AST's non-null child invariant. */
[[nodiscard]] inline Expression const& checked_expression_child(
  std::shared_ptr<Expression const> const& child, char const* child_description)
{
  if (child == nullptr) { throw LogicError{std::string{child_description} + " must not be null"}; }
  return *child;
}

}  // namespace detail

/**
 * @brief Typed scalar literal.
 *
 * Supports INT32 (primary ctor) and the named factories for INT64, DATE, DECIMAL64, and STRING.
 * The DATE value is days since the Unix epoch; the DECIMAL64 raw integer multiplied by
 * 10^-scale is the represented value, with the scale carried on the literal's `DataType`.
 * Each typed accessor throws `LogicError` when called on a literal of a different type.
 */
class LiteralExpression : public Expression {
 public:
  /// INT32 literal. Existing call sites use this ctor; non-INT32 literals go through the
  /// named factories below.
  explicit LiteralExpression(int32_t value) : Expression{DataType{DataType::INT32}}, value_{value}
  {
  }

  /// Constructs an INT64 literal.
  [[nodiscard]] static LiteralExpression int64(int64_t value)
  { return LiteralExpression{DataType{DataType::INT64}, value}; }

  /// Constructs a DATE literal storing days since the Unix epoch (1970-01-01).
  [[nodiscard]] static LiteralExpression date(int32_t days_since_epoch)
  { return LiteralExpression{DataType{DataType::DATE}, days_since_epoch}; }

  /// Constructs a DECIMAL64 literal. The represented value equals `raw_value * 10^-scale`;
  /// callers must encode the scale explicitly (no implicit rescale in v1). Example: 24.00 as
  /// DECIMAL(_, scale=2) is `decimal64(2400, 2)`.
  [[nodiscard]] static LiteralExpression decimal64(int64_t raw_value, int32_t scale)
  { return LiteralExpression{DataType{DataType::DECIMAL64, scale}, raw_value}; }

  /// Constructs a STRING literal. Values must fit the StringView representation's uint16 length.
  [[nodiscard]] static LiteralExpression string(std::string value)
  {
    DBCOMPILER_EXPECTS(value.size() <= std::numeric_limits<uint16_t>::max(),
                       "STRING literal exceeds the maximum representable length");
    return LiteralExpression{DataType{DataType::STRING}, std::move(value)};
  }

  /// Returns the INT32 value. Throws if this literal is not INT32-typed.
  [[nodiscard]] int32_t value() const
  {
    DBCOMPILER_EXPECTS(type().type_id() == DataType::INT32,
                       "LiteralExpression::value() called on a non-INT32 literal");
    return std::get<int32_t>(value_);
  }

  /// Returns the INT64 value. Throws if this literal is not INT64-typed.
  [[nodiscard]] int64_t int64_value() const
  {
    DBCOMPILER_EXPECTS(type().type_id() == DataType::INT64,
                       "LiteralExpression::int64_value() called on a non-INT64 literal");
    return std::get<int64_t>(value_);
  }

  /// Returns the days-since-epoch value of a DATE literal. Throws if this literal is not
  /// DATE-typed.
  [[nodiscard]] int32_t date_value() const
  {
    DBCOMPILER_EXPECTS(type().type_id() == DataType::DATE,
                       "LiteralExpression::date_value() called on a non-DATE literal");
    return std::get<int32_t>(value_);
  }

  /// Returns the raw int64 value of a DECIMAL64 literal. The associated scale is on
  /// `type()`. Throws if this literal is not DECIMAL64-typed.
  [[nodiscard]] int64_t decimal64_value() const
  {
    DBCOMPILER_EXPECTS(type().type_id() == DataType::DECIMAL64,
                       "LiteralExpression::decimal64_value() called on a non-DECIMAL64 literal");
    return std::get<int64_t>(value_);
  }

  /// Returns the bytes of a STRING literal. Throws if this literal is not STRING-typed.
  [[nodiscard]] std::string const& string_value() const
  {
    DBCOMPILER_EXPECTS(type().type_id() == DataType::STRING,
                       "LiteralExpression::string_value() called on a non-STRING literal");
    return std::get<std::string>(value_);
  }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

 private:
  LiteralExpression(DataType type, std::variant<int32_t, int64_t, std::string> value)
    : Expression{type}, value_{std::move(value)}
  {
  }

  std::variant<int32_t, int64_t, std::string> value_;
};

/**
 * @brief Identifies the input read by a column reference inside a join residual predicate.
 *
 * Ordinary expressions and equality keys use `unscoped`. Every column reference in a join
 * residual must explicitly select `left` or `right` so positional indices cannot silently bind to
 * the wrong input schema.
 */
enum class ExpressionInputSide : int32_t { unscoped, left, right };

/**
 * @brief Reference to an input column by zero-based index.
 *
 * The column's data type is supplied at construction since the AST does not own the
 * input schema. Construction-time validation that `column_idx` is in range is the
 * caller's responsibility.
 */
class ColumnRefExpression : public Expression {
 public:
  ColumnRefExpression(SizeType column_idx,
                      DataType column_type,
                      ExpressionInputSide input_side = ExpressionInputSide::unscoped)
    : Expression{column_type}, column_idx_{column_idx}, input_side_{input_side}
  {
  }

  [[nodiscard]] SizeType column_idx() const { return column_idx_; }

  [[nodiscard]] ExpressionInputSide input_side() const { return input_side_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

 private:
  SizeType column_idx_;
  ExpressionInputSide input_side_;
};

/**
 * @brief Binary operators supported by BinaryExpression.
 */
enum class BinaryOperator : int32_t {
  ADD,            ///< operator +
  SUB,            ///< operator -
  MUL,            ///< operator *
  DIV,            ///< operator /
  LOGICAL_AND,    ///< operator &&
  LOGICAL_OR,     ///< operator ||
  EQUAL,          ///< operator ==
  NOT_EQUAL,      ///< operator !=
  LESS,           ///< operator <
  GREATER,        ///< operator >
  LESS_EQUAL,     ///< operator <=
  GREATER_EQUAL,  ///< operator >=
  STARTS_WITH,    ///< STRING prefix test
  ENDS_WITH,      ///< STRING suffix test
};

/**
 * @brief Binary operation over two child expressions.
 *
 * Supports arithmetic (+, -, *, /), comparison (>, <, >=, <=, ==, !=), and logical (&&, ||)
 * operators. v1 assumes operand types match (no implicit promotion).
 *
 * @throw LogicError if either child is null.
 */
class BinaryExpression : public Expression {
 public:
  BinaryExpression(BinaryOperator op,
                   std::shared_ptr<Expression const> left,
                   std::shared_ptr<Expression const> right)
    : Expression{result_type(
        op,
        detail::checked_expression_child(left, "BinaryExpression left child").type(),
        detail::checked_expression_child(right, "BinaryExpression right child").type())},
      op_{op},
      left_{std::move(left)},
      right_{std::move(right)}
  {
    if (op_ == BinaryOperator::STARTS_WITH || op_ == BinaryOperator::ENDS_WITH) {
      LiteralExpression const* const pattern = dynamic_cast<LiteralExpression const*>(right_.get());
      DBCOMPILER_EXPECTS(pattern != nullptr,
                         "BinaryExpression string search requires a STRING literal pattern",
                         NotImplementedError);
    }
  }

  [[nodiscard]] BinaryOperator op() const { return op_; }

  [[nodiscard]] Expression const& left() const { return *left_; }
  [[nodiscard]] Expression const& right() const { return *right_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

  /**
   * @brief Type-checks operands and returns the operator's result type.
   *
   * Arithmetic accepts INT32, INT64, DECIMAL64, DECIMAL128, and FLOAT64 and preserves the
   * operand type ID. FLOAT64 division by zero follows IEEE rules for infinities and NaNs.
   * For both decimal widths, ADD and SUB require matching scales and preserve the scale.
   * MUL adds the scales. DIV subtracts the right scale from the left and truncates toward zero.
   *
   * Comparisons accept the arithmetic types and DATE and return BOOL. Equality and inequality
   * also accept STRING. Decimal comparisons require matching scales.
   *
   * STARTS_WITH and ENDS_WITH require two STRING operands. The constructor additionally
   * requires the right child to be a literal, which cannot be determined from its `DataType`.
   *
   * Logical AND/OR returns BOOL and requires non-nullable BOOL operands.
   *
   * Both operands must have the same type ID. Only FLOAT64 arithmetic and comparisons accept
   * nullable operands and return a nullable result if either operand is nullable. Comparisons
   * with NaN return false except for NOT_EQUAL.
   *
   * @throw LogicError for mismatched operand types, incompatible scales, or scale overflow.
   * @throw NotImplementedError for unsupported operand types or nullability.
   */
  [[nodiscard]] static DataType result_type(BinaryOperator op, DataType lhs_type, DataType rhs_type)
  {
    DataType::TypeId const lhs_id = lhs_type.type_id();
    DataType::TypeId const rhs_id = rhs_type.type_id();
    bool const nullable           = lhs_type.nullable() || rhs_type.nullable();
    DBCOMPILER_EXPECTS(!nullable || (lhs_id == DataType::FLOAT64 && rhs_id == DataType::FLOAT64),
                       "Only FLOAT64 arithmetic and comparisons support nullable operands",
                       NotImplementedError);
    switch (op) {
      case BinaryOperator::LOGICAL_AND:
      case BinaryOperator::LOGICAL_OR:
        DBCOMPILER_EXPECTS(lhs_id == DataType::BOOL && rhs_id == DataType::BOOL,
                           "BinaryExpression LOGICAL_AND/LOGICAL_OR requires BOOL operands");
        return DataType{DataType::BOOL};
      case BinaryOperator::ADD:
      case BinaryOperator::SUB:
      case BinaryOperator::MUL:
      case BinaryOperator::DIV: {
        DBCOMPILER_EXPECTS(lhs_id == rhs_id,
                           "BinaryExpression arithmetic requires matching operand types");
        DBCOMPILER_EXPECTS(
          lhs_id == DataType::INT32 || lhs_id == DataType::INT64 || lhs_id == DataType::DECIMAL64 ||
            lhs_id == DataType::FLOAT64 || lhs_id == DataType::DECIMAL128,
          "BinaryExpression arithmetic supports INT32, INT64, DECIMAL64, DECIMAL128, and FLOAT64",
          NotImplementedError);
        if (lhs_id == DataType::DECIMAL64 || lhs_id == DataType::DECIMAL128) {
          int32_t const lhs_scale = lhs_type.scale();
          int32_t const rhs_scale = rhs_type.scale();
          switch (op) {
            case BinaryOperator::ADD:
            case BinaryOperator::SUB:
              DBCOMPILER_EXPECTS(lhs_scale == rhs_scale,
                                 "Decimal ADD/SUB requires matching scales. Rescale explicitly.");
              return DataType{lhs_id, lhs_scale};
            case BinaryOperator::MUL: {
              // Compute in int64 so signed-int overflow can't happen during the add, then
              // validate the result fits back into the int32 scale slot on DataType.
              int64_t const result_scale = int64_t{lhs_scale} + int64_t{rhs_scale};
              DBCOMPILER_EXPECTS(result_scale >= INT32_MIN && result_scale <= INT32_MAX,
                                 "Decimal MUL result scale overflows int32");
              return DataType{lhs_id, static_cast<int32_t>(result_scale)};
            }
            case BinaryOperator::DIV: {
              // Raw integer sdiv: result scale = lhs_scale - rhs_scale, truncated toward zero
              // (FLOOR for non-negative operands). This drops fractional precision when the
              // quotient is not integer-aligned (e.g. 0.2400 / 5.00 -> 0.04, not 0.048); callers
              // that need more fractional digits must rescale the numerator beforehand. For AVG
              // (sum / count, count being DECIMAL/INT scale 0) the result scale equals the
              // numerator's scale.
              int64_t const result_scale = int64_t{lhs_scale} - int64_t{rhs_scale};
              DBCOMPILER_EXPECTS(result_scale >= INT32_MIN && result_scale <= INT32_MAX,
                                 "Decimal DIV result scale overflows int32");
              return DataType{lhs_id, static_cast<int32_t>(result_scale)};
            }
            default: break;  // unreachable
          }
        }
        return lhs_type.with_nullability(nullable);
      }
      case BinaryOperator::EQUAL:
      case BinaryOperator::NOT_EQUAL:
        DBCOMPILER_EXPECTS(lhs_id == rhs_id,
                           "BinaryExpression comparison requires matching operand types");
        DBCOMPILER_EXPECTS(lhs_id == DataType::INT32 || lhs_id == DataType::INT64 ||
                             lhs_id == DataType::DATE || lhs_id == DataType::DECIMAL64 ||
                             lhs_id == DataType::DECIMAL128 || lhs_id == DataType::FLOAT64 ||
                             lhs_id == DataType::STRING,
                           "BinaryExpression equality and inequality support INT32, INT64, "
                           "DATE, DECIMAL64, DECIMAL128, FLOAT64, and STRING",
                           NotImplementedError);
        if (lhs_id == DataType::DECIMAL64 || lhs_id == DataType::DECIMAL128) {
          DBCOMPILER_EXPECTS(lhs_type.scale() == rhs_type.scale(),
                             "Decimal comparison requires matching scales");
        }
        return DataType{DataType::BOOL, nullable};
      case BinaryOperator::GREATER:
      case BinaryOperator::LESS:
      case BinaryOperator::GREATER_EQUAL:
      case BinaryOperator::LESS_EQUAL:
        DBCOMPILER_EXPECTS(lhs_id == rhs_id,
                           "BinaryExpression comparison requires matching operand types");
        DBCOMPILER_EXPECTS(lhs_id == DataType::INT32 || lhs_id == DataType::INT64 ||
                             lhs_id == DataType::DATE || lhs_id == DataType::DECIMAL64 ||
                             lhs_id == DataType::DECIMAL128 || lhs_id == DataType::FLOAT64,
                           "Ordered BinaryExpression comparisons support INT32, INT64, DATE, "
                           "DECIMAL64, DECIMAL128, and FLOAT64",
                           NotImplementedError);
        if (lhs_id == DataType::DECIMAL64 || lhs_id == DataType::DECIMAL128) {
          DBCOMPILER_EXPECTS(lhs_type.scale() == rhs_type.scale(),
                             "Decimal comparison requires matching scales");
        }
        return DataType{DataType::BOOL, nullable};
      case BinaryOperator::STARTS_WITH:
      case BinaryOperator::ENDS_WITH: {
        DBCOMPILER_EXPECTS(lhs_id == DataType::STRING && rhs_id == DataType::STRING,
                           "BinaryExpression string search requires STRING operands");
        return DataType{DataType::BOOL};
      }
    }
    return lhs_type;  // unreachable; silences -Wreturn-type
  }

 private:
  BinaryOperator op_;
  std::shared_ptr<Expression const> left_;
  std::shared_ptr<Expression const> right_;
};

/**
 * @brief Converts an expression between supported numeric types.
 *
 * Increasing a decimal scale multiplies the stored integer by a power of ten without checking
 * for value overflow. Decreasing the scale divides by a power of ten and truncates toward zero.
 *
 * @throw LogicError if the child is null.
 */
class CastExpression : public Expression {
 public:
  CastExpression(std::shared_ptr<Expression const> child, DataType target_type)
    : Expression{result_type(detail::checked_expression_child(child, "CastExpression child").type(),
                             target_type)},
      child_{std::move(child)}
  {
  }

  [[nodiscard]] Expression const& child() const { return *child_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

  /**
   * @brief Type-checks a cast and returns its result type.
   *
   * INT64 accepts INT32 or INT64. DECIMAL64 accepts either integer type or DECIMAL64.
   * DECIMAL128 accepts either integer or decimal width. Integers have scale zero. Decimal
   * conversions may change the scale by at most 18 places in either direction.
   *
   * FLOAT64 accepts FLOAT64 or either decimal width with a scale from 0 to 18. A decimal is
   * rounded once to the nearest FLOAT64.
   * Only FLOAT64 to FLOAT64 permits nullable types. The result is nullable if either the source
   * or the requested target is nullable.
   *
   * @throw NotImplementedError for unsupported conversions or nullability.
   * @throw LogicError if the source scale or scale change is outside the supported range.
   */
  [[nodiscard]] static DataType result_type(DataType source_type, DataType target_type)
  {
    bool const nullable = source_type.nullable() || target_type.nullable();
    DBCOMPILER_EXPECTS(!nullable || (source_type.type_id() == DataType::FLOAT64 &&
                                     target_type.type_id() == DataType::FLOAT64),
                       "CastExpression permits nullable types only for FLOAT64 to FLOAT64",
                       NotImplementedError);
    DataType::TypeId const source_type_id = source_type.type_id();
    if (target_type.type_id() == DataType::FLOAT64) {
      DBCOMPILER_EXPECTS(source_type_id == DataType::DECIMAL64 ||
                           source_type_id == DataType::DECIMAL128 ||
                           source_type_id == DataType::FLOAT64,
                         "CastExpression to FLOAT64 requires decimal or FLOAT64 input",
                         NotImplementedError);
      DBCOMPILER_EXPECTS(source_type_id == DataType::FLOAT64 ||
                           (source_type.scale() >= 0 && source_type.scale() <= 18),
                         "CastExpression to FLOAT64 requires a decimal scale between 0 and 18");
      return target_type.with_nullability(nullable);
    }
    if (target_type.type_id() == DataType::INT64 &&
        (source_type_id == DataType::INT32 || source_type_id == DataType::INT64)) {
      return target_type;
    }
    DBCOMPILER_EXPECTS(
      target_type.type_id() == DataType::DECIMAL64 || target_type.type_id() == DataType::DECIMAL128,
      "CastExpression requires INT32 or INT64 input for INT64, or a decimal or FLOAT64 target",
      NotImplementedError);
    DBCOMPILER_EXPECTS(
      source_type_id == DataType::INT32 || source_type_id == DataType::INT64 ||
        (source_type_id == DataType::DECIMAL128 && target_type.type_id() == DataType::DECIMAL128) ||
        source_type_id == DataType::DECIMAL64,
      "Unsupported source type for decimal cast",
      NotImplementedError);
    int32_t const source_scale =
      (source_type_id == DataType::DECIMAL64 || source_type_id == DataType::DECIMAL128)
        ? source_type.scale()
        : int32_t{0};
    int64_t const scale_delta = int64_t{target_type.scale()} - int64_t{source_scale};
    DBCOMPILER_EXPECTS(scale_delta >= -18 && scale_delta <= 18,
                       "CastExpression decimal scale change must be between -18 and 18");
    return target_type;
  }

 private:
  std::shared_ptr<Expression const> child_;
};

/**
 * @brief Selects one of two expressions according to a Boolean condition.
 *
 * The condition must be a non-nullable BOOL. Both result expressions must have the same
 * non-nullable fixed-width type, including an identical DECIMAL64 scale. STRING is deliberately
 * excluded because selecting a StringView word without also selecting its source varlen buffer
 * would create an invalid column. LLVM lowering evaluates only the selected result expression.
 *
 * @throw LogicError if any child is null.
 */
class IfThenElseExpression : public Expression {
 public:
  IfThenElseExpression(std::shared_ptr<Expression const> condition,
                       std::shared_ptr<Expression const> then_expression,
                       std::shared_ptr<Expression const> else_expression)
    : Expression{result_type(
        detail::checked_expression_child(condition, "IfThenElseExpression condition").type(),
        detail::checked_expression_child(then_expression, "IfThenElseExpression then child").type(),
        detail::checked_expression_child(else_expression, "IfThenElseExpression else child")
          .type())},
      condition_{std::move(condition)},
      then_expression_{std::move(then_expression)},
      else_expression_{std::move(else_expression)}
  {
  }

  [[nodiscard]] Expression const& condition() const { return *condition_; }
  [[nodiscard]] Expression const& then_expression() const { return *then_expression_; }
  [[nodiscard]] Expression const& else_expression() const { return *else_expression_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

  /**
   * @brief Type-checks a conditional expression and returns its result type.
   *
   * The condition must be non-nullable BOOL. The two result types must match exactly and be a
   * supported non-nullable fixed-width type: BOOL, INT32, INT64, DATE, or DECIMAL64.
   *
   * @throw LogicError if the condition is not BOOL or the result types differ.
   * @throw NotImplementedError if the result is nullable or has an unsupported type.
   */
  [[nodiscard]] static DataType result_type(DataType condition_type,
                                            DataType then_type,
                                            DataType else_type)
  {
    DBCOMPILER_EXPECTS(condition_type == DataType{DataType::BOOL},
                       "IfThenElseExpression requires a non-nullable BOOL condition");
    DBCOMPILER_EXPECTS(then_type == else_type,
                       "IfThenElseExpression requires matching result types");
    DBCOMPILER_EXPECTS(!then_type.nullable(),
                       "IfThenElseExpression currently does not support nullable results",
                       NotImplementedError);
    DataType::TypeId const result_type_id = then_type.type_id();
    DBCOMPILER_EXPECTS(result_type_id == DataType::BOOL || result_type_id == DataType::INT32 ||
                         result_type_id == DataType::INT64 || result_type_id == DataType::DATE ||
                         result_type_id == DataType::DECIMAL64,
                       "IfThenElseExpression supports non-nullable BOOL, INT32, INT64, DATE, or "
                       "DECIMAL64 results only",
                       NotImplementedError);
    return then_type;
  }

 private:
  std::shared_ptr<Expression const> condition_;
  std::shared_ptr<Expression const> then_expression_;
  std::shared_ptr<Expression const> else_expression_;
};

/**
 * @brief Unary operators supported by UnaryExpression.
 */
enum class UnaryOperator : int32_t {
  IS_NULL,      ///< operator IS NULL
  IS_NOT_NULL,  ///< operator IS NOT NULL
  YEAR,         ///< Gregorian year extracted from a DATE
  LOGICAL_NOT,  ///< Negates a BOOL expression, preserving nullability.
};

/**
 * @brief Unary operation over a single child expression.
 *
 * NULL-testing operators (`IS NULL`, `IS NOT NULL`) return BOOL and must be applied directly to a
 * `ColumnRefExpression`. `YEAR` accepts a non-nullable DATE expression and returns INT64. Emitting
 * a NULL test over a derived expression (e.g. `(col0 + col1) IS NULL`) is not implemented.
 * `LOGICAL_NOT` negates a BOOL expression and preserves its nullability. Compilation of nullable
 * `LOGICAL_NOT` expressions is not yet implemented.
 *
 * @throw LogicError if the child is null.
 */
class UnaryExpression : public Expression {
 public:
  UnaryExpression(UnaryOperator op, std::shared_ptr<Expression const> child)
    : Expression{
        result_type(op, detail::checked_expression_child(child, "UnaryExpression child").type())},
      op_{op},
      child_{std::move(child)}
  {
  }

  [[nodiscard]] UnaryOperator op() const { return op_; }

  [[nodiscard]] Expression const& child() const { return *child_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

  /**
   * @brief Type-checks a unary operation and returns its result type.
   *
   * IS NULL and IS NOT NULL return BOOL for any operand type. Their additional requirement that
   * the operand be a direct column reference is structural and is checked when the expression is
   * compiled. YEAR requires a non-nullable DATE and returns INT64. LOGICAL_NOT requires BOOL and
   * returns BOOL with the operand's nullability.
   *
   * @throw LogicError if YEAR or LOGICAL_NOT receives an operand of the wrong type.
   * @throw NotImplementedError if YEAR receives a nullable operand.
   */
  [[nodiscard]] static DataType result_type(UnaryOperator op, DataType child_type)
  {
    switch (op) {
      case UnaryOperator::LOGICAL_NOT:
        DBCOMPILER_EXPECTS(child_type.type_id() == DataType::BOOL,
                           "UnaryExpression LOGICAL_NOT requires a BOOL operand");
        return child_type;
      case UnaryOperator::IS_NULL:
      case UnaryOperator::IS_NOT_NULL: return DataType{DataType::BOOL};
      case UnaryOperator::YEAR:
        DBCOMPILER_EXPECTS(child_type.type_id() == DataType::DATE,
                           "UnaryExpression YEAR requires a DATE operand");
        DBCOMPILER_EXPECTS(!child_type.nullable(),
                           "UnaryExpression YEAR does not support a nullable DATE operand",
                           NotImplementedError);
        return DataType{DataType::INT64};
    }
    return child_type;  // unreachable; silences -Wreturn-type
  }

 private:
  UnaryOperator op_;
  std::shared_ptr<Expression const> child_;
};

/// Strings of at most this many bytes are stored inline in their 8-byte StringView word. Longer
/// strings keep their bytes in the column's variable-length buffer. See docs/strings.md.
inline constexpr int32_t string_inline_max_bytes = 6;

/**
 * @brief Up to `length` bytes of a STRING expression, starting at a one-based position.
 *
 * This is SQL's `substring(text from start for length)`, with `start` and `length` fixed when the
 * plan is built. A start past the end of the string yields the empty string, and a length that
 * reaches past the end is clipped. The engine stores strings as bytes and counts bytes here; it has
 * no notion of multi-byte characters.
 *
 * Results with length <= string_inline_max_bytes can be compared directly. Longer results currently
 * require materialization by a computed projection and cannot be compared directly.
 */
class SubstringExpression : public Expression {
 public:
  /**
   * @brief Constructs a substring of `child`.
   *
   * @param[in] child  Non-nullable STRING expression to take bytes from.
   * @param[in] start  One-based position of the first byte, at least 1.
   * @param[in] length Maximum number of bytes, at least 0 and at most the longest string the
   *                   engine stores.
   *
   * @throw LogicError if `child` is null, not STRING, or the bounds are out of range.
   * @throw NotImplementedError if `child` is nullable.
   */
  SubstringExpression(std::shared_ptr<Expression const> child, int32_t start, int32_t length)
    : Expression{
        result_type(detail::checked_expression_child(child, "SubstringExpression child").type(),
                    start,
                    length)},
      child_{std::move(child)},
      start_{start},
      length_{length}
  {
  }

  [[nodiscard]] Expression const& child() const { return *child_; }

  /// One-based position of the first byte.
  [[nodiscard]] int32_t start() const { return start_; }

  /// Maximum number of bytes in the result.
  [[nodiscard]] int32_t length() const { return length_; }

  /// Whether every possible result fits inline, so the value never needs variable-length storage.
  [[nodiscard]] bool result_always_inline() const { return length_ <= string_inline_max_bytes; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

  /**
   * @brief Type-checks a substring and returns its result type, which is always STRING.
   *
   * @throw LogicError if `child_type` is not STRING, `start` is below 1, or `length` is negative
   *        or exceeds the engine's maximum string length.
   * @throw NotImplementedError if `child_type` is nullable.
   */
  [[nodiscard]] static DataType result_type(DataType child_type, int32_t start, int32_t length)
  {
    DBCOMPILER_EXPECTS(child_type.type_id() == DataType::STRING,
                       "SubstringExpression requires a STRING operand");
    DBCOMPILER_EXPECTS(!child_type.nullable(),
                       "SubstringExpression does not support a nullable operand",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(start >= 1, "SubstringExpression start is one-based and must be at least 1");
    DBCOMPILER_EXPECTS(length >= 0 && length <= max_string_bytes,
                       "SubstringExpression length must be between 0 and 65535");
    return DataType{DataType::STRING};
  }

 private:
  /// The StringView word stores the length in 16 bits.
  static constexpr int32_t max_string_bytes = 65535;

  std::shared_ptr<Expression const> child_;
  int32_t start_;
  int32_t length_;
};

/**
 * @brief Matches literal byte sequences in order, allowing any bytes before, between, or after.
 *
 * Segments {"A", "B", "C"} represent LIKE `%A%B%C%`. A single segment represents CONTAINS.
 * Matching is case-sensitive. Percent signs and underscores inside segments are literal bytes.
 * Each segment must start at or after the previous match ends, so adjacent matches are accepted
 * and overlapping matches are not. Empty segments consume no bytes. An empty list, or a list of
 * empty segments, matches every non-null string. The BOOL result preserves the child's nullability.
 */
class StringMatchExpression : public Expression {
 public:
  /**
   * @brief Constructs an ordered search over a STRING child and fixed literal segments.
   *
   * @throw LogicError if the child is null or is not STRING.
   */
  StringMatchExpression(std::shared_ptr<Expression const> child, std::vector<std::string> segments)
    : Expression{
        result_type(detail::checked_expression_child(child, "StringMatchExpression child").type())},
      child_{std::move(child)},
      segments_{std::move(segments)}
  {
  }

  [[nodiscard]] Expression const& child() const { return *child_; }
  [[nodiscard]] std::vector<std::string> const& segments() const { return segments_; }
  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

  /// Validates the operand and returns BOOL with the operand's nullability.
  [[nodiscard]] static DataType result_type(DataType child_type)
  {
    DBCOMPILER_EXPECTS(child_type.type_id() == DataType::STRING,
                       "StringMatchExpression requires a STRING operand");
    return DataType{DataType::BOOL, child_type.nullable()};
  }

 private:
  std::shared_ptr<Expression const> child_;
  std::vector<std::string> segments_;
};

/**
 * @brief Adapter for visitors that recognize selected expression node shapes.
 *
 * Every visit overload does nothing and composite nodes do not visit their children. Derive from
 * this class for probes that inspect only the root node, overriding the expression types they
 * recognize.
 *
 * Visitors that must handle every expression type should implement `ExpressionVisitor` directly
 * so adding a new type fails compilation until its behavior is defined.
 */
class NoOpExpressionVisitor : public ExpressionVisitor {
 public:
  void visit(LiteralExpression const&) override {}
  void visit(ColumnRefExpression const&) override {}
  void visit(BinaryExpression const&) override {}
  void visit(CastExpression const&) override {}
  void visit(IfThenElseExpression const&) override {}
  void visit(UnaryExpression const&) override {}
  void visit(SubstringExpression const&) override {}
  void visit(StringMatchExpression const&) override {}
};

/**
 * @brief Base visitor that recursively walks an expression tree.
 *
 * Composite-node handlers visit their children in expression order. Override the leaf handlers to
 * inspect matching nodes anywhere in the tree. Overriding a composite-node handler replaces its
 * default traversal, so an override that should continue into the node's children must call the
 * corresponding `RecursiveExpressionVisitor::visit` overload.
 *
 * This class implements every `ExpressionVisitor` overload directly so adding a new expression
 * type fails compilation until its traversal behavior is defined.
 */
class RecursiveExpressionVisitor : public ExpressionVisitor {
 public:
  void visit(LiteralExpression const&) override {}
  void visit(ColumnRefExpression const&) override {}

  void visit(BinaryExpression const& binary) override
  {
    binary.left().accept(*this);
    binary.right().accept(*this);
  }

  void visit(CastExpression const& cast) override { cast.child().accept(*this); }

  void visit(IfThenElseExpression const& conditional) override
  {
    conditional.condition().accept(*this);
    conditional.then_expression().accept(*this);
    conditional.else_expression().accept(*this);
  }

  void visit(UnaryExpression const& unary) override { unary.child().accept(*this); }

  void visit(SubstringExpression const& substring) override { substring.child().accept(*this); }
  void visit(StringMatchExpression const& match) override { match.child().accept(*this); }
};

}  // namespace dbcompiler
