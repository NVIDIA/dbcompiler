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
#include <dbcompiler/types.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <variant>

namespace dbcompiler {

class LiteralExpression;
class ColumnRefExpression;
class BinaryExpression;
class UnaryExpression;

/**
 * @brief ExpressionVisitor interface for traversing expression ASTs.
 *
 * Concrete emitters (e.g. an LLVM IR emitter or a CUDA source emitter) inherit from this
 * and implement one `visit` overload per node type.
 */
class ExpressionVisitor {
 public:
  virtual ~ExpressionVisitor()                   = default;
  virtual void visit(LiteralExpression const&)   = 0;
  virtual void visit(ColumnRefExpression const&) = 0;
  virtual void visit(BinaryExpression const&)    = 0;
  virtual void visit(UnaryExpression const&)     = 0;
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

/**
 * @brief Typed scalar literal.
 *
 * Supports INT32 (primary ctor) and the named factories for INT64, DATE, and DECIMAL64.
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

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

 private:
  LiteralExpression(DataType type, std::variant<int32_t, int64_t> value)
    : Expression{type}, value_{value}
  {
  }

  std::variant<int32_t, int64_t> value_;
};

/**
 * @brief Reference to an input column by zero-based index.
 *
 * The column's data type is supplied at construction since the AST does not own the
 * input schema. Construction-time validation that `column_idx` is in range is the
 * caller's responsibility.
 */
class ColumnRefExpression : public Expression {
 public:
  ColumnRefExpression(SizeType column_idx, DataType column_type)
    : Expression{column_type}, column_idx_{column_idx}
  {
  }

  [[nodiscard]] SizeType column_idx() const { return column_idx_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

 private:
  SizeType column_idx_;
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
};

/**
 * @brief Binary operation over two child expressions.
 *
 * Supports arithmetic (+, -, *, /), comparison (>, <, >=, <=, ==, !=), and logical (&&, ||)
 * operators. v1 assumes operand types match (no implicit promotion).
 */
class BinaryExpression : public Expression {
 public:
  BinaryExpression(BinaryOperator op,
                   std::shared_ptr<Expression const> left,
                   std::shared_ptr<Expression const> right)
    : Expression{validate_and_compute_type(op, *left, *right)},
      op_{op},
      left_{std::move(left)},
      right_{std::move(right)}
  {
  }

  [[nodiscard]] BinaryOperator op() const { return op_; }

  [[nodiscard]] Expression const& left() const { return *left_; }
  [[nodiscard]] Expression const& right() const { return *right_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

 private:
  /**
   * @brief Type-checks operands and returns the operator's result type.
   *
   * Arithmetic accepts INT32 / INT64 / DECIMAL64. INT32 and INT64 return the operand type.
   * DECIMAL64 derives a result scale per op: ADD/SUB require matching scales and preserve them; MUL
   * sums the operand scales; DIV subtracts them (result scale = lhs_scale - rhs_scale) and
   * truncates toward zero -- both computed in int64 and checked to fit the int32 scale slot.
   * Comparison additionally accepts DATE and returns BOOL; DECIMAL64 comparison requires matching
   * scales. Logical AND/OR returns BOOL and requires BOOL operands. In every category both operands
   * must be non-nullable and share the same `type_id`. Throws LogicError on type / scale mismatch
   * or scale overflow, and NotImplementedError when the operand type is well-formed but v1 does not
   * yet support it (e.g. nullable operands, FLOAT*, STRING, DATE arithmetic).
   */
  static DataType validate_and_compute_type(BinaryOperator op,
                                            Expression const& lhs,
                                            Expression const& rhs)
  {
    auto const lhs_id = lhs.type().type_id();
    auto const rhs_id = rhs.type().type_id();
    DBCOMPILER_EXPECTS(!lhs.type().nullable() && !rhs.type().nullable(),
                       "BinaryExpression currently does not support nullable operands",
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
          lhs_id == DataType::INT32 || lhs_id == DataType::INT64 || lhs_id == DataType::DECIMAL64,
          "v1 BinaryExpression arithmetic only supports "
          "INT32 / INT64 / DECIMAL64 operands",
          NotImplementedError);
        if (lhs_id == DataType::DECIMAL64) {
          auto const lhs_scale = lhs.type().scale();
          auto const rhs_scale = rhs.type().scale();
          switch (op) {
            case BinaryOperator::ADD:
            case BinaryOperator::SUB:
              DBCOMPILER_EXPECTS(lhs_scale == rhs_scale,
                                 "BinaryExpression ADD/SUB on DECIMAL64 requires matching scales; "
                                 "callers must rescale explicitly (no implicit promotion in v1)");
              return DataType{DataType::DECIMAL64, lhs_scale};
            case BinaryOperator::MUL: {
              // Compute in int64 so signed-int overflow can't happen during the add, then
              // validate the result fits back into the int32 scale slot on DataType.
              int64_t const result_scale = int64_t{lhs_scale} + int64_t{rhs_scale};
              DBCOMPILER_EXPECTS(result_scale >= INT32_MIN && result_scale <= INT32_MAX,
                                 "DECIMAL64 MUL result scale overflows int32");
              return DataType{DataType::DECIMAL64, static_cast<int32_t>(result_scale)};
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
                                 "DECIMAL64 DIV result scale overflows int32");
              return DataType{DataType::DECIMAL64, static_cast<int32_t>(result_scale)};
            }
            default: break;  // unreachable
          }
        }
        return lhs.type();
      }
      case BinaryOperator::GREATER:
      case BinaryOperator::LESS:
      case BinaryOperator::GREATER_EQUAL:
      case BinaryOperator::LESS_EQUAL:
      case BinaryOperator::EQUAL:
      case BinaryOperator::NOT_EQUAL:
        DBCOMPILER_EXPECTS(lhs_id == rhs_id,
                           "BinaryExpression comparison requires matching operand types");
        DBCOMPILER_EXPECTS(lhs_id == DataType::INT32 || lhs_id == DataType::INT64 ||
                             lhs_id == DataType::DATE || lhs_id == DataType::DECIMAL64,
                           "v1 BinaryExpression comparison only supports "
                           "INT32 / INT64 / DATE / DECIMAL64",
                           NotImplementedError);
        if (lhs_id == DataType::DECIMAL64) {
          DBCOMPILER_EXPECTS(lhs.type().scale() == rhs.type().scale(),
                             "BinaryExpression comparison on DECIMAL64 requires matching scales");
        }
        return DataType{DataType::BOOL};
    }
    return lhs.type();  // unreachable; silences -Wreturn-type
  }

  BinaryOperator op_;
  std::shared_ptr<Expression const> left_;
  std::shared_ptr<Expression const> right_;
};

/**
 * @brief Unary operators supported by UnaryExpression.
 */
enum class UnaryOperator : int32_t {
  IS_NULL,      ///< operator IS NULL
  IS_NOT_NULL,  ///< operator IS NOT NULL
};

/**
 * @brief Unary operation over a single child expression.
 *
 * v1 only supports NULL-testing operators (`IS NULL`, `IS NOT NULL`); both must be
 * applied directly to a `ColumnRefExpression`. Emitting `IS NULL` over a derived expression
 * (e.g. `(col0 + col1) IS NULL`) is not implemented in v1 and the LLVM emitter throws
 * `NotImplementedError` for that case. The result is always `BOOL`.
 */
class UnaryExpression : public Expression {
 public:
  UnaryExpression(UnaryOperator op, std::shared_ptr<Expression const> child)
    : Expression{DataType{DataType::BOOL}}, op_{op}, child_{std::move(child)}
  {
  }

  [[nodiscard]] UnaryOperator op() const { return op_; }

  [[nodiscard]] Expression const& child() const { return *child_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

 private:
  UnaryOperator op_;
  std::shared_ptr<Expression const> child_;
};

}  // namespace dbcompiler
