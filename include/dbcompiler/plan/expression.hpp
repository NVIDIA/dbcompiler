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

namespace dbcompiler {

class Literal;
class ColumnRef;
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
  virtual ~ExpressionVisitor()                = default;
  virtual void visit(Literal const&)          = 0;
  virtual void visit(ColumnRef const&)        = 0;
  virtual void visit(BinaryExpression const&) = 0;
  virtual void visit(UnaryExpression const&)  = 0;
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
 * @brief Integer literal. v1 only supports INT32 values.
 */
class Literal : public Expression {
 public:
  explicit Literal(int32_t value) : Expression{DataType{DataType::INT32}}, value_{value} {}

  [[nodiscard]] int32_t value() const { return value_; }

  void accept(ExpressionVisitor& visitor) const override { visitor.visit(*this); }

 private:
  int32_t value_;
};

/**
 * @brief Reference to an input column by zero-based index.
 *
 * The column's data type is supplied at construction since the AST does not own the
 * input schema. Construction-time validation that `column_idx` is in range is the
 * caller's responsibility.
 */
class ColumnRef : public Expression {
 public:
  ColumnRef(SizeType column_idx, DataType column_type)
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
   * Arithmetic ops return the left operand's type; comparison and logical ops return
   * `BOOL`. Comparison/arithmetic require matching INT32 operands; logical ops require
   * BOOL operands. Throws so malformed ASTs are rejected before any emitter sees them.
   */
  static DataType validate_and_compute_type(BinaryOperator op,
                                            Expression const& lhs,
                                            Expression const& rhs)
  {
    auto const lhs_id = lhs.type().type_id();
    auto const rhs_id = rhs.type().type_id();
    switch (op) {
      case BinaryOperator::LOGICAL_AND:
      case BinaryOperator::LOGICAL_OR:
        DBCOMPILER_EXPECTS(lhs_id == DataType::BOOL && rhs_id == DataType::BOOL,
                           "BinaryExpression LOGICAL_AND/LOGICAL_OR requires BOOL operands");
        return DataType{DataType::BOOL};
      case BinaryOperator::ADD:
      case BinaryOperator::SUB:
      case BinaryOperator::MUL:
      case BinaryOperator::DIV:
        DBCOMPILER_EXPECTS(lhs_id == DataType::INT32 && rhs_id == DataType::INT32,
                           "v1 BinaryExpression arithmetic/comparison requires INT32 operands",
                           NotImplementedError);
        return lhs.type();
      case BinaryOperator::GREATER:
      case BinaryOperator::LESS:
      case BinaryOperator::GREATER_EQUAL:
      case BinaryOperator::LESS_EQUAL:
      case BinaryOperator::EQUAL:
      case BinaryOperator::NOT_EQUAL:
        DBCOMPILER_EXPECTS(lhs_id == DataType::INT32 && rhs_id == DataType::INT32,
                           "v1 BinaryExpression arithmetic/comparison requires INT32 operands",
                           NotImplementedError);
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
 * applied directly to a `ColumnRef`. Emitting `IS NULL` over a derived expression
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
