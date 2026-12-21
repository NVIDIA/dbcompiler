/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace dbcompiler::sql {

struct Expression;
struct Query;
using Expr        = std::shared_ptr<Expression const>;
using Subquery    = std::shared_ptr<Query const>;
using Names       = std::vector<std::string>;
using Expressions = std::vector<Expr>;

struct BoundColumn {
  // Each field owns a distinct node. References to that field share its pointer.
  auto operator<=>(BoundColumn const&) const = default;
};
struct ColumnRef {
  Names parts;
  auto operator<=>(ColumnRef const&) const = default;
};
struct NumberLiteral {
  std::string text;  ///< Preserve the original decimal scale and exponent for the binder.
  auto operator<=>(NumberLiteral const&) const = default;
};
struct StringLiteral {
  std::string value;
  auto operator<=>(StringLiteral const&) const = default;
};
struct BooleanLiteral {
  bool value;
  auto operator<=>(BooleanLiteral const&) const = default;
};
struct NullLiteral {
  auto operator<=>(NullLiteral const&) const = default;
};
struct Wildcard {
  Names qualifier;
  auto operator<=>(Wildcard const&) const = default;
};
enum class UnaryOp { plus, minus, logical_not };
enum class BinaryOp {
  add,
  subtract,
  multiply,
  divide,
  modulo,
  equal,
  not_equal,
  less,
  less_equal,
  greater,
  greater_equal,
  logical_and,
  logical_or,
  like
};

struct UnaryExpr {
  UnaryOp op;
  Expr operand;
  auto operator<=>(UnaryExpr const&) const = default;
};
struct BinaryExpr {
  BinaryOp op;
  Expr left;
  Expr right;
  auto operator<=>(BinaryExpr const&) const = default;
};
struct FunctionCall {
  std::string name;
  Expressions arguments;
  bool distinct                               = false;
  auto operator<=>(FunctionCall const&) const = default;
};
struct CastExpr {
  Expr operand;
  std::string type_name;
  auto operator<=>(CastExpr const&) const = default;
};
struct CaseExpr {
  std::vector<std::pair<Expr, Expr>> branches;
  Expr otherwise;
  auto operator<=>(CaseExpr const&) const = default;
};
struct ScalarSubquery {
  Subquery query;
  auto operator<=>(ScalarSubquery const&) const = default;
};
struct ExistsExpr {
  Subquery query;
  auto operator<=>(ExistsExpr const&) const = default;
};
struct InExpr {
  Expr operand;
  std::variant<Expressions, Subquery> choices;
  auto operator<=>(InExpr const&) const = default;
};
struct IsNullExpr {
  Expr operand;
  bool negated;
  auto operator<=>(IsNullExpr const&) const = default;
};

/**
 * A SQL expression. Binding replaces ColumnRef nodes with BoundColumn nodes.
 * Repeated operands in BETWEEN and simple CASE share their subtree.
 */
struct Expression {
  std::variant<BoundColumn,
               ColumnRef,
               NumberLiteral,
               StringLiteral,
               BooleanLiteral,
               NullLiteral,
               Wildcard,
               UnaryExpr,
               BinaryExpr,
               FunctionCall,
               CastExpr,
               CaseExpr,
               ScalarSubquery,
               ExistsExpr,
               InExpr,
               IsNullExpr>
    value;
};

namespace detail {

/** Wrap a syntax node in an immutable expression shared by its parent nodes. */
template <class Node>
Expr make(Node node)
{ return std::make_shared<Expression>(Expression{std::move(node)}); }

}  // namespace detail

/**
 * @brief Specifies how a `Source` combines with the preceding relations in a `FROM` clause.
 *
 * `parse()` emits `none`, `inner`, `left`, `right`, `full`, and `cross`. The `semi` and `anti`
 * kinds are not parsed from SQL `JOIN` syntax and are reserved for representing subquery-lowered
 * joins.
 */
enum class JoinKind {
  /// No explicit `JOIN` clause. Used for the first `FROM` source and comma-separated sources.
  none,
  /// `INNER JOIN` or bare `JOIN`. Paired with an `ON` predicate.
  inner,
  /// `LEFT JOIN` or `LEFT OUTER JOIN`. Paired with an `ON` predicate.
  left,
  /// `RIGHT JOIN` or `RIGHT OUTER JOIN`. Paired with an `ON` predicate.
  right,
  /// `FULL JOIN` or `FULL OUTER JOIN`. Paired with an `ON` predicate.
  full,
  /// `CROSS JOIN`. Must not carry an `ON` predicate.
  cross,
  /// Semi-join keeping left rows that match at least one right row. Not emitted by `parse()`.
  semi,
  /// Anti-join keeping left rows that match no right row. Not emitted by `parse()`.
  anti,
};

/**
 * @brief One input relation in a `SELECT` statement's `FROM` clause.
 *
 * `Query::sources` stores the initial `FROM` relation followed by each comma-separated relation or
 * explicit `JOIN` item in source order. Each entry names either an unqualified table or common
 * table expression (CTE), or a parenthesized derived-table subquery, together with its optional
 * alias, column aliases, join kind, and `ON` predicate.
 */
struct Source {
  /// Unqualified table or CTE name, or a non-null derived-table `Subquery`.
  std::variant<std::string, Subquery> value;
  /// Optional relation alias (from `AS name` or bare `name`), or `std::nullopt` when omitted.
  std::optional<std::string> alias;
  /// Optional positional column aliases declared after `alias`, such as `AS t(a, b)`. Empty when
  /// omitted.
  Names columns;
  /// How this relation joins onto the preceding entries in `Query::sources`.
  JoinKind join = JoinKind::none;
  /// Join condition from the `ON` clause. Non-null for `inner`, `left`, `right`, and `full` joins,
  /// and null for `none` and `cross`.
  Expr on;
};

/**
 * @brief One sort key in an `ORDER BY` clause.
 *
 * Keys in `Query::order` are ordered from most to least significant. When the SQL text omits a
 * direction or null placement, `parse()` defaults to ascending order (`ascending == true`) and
 * nulls last (`nulls_first == false`), regardless of sort direction.
 */
struct SortKey {
  /// Non-null expression to sort by (for example, a column reference, alias, or 1-based ordinal).
  Expr expression;
  /// `true` for `ASC` or omitted direction, and `false` for `DESC`.
  bool ascending;
  /// `true` for `NULLS FIRST`, and `false` for `NULLS LAST` or omitted null placement.
  bool nulls_first;
};

/**
 * @brief One non-recursive common table expression (CTE) declared in a `WITH` clause.
 *
 * Represents a single `name [(col1, col2, ...)] AS (SELECT ...)` definition.
 */
struct CommonTable {
  /// Name introduced into the enclosing query's `FROM` scope.
  std::string name;
  /// Optional positional column aliases renaming the CTE's output columns. Empty when omitted.
  Names columns;
  /// Non-null `SELECT` query defining the CTE's result relation.
  Subquery query;
};

/**
 * @brief Parsed syntax tree for one `SELECT` statement before catalog lookup or name binding.
 *
 * Expressions in the tree still hold unresolved `ColumnRef` and `Wildcard` nodes until bound
 * against a catalog.
 */
struct Query {
  /// Select-list items in source order, pairing each non-null output expression (including
  /// `Wildcard` nodes) with its optional output alias. Non-empty when returned by `parse()`.
  std::vector<std::pair<Expr, std::optional<std::string>>> outputs;
  /// `FROM` and `JOIN` input relations in source order. Non-empty when returned by `parse()`, with
  /// `sources.front().join == JoinKind::none`.
  std::vector<Source> sources;
  /// Optional `WHERE` filter predicate, or null when the clause is omitted.
  Expr where;
  /// `GROUP BY` expressions in source order. Empty when the clause is omitted.
  Expressions groups;
  /// Optional `HAVING` filter predicate, or null when the clause is omitted.
  Expr having;
  /// `ORDER BY` keys ordered from most to least significant. Empty when the clause is omitted.
  std::vector<SortKey> order;
  /// Optional row limit from `LIMIT`, or `std::nullopt` when the clause is omitted.
  std::optional<std::uint64_t> limit;
  /// `true` for `SELECT DISTINCT`, and `false` for `SELECT` or `SELECT ALL`.
  bool distinct = false;
  /// Common table expressions from a leading `WITH` clause in declaration order. Empty when
  /// omitted.
  std::vector<CommonTable> ctes;
};

/**
 * @brief Parses one SQL `SELECT` statement into an unbound `Query` syntax tree.
 *
 * Accepts a single `SELECT` query, optionally preceded by a non-recursive `WITH` clause and
 * optionally followed by one trailing semicolon. Whitespace, `--` line comments, and C-style block
 * comments are ignored.
 *
 * SQL keywords are matched case-insensitively in ASCII. Unquoted identifiers are folded to ASCII
 * lowercase, while double-quoted identifiers preserve case and unescape `""` to `"`. Single-quoted
 * string literals unescape `''` to `'`. The returned `Query` owns all strings and syntax nodes, so
 * `sql` does not need to outlive the call.
 *
 * @param[in] sql UTF-8 SQL text containing one `SELECT` statement.
 * @return Parsed syntax tree for the statement.
 *
 * @throws std::invalid_argument for malformed SQL.
 * @throws NotImplementedError for unsupported statements or syntax.
 */
[[nodiscard]] Query parse(std::string_view sql);

}  // namespace dbcompiler::sql
