/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "expression.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/anti_join.hpp>
#include <dbcompiler/plan/concatenate.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/inner_join.hpp>
#include <dbcompiler/plan/left_outer_join.hpp>
#include <dbcompiler/plan/project.hpp>
#include <dbcompiler/plan/reusable_materialize.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/singleton_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/sql/binder.hpp>

#include <algorithm>
#include <charconv>
#include <functional>
#include <map>
#include <numeric>
#include <set>

namespace dbcompiler::sql {
namespace {
using namespace detail;
using Plan      = std::shared_ptr<PlanNode const>;
using Aggregate = AggregationNode::Aggregate;
using Function  = AggregationNode::AggregateFunction;
using Outputs   = std::vector<std::pair<Expr, std::string>>;

struct Relation {
  Plan plan;
  Fields fields;
};
using Tables = std::map<std::string, Relation>;

struct Scope {
  Fields fields;
  Scope const* outer;
  Tables tables;
};

struct Prepared {
  Relation input;
  Expressions correlations;
  Scope scope;
};

template <class Container, class Item>
bool contains(Container const& items, Item const& item)
{ return std::ranges::find(items, item) != items.end(); }

Fields combined(Fields fields, Fields const& other)
{
  fields.insert(fields.end(), other.begin(), other.end());
  return fields;
}

std::vector<SizeType> positions(size_t count)
{
  std::vector<SizeType> indices(count);
  std::iota(indices.begin(), indices.end(), 0);
  return indices;
}

// Subqueries introduce their own scope. Only traverse children in the current SELECT.
template <class Node, class Visit>
void children(Node& node, Visit visit)
{
  std::visit(
    [&](auto& item) {
      if constexpr (requires { item.operand; }) { visit(item.operand); }
      if constexpr (requires { item.left; }) {
        visit(item.left);
        visit(item.right);
      }
      if constexpr (requires { item.arguments; }) {
        for (auto& arg : item.arguments) {
          visit(arg);
        }
      }
      if constexpr (requires { item.choices; }) {
        if (auto list = std::get_if<Expressions>(&item.choices)) {
          for (auto& arg : *list) {
            visit(arg);
          }
        }
      }
      if constexpr (requires { item.branches; }) {
        for (auto& [test, value] : item.branches) {
          visit(test);
          visit(value);
        }
        visit(item.otherwise);
      }
    },
    node.value);
}

using Visit = std::function<bool(Expr const&)>;
bool any(Expr const& expr, Visit const& test)
{
  if (!expr) { return false; }
  if (test(expr)) { return true; }
  bool found = false;
  children(*expr, [&](Expr const& child) { found = found || any(child, test); });
  return found;
}

bool has_subquery(Expr const& expr)
{
  return any(expr, [](Expr const& node) {
    auto in = get<InExpr>(node);
    return get<ScalarSubquery>(node) || get<ExistsExpr>(node) ||
           (in && std::holds_alternative<Subquery>(in->choices));
  });
}

bool available(Expr const& expr, Fields const& fields, bool allow_constant = true)
{
  bool has_column = false;
  bool missing    = any(expr, [&](Expr const& node) {
    if (!get<BoundColumn>(node)) { return false; }
    has_column = true;
    return std::ranges::find(fields, node, &Field::ref) == fields.end();
  });
  return !missing && (has_column || allow_constant);
}

bool aggregate(Expr const& node)
{
  auto call = get<FunctionCall>(node);
  static std::set<std::string> const names{"sum", "avg", "min", "max", "count"};
  return call && names.contains(call->name);
}

// CASE, IS NULL, IN, AND and OR can produce a value from a NULL operand. Every other expression
// is NULL whenever one of its operands is.
bool can_hide_null(Expr const& expr, Visit const& null_source)
{
  return any(expr, [&](Expr const& node) {
    auto op = get<BinaryExpr>(node);
    return (get<CaseExpr>(node) || get<IsNullExpr>(node) || get<InExpr>(node) ||
            (op && (op->op == BinaryOp::logical_and || op->op == BinaryOp::logical_or))) &&
           any(node, null_source);
  });
}

Expressions conjuncts(Expr const& expr)
{
  if (!expr) { return {}; }
  auto op = get<BinaryExpr>(expr);
  if (!op || op->op != BinaryOp::logical_and) { return {expr}; }
  Expressions result = conjuncts(op->left);
  for (auto& term : conjuncts(op->right)) {
    result.push_back(term);
  }
  return result;
}

Expr conjunction(Expressions const& terms)
{
  Expr result;
  for (auto const& term : terms) {
    result = result ? make(BinaryExpr{BinaryOp::logical_and, result, term}) : term;
  }
  return result;
}

Expressions extract(Expressions& terms, Visit const& test)
{
  Expressions matches;
  std::erase_if(terms, [&](Expr const& term) {
    if (!test(term)) { return false; }
    matches.push_back(term);
    return true;
  });
  return matches;
}

// Expose common equality keys hidden inside disjunctions, as in TPC-H Q19.
Expr factor(Expr const& expr)
{
  auto op = get<BinaryExpr>(expr);
  if (!op || (op->op != BinaryOp::logical_and && op->op != BinaryOp::logical_or)) { return expr; }
  Expr first = factor(op->left), second = factor(op->right);
  if (op->op == BinaryOp::logical_and) {
    return make(BinaryExpr{BinaryOp::logical_and, first, second});
  }
  Expressions left = conjuncts(first), right = conjuncts(second);
  auto common = extract(left, [&](Expr const& term) { return contains(right, term); });
  std::erase_if(right, [&](Expr const& term) { return contains(common, term); });
  if (!left.empty() && !right.empty()) {
    common.push_back(make(BinaryExpr{BinaryOp::logical_or, conjunction(left), conjunction(right)}));
  }
  return conjunction(common);
}

Relation filter(Relation input, Expr const& predicate)
{
  if (predicate) {
    input.plan = std::make_shared<FilterNode>(input.plan, Input{input.fields}.emit(predicate));
  }
  return input;
}

struct JoinConditions {
  Expressions left;
  Expressions right;
  Expressions residual;
};

JoinConditions keys(Relation const& left, Relation const& right, Expressions const& terms)
{
  JoinConditions result;
  for (auto const& term : terms) {
    if (auto op = get<BinaryExpr>(term); op && op->op == BinaryOp::equal) {
      Expr first = op->left, second = op->right;
      if (available(first, right.fields, false)) { std::swap(first, second); }
      if (available(first, left.fields, false) && available(second, right.fields, false)) {
        result.left.push_back(first);
        result.right.push_back(second);
        continue;
      }
    }
    result.residual.push_back(term);
  }
  return result;
}

Relation join(Relation left,
              Relation right,
              JoinConditions const& conditions,
              JoinKind kind = JoinKind::inner)
{
  if (conditions.left.empty()) {
    throw NotImplementedError{"JOIN without an equality key is not implemented"};
  }
  Values left_keys, right_keys;
  for (size_t key = 0; key < conditions.left.size(); ++key) {
    left_keys.push_back(Input{left.fields}.emit(conditions.left[key]));
    right_keys.push_back(Input{right.fields}.emit(conditions.right[key]));
    coerce(left_keys.back(), right_keys.back(), BinaryOp::equal);
  }
  Value residual = conditions.residual.empty()
                     ? nullptr
                     : Input{left.fields, &right.fields}.emit(conjunction(conditions.residual));
  auto build     = [&]<class Node>() {
    return std::make_shared<Node>(left.plan, right.plan, left_keys, right_keys, residual);
  };
  Plan plan;
  if (kind == JoinKind::inner) {
    plan = build.operator()<InnerJoinNode>();
  } else if (kind == JoinKind::left) {
    plan = build.operator()<LeftOuterJoinNode>();
    for (auto& field : right.fields) {
      field.type = field.type.with_nullability(true);
    }
  } else if (kind == JoinKind::semi) {
    return {build.operator()<SemiJoinNode>(), left.fields};
  } else if (kind == JoinKind::anti) {
    return {build.operator()<AntiJoinNode>(), left.fields};
  } else {
    throw NotImplementedError{"Only INNER and LEFT joins are supported in SQL"};
  }
  return {plan, combined(left.fields, right.fields)};
}

Plan group(Plan const& input, Values const& groups, std::vector<Aggregate> const& aggregates = {})
{
  return std::make_shared<AggregationNode>(
    input, nullptr, aggregates, groups, AggregationNode::Tuning{});
}

class Binder {
 public:
  explicit Binder(Catalog const& catalog) : catalog_(catalog) {}

  Relation query(Query const& syntax, Tables const& tables = {})
  {
    Prepared prepared = prepare(syntax, nullptr, tables);
    if (!prepared.correlations.empty()) { throw NotImplementedError{"Unresolved correlation"}; }
    return finish(syntax, prepared);
  }

 private:
  Catalog const& catalog_;
  // Intern expressions bottom-up so repeated GROUP BY keys, aggregates and predicates share
  // an identity. References to the same table in different scopes still get distinct fields.
  std::map<decltype(Expression::value), Expr> expressions_;

  Field field(std::string name, DataType type, std::string qualifier = {})
  { return {make(BoundColumn{}), std::move(name), type, std::move(qualifier)}; }

  using Rewrite = std::function<Expr(Expr const&)>;
  Expr transform(Expr const& expr, Rewrite const& replace)
  {
    if (!expr) { return {}; }
    if (auto result = replace(expr)) { return result; }
    if (get<BoundColumn>(expr)) { return expr; }
    Expression node = *expr;
    children(node, [&](Expr& child) { child = transform(child, replace); });
    Expr& shared = expressions_[node.value];
    if (!shared) { shared = std::make_shared<Expression>(std::move(node)); }
    return shared;
  }

  Expr bind(Expr const& expr, Scope const& scope)
  {
    return transform(expr, [&](Expr const& node) -> Expr {
      auto ref = get<ColumnRef>(node);
      if (!ref) { return {}; }
      if (ref->parts.size() > 2) {
        throw NotImplementedError{"Catalog-qualified columns are not implemented"};
      }
      bool qualified = ref->parts.size() == 2;
      for (auto current = &scope; current; current = current->outer) {
        bool owns_name = false;
        Expr match;
        for (auto const& candidate : current->fields) {
          if (qualified && candidate.qualifier != ref->parts.front()) { continue; }
          owns_name = true;
          if (candidate.name != ref->parts.back()) { continue; }
          if (match) { throw std::invalid_argument{"Ambiguous SQL column: " + candidate.name}; }
          match = candidate.ref;
        }
        if (match) { return match; }
        // A local alias shadows the outer relation even when this column is missing.
        if (qualified && owns_name) { break; }
      }
      throw std::invalid_argument{"Unknown SQL column: " + ref->parts.back()};
    });
  }

  Relation source(Source const& syntax, Tables const& tables)
  {
    Relation result;
    std::string qualifier = syntax.alias.value_or("");
    if (auto name = std::get_if<std::string>(&syntax.value)) {
      if (!syntax.alias) { qualifier = *name; }
      if (tables.contains(*name)) {
        result      = tables.at(*name);
        result.plan = std::make_shared<ProjectNode>(result.plan, positions(result.fields.size()));
      } else {
        Names names;
        for (auto const& col : catalog_.get_schema(*name)) {
          names.push_back(col.name);
          result.fields.push_back(field(col.name, col.type, qualifier));
        }
        result.plan = std::make_shared<TableScanNode>(*name, names);
        if (syntax.columns.empty()) { return result; }
      }
    } else {
      result = query(*std::get<Subquery>(syntax.value), tables);
    }
    if (!syntax.columns.empty() && syntax.columns.size() != result.fields.size()) {
      throw std::invalid_argument{"Derived table column count mismatch"};
    }
    for (size_t position = 0; position < result.fields.size(); ++position) {
      auto& output = result.fields[position];
      output       = field(
        syntax.columns.empty() ? output.name : syntax.columns[position], output.type, qualifier);
    }
    return result;
  }

  Prepared prepare(Query const& syntax, Scope const* outer, Tables tables);
  Relation predicate(Relation input, Expr const& term, Scope const& scope);
  Outputs outputs(Query const& syntax, Scope const& scope);
  Relation finish(Query const& syntax,
                  Prepared const& prepared,
                  Expressions const& correlation_keys = {},
                  bool keep_row_count                 = false);
};

Prepared Binder::prepare(Query const& syntax, Scope const* outer, Tables tables)
{
  for (auto const& cte : syntax.ctes) {
    if (tables.contains(cte.name)) {
      throw std::invalid_argument{"Duplicate CTE name: " + cte.name};
    }
    Relation shared = query(*cte.query, tables);
    if (!cte.columns.empty()) {
      if (cte.columns.size() != shared.fields.size()) {
        throw std::invalid_argument{"CTE column count mismatch"};
      }
      for (size_t position = 0; position < cte.columns.size(); ++position) {
        shared.fields[position].name = cte.columns[position];
      }
    }
    shared.plan = std::make_shared<ReusableMaterializeNode>(shared.plan);
    tables.emplace(cte.name, shared);
  }
  Scope scope{{}, outer, std::move(tables)};
  std::vector<Relation> sources;
  std::set<std::string> aliases;
  bool const explicit_join = syntax.sources.size() > 1 && syntax.sources[1].join != JoinKind::none;
  for (auto const& item : syntax.sources) {
    if (!sources.empty() && (item.join != JoinKind::none) != explicit_join) {
      throw NotImplementedError{
        "Mixing comma-separated sources and explicit JOINs is not implemented"};
    }
    Relation input    = source(item, scope.tables);
    auto const& alias = input.fields.at(0).qualifier;
    if (!alias.empty() && !aliases.insert(alias).second) {
      throw std::invalid_argument{"Duplicate relation alias: " + alias};
    }
    scope.fields = combined(scope.fields, input.fields);
    sources.push_back(input);
  }
  Expressions terms = conjuncts(factor(bind(syntax.where, scope)));
  auto correlations =
    extract(terms, [&](Expr const& term) { return !available(term, scope.fields); });
  Relation result = sources.front();
  if (explicit_join) {
    // WHERE must stay above an outer join. Right-only ON tests can filter its build input.
    for (size_t position = 1; position < sources.size(); ++position) {
      auto const& item = syntax.sources[position];
      Relation right   = sources[position];
      Expressions on =
        conjuncts(bind(item.on, Scope{combined(result.fields, right.fields), outer, {}}));
      auto pushed = extract(on, [&](Expr const& term) {
        return !has_subquery(term) && available(term, right.fields, false);
      });
      right       = filter(right, conjunction(pushed));
      result      = join(result, right, keys(result, right, on), item.join);
    }
  } else {
    for (auto& input : sources) {
      auto pushed = extract(terms, [&](Expr const& term) {
        return !has_subquery(term) && available(term, input.fields);
      });
      input       = filter(input, conjunction(pushed));
    }
    result = sources.front();
    sources.erase(sources.begin());
    while (!sources.empty()) {
      bool connected = false;
      for (auto candidate = sources.begin(); candidate != sources.end(); ++candidate) {
        Fields fields = combined(result.fields, candidate->fields);
        Expressions eligible;
        for (auto const& term : terms) {
          if (!has_subquery(term) && available(term, fields)) { eligible.push_back(term); }
        }
        JoinConditions conditions = keys(result, *candidate, eligible);
        if (conditions.left.empty()) { continue; }
        result = join(result, *candidate, conditions);
        std::erase_if(terms, [&](Expr const& term) { return contains(eligible, term); });
        sources.erase(candidate);
        connected = true;
        break;
      }
      if (!connected) {
        throw NotImplementedError{"Disconnected FROM inputs require a cross join"};
      }
    }
  }
  for (auto const& term : terms) {
    result = predicate(result, term, scope);
  }
  return {result, correlations, scope};
}

Relation Binder::predicate(Relation input, Expr const& term, Scope const& scope)
{
  if (!has_subquery(term)) { return filter(input, term); }
  Scope parent{input.fields, scope.outer, {}};
  auto unary  = get<UnaryExpr>(term);
  bool negate = unary && unary->op == UnaryOp::logical_not;
  Expr child  = negate ? unary->operand : term;
  auto exists = get<ExistsExpr>(child);
  auto in     = get<InExpr>(child);
  if (exists || (in && std::holds_alternative<Subquery>(in->choices))) {
    Query const& query = exists ? *exists->query : *std::get<Subquery>(in->choices);
    Prepared sub       = prepare(query, &parent, scope.tables);
    if (exists) {
      if (!query.groups.empty() || query.having || !query.order.empty() || query.limit ||
          std::ranges::any_of(query.outputs,
                              [](auto const& output) { return any(output.first, aggregate); })) {
        throw NotImplementedError{
          "EXISTS with GROUP BY, HAVING, ORDER BY, LIMIT or aggregates is not implemented"};
      }
      outputs(query, sub.scope);
    } else {
      if (!sub.correlations.empty()) {
        throw NotImplementedError{"Correlated IN subqueries are not implemented"};
      }
      sub.input = finish(query, sub);
      if (sub.input.fields.size() != 1) {
        throw std::invalid_argument{"IN subquery must return one column"};
      }
      auto const& key = sub.input.fields.front();
      if (negate &&
          (key.type.nullable() || Input{input.fields}.emit(in->operand)->type().nullable())) {
        throw NotImplementedError{"Nullable NOT IN requires null-aware anti join"};
      }
      sub.correlations.push_back(make(BinaryExpr{BinaryOp::equal, in->operand, key.ref}));
    }
    return join(input,
                sub.input,
                keys(input, sub.input, sub.correlations),
                negate ? JoinKind::anti : JoinKind::semi);
  }
  auto comparison = get<BinaryExpr>(term);
  static std::set<BinaryOp> const comparisons{BinaryOp::equal,
                                              BinaryOp::not_equal,
                                              BinaryOp::less,
                                              BinaryOp::less_equal,
                                              BinaryOp::greater,
                                              BinaryOp::greater_equal};
  if (!comparison || !comparisons.contains(comparison->op)) {
    throw NotImplementedError{"Scalar subqueries require a comparison predicate"};
  }
  // The empty-input guard below is valid only when the comparison needs the scalar value.
  Expr scalar = comparison->left;
  Expr other  = comparison->right;
  if (!get<ScalarSubquery>(scalar)) { std::swap(scalar, other); }
  if (!get<ScalarSubquery>(scalar) || has_subquery(other)) {
    throw NotImplementedError{"Expected one scalar subquery as a direct comparison operand"};
  }
  auto const& query = *get<ScalarSubquery>(scalar)->query;
  if (query.limit || !query.groups.empty() || query.having || query.outputs.size() != 1 ||
      !any(query.outputs[0].first, aggregate)) {
    throw NotImplementedError{"Scalar subqueries require one ungrouped aggregate without LIMIT"};
  }
  Prepared sub = prepare(query, &parent, scope.tables);
  auto replace = [&](Relation const& result) {
    return transform(term, [&](Expr const& node) -> Expr {
      return node == scalar ? result.fields[0].ref : nullptr;
    });
  };
  if (sub.correlations.empty()) {
    Relation result = finish(query, sub, {}, true);
    Expr test       = replace(result);
    if (result.fields.size() == 2) {
      test = conjunction(
        {make(BinaryExpr{BinaryOp::greater, result.fields[1].ref, make(NumberLiteral{"0"})}),
         test});
    }
    Value condition = Input{input.fields, &result.fields}.emit(test);
    return {std::make_shared<SingletonJoinNode>(input.plan, result.plan, condition), input.fields};
  }
  // The inner join below drops every outer row that matches no inner row. That is correct only
  // while the subquery's value for such a row is NULL, which no comparison accepts. COUNT is zero
  // for that row instead, and the expressions rejected after it can turn a NULL aggregate into a
  // value.
  if (any(query.outputs[0].first, [](Expr const& node) {
        auto call = get<FunctionCall>(node);
        return call && call->name == "count";
      })) {
    throw NotImplementedError{"Correlated COUNT needs empty-group restoration"};
  }
  if (can_hide_null(query.outputs[0].first, aggregate)) {
    throw NotImplementedError{
      "Correlated aggregate inside CASE, IS NULL, IN, AND or OR needs empty-group restoration"};
  }
  JoinConditions correlation = keys(input, sub.input, sub.correlations);
  if (!correlation.residual.empty()) {
    throw NotImplementedError{"Non-equality scalar correlations are not implemented"};
  }
  // Restrict aggregation to distinct outer keys. Joining the original rows here would
  // multiply the contribution of an inner row by the number of matching outer rows.
  input.plan = std::make_shared<ReusableMaterializeNode>(input.plan);
  Relation domain;
  Values groups;
  JoinConditions restrict_inner{correlation.right, {}, {}};
  for (auto const& key : correlation.left) {
    Value value = Input{input.fields}.emit(key);
    if (value->type().nullable()) {
      throw NotImplementedError{"Nullable correlated aggregate keys"};
    }
    groups.push_back(value);
    domain.fields.push_back(field("_domain", value->type()));
    restrict_inner.right.push_back(domain.fields.back().ref);
  }
  domain.plan      = group(input.plan, groups);
  sub.input        = join(sub.input, domain, restrict_inner);
  Relation grouped = finish(query, sub, correlation.right);
  JoinConditions restore{correlation.left, {}, {}};
  for (size_t position = 1; position < grouped.fields.size(); ++position) {
    restore.right.push_back(grouped.fields[position].ref);
  }
  Relation matches = filter(join(input, grouped, restore), replace(grouped));
  return {std::make_shared<ProjectNode>(matches.plan, positions(input.fields.size())),
          input.fields};
}

Outputs Binder::outputs(Query const& syntax, Scope const& scope)
{
  Outputs result;
  for (auto const& [expr, alias] : syntax.outputs) {
    if (auto star = get<Wildcard>(expr)) {
      if (alias) { throw std::invalid_argument{"A wildcard cannot have an alias"}; }
      size_t before = result.size();
      for (auto const& field : scope.fields) {
        if (star->qualifier.empty() ||
            (star->qualifier.size() == 1 && star->qualifier[0] == field.qualifier)) {
          result.emplace_back(field.ref, field.name);
        }
      }
      if (result.size() == before) {
        throw std::invalid_argument{"Unknown SQL wildcard qualifier"};
      }
      continue;
    }
    std::string name = "expr" + std::to_string(result.size());
    if (auto ref = get<ColumnRef>(expr)) { name = ref->parts.back(); }
    if (auto call = get<FunctionCall>(expr)) {
      name = call->name;
      if (call->arguments.size() == 1) {
        if (auto ref = get<ColumnRef>(call->arguments.front())) {
          name += call->distinct ? "(DISTINCT " : "(";
          if (ref->parts.size() == 2) { name += ref->parts.front() + "."; }
          name += ref->parts.back() + ")";
        }
      }
    }
    result.emplace_back(bind(expr, scope), alias.value_or(name));
  }
  return result;
}

Aggregate descriptor(FunctionCall const& call, Input input)
{
  if (call.arguments.size() != 1) {
    throw std::invalid_argument{call.name + " expects one argument"};
  }
  if (auto star = get<Wildcard>(call.arguments[0])) {
    if (call.name != "count") { throw std::invalid_argument{"Only COUNT accepts *"}; }
    if (!star->qualifier.empty()) {
      throw NotImplementedError{"COUNT with a qualified wildcard is not implemented"};
    }
    return {nullptr, Function::COUNT};
  }
  Value value   = input.emit(call.arguments[0]);
  DataType type = value->type();
  if (call.name == "count") { return {value, Function::COUNT}; }
  if (call.name == "avg") { return {value, Function::AVG_FLOAT64}; }
  if (call.name == "sum") {
    if (type.type_id() == DataType::DECIMAL64) {
      value = std::make_shared<CastExpression>(value, DataType{DataType::DECIMAL128, type.scale()});
    }
    return {value, Function::SUM};
  }
  // MIN and MAX accept only decimals. Scale zero preserves every INT32 and INT64 value.
  if (type.type_id() == DataType::INT32 || type.type_id() == DataType::INT64) {
    value = std::make_shared<CastExpression>(value, DataType{DataType::DECIMAL64, 0});
  }
  if (call.name == "min") { return {value, Function::MIN}; }
  if (call.name == "max") { return {value, Function::MAX}; }
  throw NotImplementedError{"Unsupported SQL aggregate " + call.name};
}

// Scalar SUM/MIN/MAX produce an identity on empty input. Use one outer join for all
// affected outputs, after computing expressions that require non-null operands.
Plan restore_nulls(Plan const& plan,
                   std::vector<SizeType> empty_sensitive_outputs,
                   SizeType num_outputs)
{
  auto shared   = std::make_shared<ReusableMaterializeNode>(plan);
  Value rows    = column(num_outputs, DataType{DataType::INT64});
  auto positive = std::make_shared<BinaryExpression>(
    BinaryOperator::GREATER,
    rows,
    std::make_shared<LiteralExpression>(LiteralExpression::int64(0)));
  auto filtered = std::make_shared<FilterNode>(shared, positive);
  auto indices  = positions(num_outputs);
  for (SizeType position = 0; position < empty_sensitive_outputs.size(); ++position) {
    indices[empty_sensitive_outputs[position]] = num_outputs + 1 + position;
  }
  Values key{column(empty_sensitive_outputs.size(), rows->type())};
  empty_sensitive_outputs.push_back(num_outputs);
  auto right  = std::make_shared<ProjectNode>(filtered, empty_sensitive_outputs);
  auto joined = std::make_shared<LeftOuterJoinNode>(shared, right, Values{rows}, key);
  return std::make_shared<ProjectNode>(joined, indices);
}

Relation Binder::finish(Query const& syntax,
                        Prepared const& prepared,
                        Expressions const& correlation_keys,
                        bool keep_row_count)
{
  auto const& scope = prepared.scope;
  Relation input    = prepared.input;
  Outputs selected  = outputs(syntax, scope);
  auto resolve      = [&](Expr const& expr, bool ordinal, Names const& preferred = Names{}) {
    if (auto number = get<NumberLiteral>(expr);
        ordinal && number && number->text.find_first_not_of("0123456789") == std::string::npos) {
      size_t position;
      auto const& text        = number->text;
      auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), position);
      if (error != std::errc{} || end != text.data() + text.size() || position == 0 ||
          position > selected.size()) {
        throw std::invalid_argument{"SQL output ordinal is out of range"};
      }
      return selected[position - 1].first;
    }
    Expr replaced = transform(expr, [&](Expr const& node) -> Expr {
      // Aggregate arguments refer to input columns even when aliases use the same name.
      if (aggregate(node)) { return node; }
      auto ref = get<ColumnRef>(node);
      if (!ref || ref->parts.size() != 1 || contains(preferred, ref->parts[0])) { return {}; }
      Expr result;
      for (auto const& [value, name] : selected) {
        if (name == ref->parts[0]) {
          if (result) { throw std::invalid_argument{"Ambiguous output alias: " + name}; }
          result = value;
        }
      }
      return result;
    });
    return bind(replaced, scope);
  };
  Names names, group_names;
  for (auto const& field : scope.fields) {
    names.push_back(field.name);
  }
  Expressions groups;
  for (auto const& key : syntax.groups) {
    groups.push_back(resolve(key, true, names));
  }
  groups.insert(groups.end(), correlation_keys.begin(), correlation_keys.end());
  for (auto const& field : scope.fields) {
    if (contains(groups, field.ref)) { group_names.push_back(field.name); }
  }
  Expr having = resolve(syntax.having, false, group_names);
  auto order  = syntax.order;
  for (auto& key : order) {
    key.expression = resolve(key.expression, true);
  }
  Expressions aggregate_calls, empty_sensitive_aggregates;
  auto collect = [&](Expr const& node) {
    if (aggregate(node) && !contains(aggregate_calls, node)) {
      aggregate_calls.push_back(node);
      auto const& name = get<FunctionCall>(node)->name;
      if (groups.empty() && (name == "sum" || name == "min" || name == "max")) {
        empty_sensitive_aggregates.push_back(node);
      }
    }
    return false;
  };
  for (auto const& output : selected) {
    any(output.first, collect);
  }
  any(having, collect);
  for (auto const& key : order) {
    any(key.expression, collect);
  }
  if (having && aggregate_calls.empty() && groups.empty()) {
    throw NotImplementedError{"HAVING without GROUP BY or aggregates"};
  }
  if (!empty_sensitive_aggregates.empty() && (having || !order.empty())) {
    throw NotImplementedError{"HAVING or ORDER BY on empty-sensitive scalar aggregates"};
  }
  std::vector<SizeType> empty_sensitive_outputs;
  for (SizeType position = 0; position < selected.size() && !empty_sensitive_aggregates.empty();
       ++position) {
    auto const& expr    = selected[position].first;
    auto sensitive_node = [&](Expr const& node) {
      return contains(empty_sensitive_aggregates, node);
    };
    if (any(expr, sensitive_node)) { empty_sensitive_outputs.push_back(position); }
    if (can_hide_null(expr, sensitive_node)) {
      throw NotImplementedError{
        "Unsupported expression around an empty-sensitive scalar aggregate"};
    }
  }

  std::map<Expr, Expr> replacements;
  if (!groups.empty() || !aggregate_calls.empty()) {
    Values keys;
    Fields fields;
    for (auto const& key : groups) {
      keys.push_back(Input{input.fields}.emit(key));
      fields.push_back(field("_group", keys.back()->type()));
      replacements[key] = fields.back().ref;
    }
    std::vector<Aggregate> aggregates;
    for (auto const& node : aggregate_calls) {
      auto const& call = *get<FunctionCall>(node);
      if (call.distinct) {
        if (aggregate_calls.size() != 1 || call.name != "count") {
          throw NotImplementedError{"Mixed/multiple DISTINCT aggregates"};
        }
        if (call.arguments.size() != 1 || get<Wildcard>(call.arguments[0])) {
          throw std::invalid_argument{"COUNT(DISTINCT ...) expects one non-wildcard argument"};
        }
        Value value     = Input{input.fields}.emit(call.arguments[0]);
        Values distinct = keys;
        distinct.push_back(value);
        input.plan = group(input.plan, distinct);
        for (SizeType position = 0; position < keys.size(); ++position) {
          keys[position] = column(position, keys[position]->type());
        }
        aggregates.push_back({column(keys.size(), value->type()), Function::COUNT});
      } else {
        aggregates.push_back(descriptor(call, {input.fields}));
      }
      auto const& agg = aggregates.back();
      DataType type   = aggregate_output_type(
        agg.function_, agg.expression_ ? std::optional{agg.expression_->type()} : std::nullopt);
      fields.push_back(field("_aggregate", type));
      replacements[node] = fields.back().ref;
    }
    if (!empty_sensitive_aggregates.empty()) {
      aggregates.push_back({nullptr, Function::COUNT});
      fields.push_back(field("_scalar_rows", DataType{DataType::INT64}));
    }
    input = {group(input.plan, keys, aggregates), fields};
  }
  auto rewrite = [&](Expr const& expr) {
    return transform(expr, [&](Expr const& node) -> Expr {
      return replacements.contains(node) ? replacements.at(node) : nullptr;
    });
  };
  if (having) {
    Expr condition = rewrite(having);
    if (!available(condition, input.fields)) {
      throw std::invalid_argument{"Column must appear in GROUP BY or an aggregate"};
    }
    input = predicate(input, condition, scope);
  }
  for (auto& output : selected) {
    output.first = rewrite(output.first);
  }
  for (auto const& key : correlation_keys) {
    selected.emplace_back(rewrite(key), "_correlation");
  }
  SizeType num_outputs = selected.size();
  std::vector<SortNode::Key> sorting;
  for (auto const& key : order) {
    Expr expr         = rewrite(key.expression);
    auto found        = std::ranges::find(selected, expr, &Outputs::value_type::first);
    SizeType position = found - selected.begin();
    if (found == selected.end()) {
      if (syntax.distinct) {
        throw std::invalid_argument{"ORDER BY expressions must appear in SELECT DISTINCT"};
      }
      selected.emplace_back(expr, "_order");
    }
    sorting.push_back({position, key.ascending, key.nulls_first});
  }
  if (!empty_sensitive_aggregates.empty()) {
    selected.emplace_back(input.fields.back().ref, "_scalar_rows");
  }
  std::vector<ProjectNode::Projection> projections;
  Fields fields;
  std::set<Expr> moved;
  for (auto const& [expr, name] : selected) {
    auto found = std::ranges::find(input.fields, expr, &Field::ref);
    if (found != input.fields.end() && moved.insert(expr).second) {
      projections.emplace_back(static_cast<SizeType>(found - input.fields.begin()));
      fields.push_back(field(name, found->type));
    } else {
      Value value = Input{input.fields}.emit(expr);
      projections.emplace_back(value);
      fields.push_back(field(name, value->type()));
    }
  }
  Plan plan = std::make_shared<ProjectNode>(input.plan, projections);
  if (!empty_sensitive_aggregates.empty()) {
    if (keep_row_count) {
      ++num_outputs;
    } else {
      plan = restore_nulls(plan, empty_sensitive_outputs, num_outputs);
      fields.pop_back();
      for (auto position : empty_sensitive_outputs) {
        fields[position].type = fields[position].type.with_nullability(true);
      }
    }
  }
  if (syntax.distinct) {
    Values distinct;
    for (SizeType position = 0; position < num_outputs; ++position) {
      distinct.push_back(column(position, fields[position].type));
    }
    plan = group(plan, distinct);
  }
  if (!sorting.empty()) {
    std::optional<SizeType> limit;
    if (syntax.limit) {
      std::uint64_t const value = *syntax.limit;
      if (!std::in_range<SizeType>(value)) { throw std::invalid_argument{"LIMIT is too large"}; }
      limit = value;
    }
    plan = std::make_shared<SortNode>(plan, sorting, limit);
  } else if (syntax.limit) {
    throw NotImplementedError{"LIMIT without ORDER BY is not implemented"};
  }
  if (fields.size() > num_outputs) {
    plan = std::make_shared<ProjectNode>(plan, positions(num_outputs));
    fields.erase(fields.begin() + num_outputs, fields.end());
  }
  return {plan, fields};
}
}  // namespace

BoundQuery plan_sql(Catalog const& catalog, std::string_view statement)
{
  Relation result = Binder{catalog}.query(parse(statement));
  BoundQuery bound{std::make_shared<ConcatenateNode>(result.plan), {}, {}};
  for (auto const& field : result.fields) {
    bound.names.push_back(field.name);
    bound.types.push_back(field.type);
  }
  return bound;
}
}  // namespace dbcompiler::sql
