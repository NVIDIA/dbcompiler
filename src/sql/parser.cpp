/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/sql/parser.hpp>

#include <algorithm>
#include <charconv>
#include <stdexcept>

namespace dbcompiler::sql {
namespace {

using namespace std::string_view_literals;
using detail::make;

constexpr int max_nesting_depth = 256;
constexpr int max_chain_length  = 256;

enum class Kind { word, quoted, string, number, symbol, end };

char ascii_lower(char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; }

// Tokens borrow the SQL input. Only names and literals retained in the AST need copies.
struct Token {
  Kind kind;
  std::string_view raw;
  std::size_t position;

  bool matches(std::string_view spelling) const
  { return std::ranges::equal(raw, spelling, {}, ascii_lower); }

  std::string identifier() const;
};

bool digit(char c) { return c >= '0' && c <= '9'; }
bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }

bool identifier_token(Token const& token)
{
  static constexpr std::string_view reserved[]{
    "from",      "where",  "group",  "having",  "order",   "limit",   "offset", "union",
    "intersect", "except", "join",   "inner",   "left",    "right",   "full",   "outer",
    "cross",     "on",     "using",  "asc",     "desc",    "nulls",   "when",   "then",
    "else",      "end",    "and",    "or",      "not",     "in",      "like",   "between",
    "is",        "as",     "select", "with",    "natural", "lateral", "window", "over",
    "filter",    "asof",   "global", "qualify", "semi",    "anti"};
  return token.kind == Kind::quoted ||
         (token.kind == Kind::word &&
          std::ranges::none_of(reserved, [&](auto name) { return token.matches(name); }));
}

std::vector<Token> tokenize(std::string_view sql)
{
  std::vector<Token> tokens;
  std::size_t offset   = 0;
  std::size_t position = 0;
  while (offset < sql.size()) {
    std::size_t const start = offset;
    auto current            = [&] { return offset < sql.size() ? sql[offset] : '\0'; };
    char const first        = sql[offset++];
    auto emit               = [&](Kind kind) {
      tokens.push_back({kind, sql.substr(start, offset - start), position});
    };
    if (" \t\r\n\v\f"sv.find(first) != std::string_view::npos) {
      ++position;
      continue;
    }
    if (first == '-' && current() == '-') {
      offset = std::min(sql.find('\n', offset), sql.size());
    } else if (first == '/' && current() == '*') {
      auto const close = sql.find("*/", offset + 1);
      if (close == std::string_view::npos) {
        throw std::invalid_argument("Unterminated comment at character " +
                                    std::to_string(position));
      }
      offset = close + 2;
    } else if (first == '\'' || first == '"') {
      while (true) {
        auto const close = sql.find(first, offset);
        if (close == std::string_view::npos) {
          throw std::invalid_argument("Unterminated quote at character " +
                                      std::to_string(position));
        }
        offset = close + 1;
        if (current() != first) { break; }
        ++offset;
      }
      emit(first == '\'' ? Kind::string : Kind::quoted);
    } else if (digit(first) || (first == '.' && digit(current()))) {
      while (digit(current())) {
        ++offset;
      }
      if (first != '.' && current() == '.') {
        ++offset;
        while (digit(current())) {
          ++offset;
        }
      }
      if (current() == 'e' || current() == 'E') {
        ++offset;
        if (current() == '+' || current() == '-') { ++offset; }
        if (!digit(current())) {
          throw std::invalid_argument("Missing exponent digits in number at character " +
                                      std::to_string(position));
        }
        while (digit(current())) {
          ++offset;
        }
      }
      if (letter(current())) {
        throw std::invalid_argument("Invalid numeric literal at character " +
                                    std::to_string(position));
      }
      emit(Kind::number);
    } else if (letter(first)) {
      while (letter(current()) || digit(current()) || current() == '$') {
        ++offset;
      }
      emit(Kind::word);
    } else if ((first == '<' && current() == '>') ||
               ("!<>"sv.find(first) != std::string_view::npos && current() == '=')) {
      ++offset;
      emit(Kind::symbol);
    } else if ("(),.;*+/=<>%-"sv.find(first) != std::string_view::npos) {
      emit(Kind::symbol);
    } else {
      throw std::invalid_argument("Invalid SQL token at character " + std::to_string(position));
    }
    // Count UTF-8 leading bytes so multibyte characters occupy one diagnostic position.
    for (unsigned char byte : sql.substr(start, offset - start)) {
      if ((byte & 0xc0) != 0x80) { ++position; }
    }
  }
  tokens.push_back({Kind::end, "<end>", position});
  return tokens;
}

std::string unquote(std::string_view raw)
{
  std::string value;
  for (std::size_t char_idx = 1; char_idx < raw.size() - 1; ++char_idx) {
    value += raw[char_idx];
    if (raw[char_idx] == raw.front()) { ++char_idx; }
  }
  return value;
}

std::string Token::identifier() const
{
  if (kind == Kind::quoted) { return unquote(raw); }
  std::string word{raw};
  std::ranges::transform(word, word.begin(), ascii_lower);
  return word;
}

struct Infix {
  int precedence;
  std::optional<BinaryOp> op;
};

// BETWEEN, IN, IS and NOT require their own grammar at comparison precedence.
Infix infix(Token const& token)
{
  static constexpr std::pair<std::string_view, Infix> operators[] = {
    {"+", {40, BinaryOp::add}},
    {"-", {40, BinaryOp::subtract}},
    {"*", {50, BinaryOp::multiply}},
    {"/", {50, BinaryOp::divide}},
    {"%", {50, BinaryOp::modulo}},
    {"=", {30, BinaryOp::equal}},
    {"<>", {30, BinaryOp::not_equal}},
    {"!=", {30, BinaryOp::not_equal}},
    {"<", {30, BinaryOp::less}},
    {"<=", {30, BinaryOp::less_equal}},
    {">", {30, BinaryOp::greater}},
    {">=", {30, BinaryOp::greater_equal}},
    {"and", {20, BinaryOp::logical_and}},
    {"or", {10, BinaryOp::logical_or}},
    {"like", {30, BinaryOp::like}},
  };
  if (token.matches("between") || token.matches("in") || token.matches("is") ||
      token.matches("not")) {
    return {30, {}};
  }
  for (auto const& [text, info] : operators) {
    if (token.matches(text)) { return info; }
  }
  return {-1, {}};
}

class Parser {
 public:
  explicit Parser(std::string_view sql) : tokens{tokenize(sql)} {}

  Query parse()
  {
    if (!starts_query()) { throw NotImplementedError{"Only SELECT statements are implemented"}; }
    Query result = query();
    accept(";");
    if (peek().kind != Kind::end) {
      throw NotImplementedError{"Unsupported trailing SQL at character " +
                                std::to_string(peek().position) + ": '" + std::string{peek().raw} +
                                "'"};
    }
    return result;
  }

 private:
  std::vector<Token> const tokens;
  std::size_t cursor = 0;
  int depth          = 0;

  // Bound native stack use for nested queries, parentheses and unary operators.
  struct Nesting {
    int& depth;
    explicit Nesting(int& level) : depth{level}
    {
      if (++depth > max_nesting_depth) { throw std::invalid_argument("SQL nesting is too deep"); }
    }
    ~Nesting() { --depth; }
  };

  Token const& peek() const { return tokens[cursor]; }
  bool starts_query() const { return peek().matches("select") || peek().matches("with"); }

  [[noreturn]] void error(std::string const& message) const
  {
    throw std::invalid_argument(message + " at character " + std::to_string(peek().position) +
                                ", got '" + std::string{peek().raw} + "'");
  }

  Token const& take()
  {
    if (peek().kind == Kind::end) { error("Unexpected end of SQL"); }
    return tokens[cursor++];
  }

  bool accept(std::string_view value)
  {
    if (!peek().matches(value)) { return false; }
    take();
    return true;
  }

  void need(std::string_view value)
  {
    if (!accept(value)) { error("Expected '" + std::string{value} + "'"); }
  }

  std::string identifier()
  {
    if (!identifier_token(peek())) { error("Expected identifier"); }
    return take().identifier();
  }

  std::uint64_t limit_value()
  {
    std::string_view const raw = peek().raw;
    std::uint64_t value;
    auto const [end, error_code] = std::from_chars(raw.data(), raw.data() + raw.size(), value);
    if (error_code == std::errc::result_out_of_range) { error("LIMIT exceeds UINT64"); }
    if (error_code != std::errc{} || end != raw.data() + raw.size()) {
      error("LIMIT requires a nonnegative integer");
    }
    take();
    return value;
  }

  std::optional<std::string> alias()
  {
    if (accept("as") || identifier_token(peek())) { return identifier(); }
    return std::nullopt;
  }

  Names column_names()
  {
    Names names;
    if (accept("(")) {
      do {
        names.push_back(identifier());
      } while (accept(","));
      need(")");
    }
    return names;
  }

  Subquery subquery()
  {
    auto result = std::make_shared<Query>(query());
    need(")");
    return result;
  }

  Source source(JoinKind join = JoinKind::none)
  {
    Source result;
    result.join = join;
    if (accept("(")) {
      result.value = subquery();
    } else {
      result.value = identifier();
      if (accept(".")) {
        throw NotImplementedError{"Qualified catalog/schema names are not implemented"};
      }
    }
    result.alias = alias();
    if (result.alias) { result.columns = column_names(); }
    if (peek().matches("using")) { throw NotImplementedError{"JOIN USING is not implemented"}; }
    if (join == JoinKind::none || join == JoinKind::cross) {
      if (peek().matches("on")) {
        error("ON is only allowed with INNER, LEFT, RIGHT or FULL JOIN");
      }
    } else {
      need("on");
      result.on = expression();
    }
    return result;
  }

  Expressions expression_list()
  {
    Expressions values;
    do {
      values.push_back(expression());
    } while (accept(","));
    return values;
  }

  Query query();
  Expr call(std::string const& name);
  Expr prefix();
  Expr expression(int minimum = 0);
};

Query Parser::query()
{
  Nesting guard{depth};
  Query result;
  if (accept("with")) {
    if (accept("recursive")) { throw NotImplementedError{"Recursive CTEs are not implemented"}; }
    do {
      std::string name = identifier();
      Names columns    = column_names();
      need("as");
      need("(");
      result.ctes.push_back({std::move(name), std::move(columns), subquery()});
    } while (accept(","));
  }
  need("select");
  result.distinct = accept("distinct");
  if (!result.distinct) { accept("all"); }
  do {
    Expr value = expression();
    result.outputs.emplace_back(std::move(value), alias());
  } while (accept(","));
  if (!accept("from")) { throw NotImplementedError{"SELECT without FROM is not implemented"}; }
  result.sources.push_back(source());
  while (true) {
    if (accept(",")) {
      result.sources.push_back(source());
      continue;
    }
    JoinKind join = JoinKind::inner;
    if (accept("left")) {
      join = JoinKind::left;
    } else if (accept("right")) {
      join = JoinKind::right;
    } else if (accept("full")) {
      join = JoinKind::full;
    } else if (accept("cross")) {
      join = JoinKind::cross;
    } else if (!accept("inner") && !peek().matches("join")) {
      break;
    }
    if (join == JoinKind::left || join == JoinKind::right || join == JoinKind::full) {
      accept("outer");
    }
    need("join");
    result.sources.push_back(source(join));
  }
  if (accept("where")) { result.where = expression(); }
  if (accept("group")) {
    need("by");
    result.groups = expression_list();
  }
  if (accept("having")) { result.having = expression(); }
  if (accept("order")) {
    need("by");
    do {
      Expr value           = expression();
      bool const ascending = !accept("desc");
      if (ascending) { accept("asc"); }
      bool nulls_first = false;
      if (accept("nulls")) {
        nulls_first = accept("first");
        if (!nulls_first) { need("last"); }
      }
      result.order.push_back({std::move(value), ascending, nulls_first});
    } while (accept(","));
  }
  if (accept("limit")) { result.limit = limit_value(); }
  return result;
}

Expr Parser::call(std::string const& name)
{
  if (accept(")")) { return make(FunctionCall{name, {}}); }
  bool const distinct = accept("distinct");
  Expressions arguments{expression()};
  if (name == "substring" && accept("from")) {
    arguments.push_back(expression());
    need("for");
    arguments.push_back(expression());
  } else {
    while (accept(",")) {
      arguments.push_back(expression());
    }
  }
  need(")");
  return make(FunctionCall{name, std::move(arguments), distinct});
}

Expr Parser::prefix()
{
  Token const& token = take();
  if (token.kind == Kind::string) { return make(StringLiteral{unquote(token.raw)}); }
  if (token.kind == Kind::number) { return make(NumberLiteral{std::string{token.raw}}); }
  if (token.matches("(")) {
    if (starts_query()) { return make(ScalarSubquery{subquery()}); }
    Expr value = expression();
    need(")");
    return value;
  }
  if (token.matches("+") || token.matches("-")) {
    return make(UnaryExpr{token.matches("+") ? UnaryOp::plus : UnaryOp::minus, expression(60)});
  }
  if (token.matches("not")) { return make(UnaryExpr{UnaryOp::logical_not, expression(25)}); }
  if (token.matches("exists")) {
    need("(");
    return make(ExistsExpr{subquery()});
  }
  if (token.matches("*")) { return make(Wildcard{}); }
  if (token.matches("date") && peek().kind == Kind::string) {
    return make(CastExpr{expression(60), "date"});
  }
  if (token.matches("interval")) {
    throw NotImplementedError{"INTERVAL expressions are not implemented"};
  }
  if (token.matches("cast")) {
    need("(");
    Expr child = expression();
    need("as");
    std::string name = identifier();
    if (peek().matches("(")) {
      throw NotImplementedError{"SQL CAST with type parameters is not implemented"};
    }
    need(")");
    return make(CastExpr{std::move(child), std::move(name)});
  }
  if (token.matches("extract")) {
    need("(");
    if (!accept("year")) { throw NotImplementedError{"EXTRACT only supports YEAR"}; }
    need("from");
    Expr child = expression();
    need(")");
    return make(FunctionCall{"year", {child}});
  }
  if (token.matches("case")) {
    CaseExpr result;
    Expr base;
    if (!peek().matches("when")) { base = expression(); }
    need("when");
    do {
      Expr condition = expression();
      need("then");
      if (base) { condition = make(BinaryExpr{BinaryOp::equal, base, condition}); }
      result.branches.emplace_back(std::move(condition), expression());
    } while (accept("when"));
    result.otherwise = accept("else") ? expression() : make(NullLiteral{});
    need("end");
    return make(std::move(result));
  }
  if (token.matches("null")) { return make(NullLiteral{}); }
  if (token.matches("true") || token.matches("false")) {
    return make(BooleanLiteral{token.matches("true")});
  }
  if (!identifier_token(token)) {
    throw std::invalid_argument("Unexpected expression token '" + std::string{token.raw} +
                                "' at character " + std::to_string(token.position));
  }
  std::string name = token.identifier();
  if (accept("(")) { return call(name); }
  Names names{name};
  while (accept(".")) {
    if (accept("*")) { return make(Wildcard{std::move(names)}); }
    names.push_back(identifier());
  }
  return make(ColumnRef{std::move(names)});
}

// Parse a prefix, then consume operators at or above the requested binding strength.
Expr Parser::expression(int minimum)
{
  Nesting guard{depth};
  Expr left        = prefix();
  int chain_length = 0;
  while (true) {
    Infix info        = infix(peek());
    int const binding = info.precedence;
    if (binding < minimum) { break; }
    if (++chain_length > max_chain_length) { error("Too many consecutive SQL operators"); }
    bool const negate = accept("not");
    if (negate) { info = infix(peek()); }
    Token const& op = take();
    if (negate && !op.matches("in") && !op.matches("like") && !op.matches("between")) {
      error("Expected IN, LIKE or BETWEEN after NOT");
    }
    if (op.matches("between")) {
      Expr low = expression(binding + 1);
      need("and");
      Expr high = expression(binding + 1);
      left      = make(BinaryExpr{BinaryOp::logical_and,
                                  make(BinaryExpr{BinaryOp::greater_equal, left, low}),
                                  make(BinaryExpr{BinaryOp::less_equal, left, high})});
    } else if (op.matches("in")) {
      need("(");
      if (starts_query()) {
        left = make(InExpr{left, subquery()});
      } else {
        left = make(InExpr{left, expression_list()});
        need(")");
      }
    } else if (op.matches("is")) {
      bool const negated = accept("not");
      need("null");
      left = make(IsNullExpr{left, negated});
    } else {
      left = make(BinaryExpr{info.op.value(), left, expression(binding + 1)});
    }
    if (negate) { left = make(UnaryExpr{UnaryOp::logical_not, left}); }
  }
  return left;
}

}  // namespace

Query parse(std::string_view sql) { return Parser{sql}.parse(); }

}  // namespace dbcompiler::sql
