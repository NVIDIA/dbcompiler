/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/plan/base.hpp>
#include <dbcompiler/types.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace dbcompiler {
class Catalog;

namespace sql {

/**
 * @brief Bound SQL query ready for compilation, paired with its output schema metadata.
 *
 * Returned by `plan_sql()`. `names` and `types` are aligned positionally with the columns produced
 * by `plan`, in `SELECT` projection order.
 */
struct BoundQuery {
  /// Root of the immutable physical plan tree. Non-null when returned by `plan_sql()`.
  std::shared_ptr<PlanNode const> plan;
  /// Output column names in `SELECT` order, taken from explicit aliases or derived from
  /// expressions. Names may repeat.
  std::vector<std::string> names;
  /// Output column types (including nullability and decimal scale) in `SELECT` order, matching
  /// `names` in length and position.
  std::vector<DataType> types;
};

/**
 * @brief Parses and binds one SQL `SELECT` statement into a physical plan ready for compilation.
 *
 * Accepts a single `SELECT` statement (optionally preceded by a non-recursive `WITH` clause and
 * optionally followed by one trailing semicolon) and lowers it to `PlanNode`s against the schemas
 * registered in `catalog`. Binding consults only registered schemas and reads no table data, so
 * queries can be planned before tables are loaded. The returned `BoundQuery` owns all plan nodes
 * and metadata strings, so `statement` does not need to outlive the call.
 *
 * Integer and fixed-point arithmetic, including decimal rescaling, may overflow silently during
 * execution without a diagnostic.
 *
 * The binder inserts no exchanges to distribute or gather rows across instances. The compiled plan
 * must therefore run with one execution instance, and executing it with more than one instance
 * throws `NotImplementedError`.
 *
 * @param[in] catalog   Catalog whose registered table schemas are consulted during binding.
 * @param[in] statement UTF-8 SQL text containing one `SELECT` statement.
 *
 * @return Bound query plan and output column metadata in `SELECT` order.
 *
 * @throws std::invalid_argument for malformed SQL, unknown or ambiguous columns.
 * @throws LogicError if a referenced table is not registered in `catalog`.
 * @throws NotImplementedError for unsupported SQL constructs.
 */
[[nodiscard]] BoundQuery plan_sql(Catalog const& catalog, std::string_view statement);

}  // namespace sql
}  // namespace dbcompiler
