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

#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/types.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief One slot in the shared aggregate state.
 *
 * A partial accumulator is the storage unit aggregates actually fold rows into. Several output
 * aggregates can share one partial: `SUM(x)` and `AVG(x)` share the same `SUM`-of-x partial,
 * duplicate `MIN(x)` or `MAX(x)` aggregates can share their corresponding value partials, and
 * Equal `COUNT(column)` expressions share a partial; `COUNT(*)` and every currently supported
 * non-nullable `AVG` share the row-count partial.
 */
struct PartialAccumulator {
  enum class Kind {
    sum,    ///< Sum of `input`'s per-row value.
    count,  ///< Count of rows or valid input values (stored i64-wide).
    min,    ///< Minimum of `input`'s per-row value.
    max,    ///< Maximum of `input`'s per-row value.
  };

  Kind kind;
  /// Expression folded into the state. `count` uses null for COUNT(*) and a column reference for
  /// COUNT(column). Held as a shared_ptr so the layout stays valid even if it outlives the
  /// originating `AggregationNode`/aggregate vector.
  std::shared_ptr<Expression const> input;
};

/**
 * @brief How one output aggregate reads the shared partials when materializing its column.
 *
 * `value_partial_idx` is valid for aggregates that read one value partial (`SUM`, `MIN`, `MAX`,
 * and the numerator side of `AVG`); `count_partial_idx` is valid for `COUNT` and `AVG`. The unused
 * index is left as `unused_partial`.
 */
struct AggregateOutput {
  static constexpr SizeType unused_partial = static_cast<SizeType>(-1);

  AggregationNode::AggregateFunction function;
  SizeType value_partial_idx;
  SizeType count_partial_idx;
  /// Final output column type for this aggregate (e.g. SUM(DECIMAL64(s)) -> DECIMAL64(s),
  /// COUNT -> INT64, AVG(DECIMAL64(s)) -> DECIMAL64(s) via floor division at extract).
  DataType output_type;
};

/**
 * @brief Deduplicated layout of the aggregate state and the output->partial mapping.
 *
 * `partials` lists the unique slots in state order; `outputs` mirrors the input aggregate list
 * (one entry per `AggregationNode::Aggregate`, in the same order) and points each output at the
 * partial slot(s) it reads.
 */
struct AggregateLayout {
  std::vector<PartialAccumulator> partials;
  std::vector<AggregateOutput> outputs;
  SizeType state_size_bytes;
};

/**
 * @brief Builds the shared-state layout for a list of aggregates.
 *
 * Decomposes each aggregate into the partials it requires and deduplicates them: `SUM(e)` needs
 * one `sum` partial, `COUNT(*)` needs the row-count partial, `COUNT(column)` needs a validity-count
 * partial for that column, and `AVG(e)` needs both a `sum` and the row count. Partials of the same
 * kind are merged when their input
 * expressions are equivalent (see note below), so `SUM(x)` and `AVG(x)` collapse onto one slot.
 *
 * Expression equivalence is intentionally narrow for now: two `ColumnRefExpression`s match when
 * they name the same column index, and any other expression matches only itself (pointer identity).
 *
 * @param[in] aggregates Aggregates to lay out, in output order.
 * @return The deduplicated partial list, the per-aggregate output mapping, and the state size.
 */
[[nodiscard]] AggregateLayout build_aggregate_layout(
  std::vector<AggregationNode::Aggregate> const& aggregates);

/**
 * @brief Returns the storage DataType of each partial slot, in state order.
 *
 * These are the local-phase partial output column types: a `sum` partial takes the SUM output
 * type of its input (INT32 -> INT64, INT64 -> INT64, DECIMAL64(s) -> DECIMAL64(s)); the `count`
 * partial is INT64, and supported MIN/MAX partials preserve their input type.
 */
[[nodiscard]] std::vector<DataType> partial_column_types(AggregateLayout const& layout);

}  // namespace dbcompiler
