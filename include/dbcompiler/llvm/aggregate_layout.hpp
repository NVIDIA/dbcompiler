/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/types.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief One value accumulated in the shared aggregate state.
 *
 * Aggregates share an accumulator when its kind, size, and input match. SUM and AVG can share the
 * numerator when both require a 64-bit sum or both require a 128-bit sum. AVG also uses the row
 * count, which it can share with COUNT(*). Repeated MIN, MAX, or COUNT(column) outputs can reuse
 * the corresponding accumulator for the same input.
 */
struct PartialAccumulator {
  /// How the accumulator combines the values it receives.
  enum class Kind {
    sum,    ///< Sum of `input`'s per-row value.
    count,  ///< Count of rows or valid input values.
    min,    ///< Minimum of `input`'s per-row value.
    max,    ///< Maximum of `input`'s per-row value.
  };

  Kind kind;
  /// Size of the accumulated value in bytes. It is 8 for a signed 64-bit integer and 16 for a
  /// signed 128-bit integer, which is stored with its low 64 bits first.
  SizeType size_bytes;
  /// Position of the value in the state, in bytes from the start of the state.
  SizeType offset_bytes;
  /// Expression folded into the state. `count` uses null for COUNT(*) and a column reference for
  /// COUNT(column). Held as a shared_ptr so the layout stays valid even if it outlives the
  /// originating `AggregationNode`/aggregate vector.
  std::shared_ptr<Expression const> input;
};

/** Returns whether `partial` accumulates a 128-bit value. */
[[nodiscard]] inline bool is_wide(PartialAccumulator const& partial)
{ return partial.size_bytes == 2 * sizeof(int64_t); }

/**
 * @brief Returns whether `partial` is a 128-bit minimum or maximum.
 *
 * Threads replace such a value with a single instruction that requires a 16-byte aligned address.
 * Every other value needs an 8-byte aligned address. That includes a 128-bit sum, because threads
 * add to its two 64-bit halves separately.
 */
[[nodiscard]] inline bool is_wide_extremum(PartialAccumulator const& partial)
{
  return is_wide(partial) && (partial.kind == PartialAccumulator::Kind::min ||
                              partial.kind == PartialAccumulator::Kind::max);
}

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
  /// Final column type. Native SUM preserves decimal width, COUNT returns INT64, native AVG
  /// truncates toward zero at its input scale, and AVG_FLOAT64 returns nullable FLOAT64.
  DataType output_type;
  int32_t input_scale = 0;  ///< Decimal scale used when finalizing a floating average.
};

/**
 * @brief Deduplicated layout of the aggregate state and the output->partial mapping.
 *
 * `partials` lists the unique accumulators in the order the aggregates first use them. Each one
 * records where its value sits in the state. `outputs` mirrors the input aggregate list (one entry
 * per `AggregationNode::Aggregate`, in the same order) and points each output at the partial or
 * partials it reads.
 */
struct AggregateLayout {
  std::vector<PartialAccumulator> partials;
  std::vector<AggregateOutput> outputs;
  /// Size of one state in bytes. It is a multiple of `state_alignment`, so it can exceed the bytes
  /// that the partials occupy.
  SizeType state_size_bytes;
  /// Alignment in bytes that the address of every state must have. It is 16 when the state holds a
  /// 128-bit minimum or maximum, and 8 otherwise.
  SizeType state_alignment{alignof(int64_t)};
};

/**
 * @brief Builds the shared-state layout for a list of aggregates.
 *
 * Maps each input aggregate to the partial accumulators it needs, deduplicates compatible
 * accumulators so aggregates can share state, and assigns non-overlapping byte offsets within
 * `state_size_bytes`. When a state starts on a `state_alignment` boundary, every 128-bit minimum
 * or maximum sits on a 16-byte boundary and every other accumulator sits on an 8-byte boundary.
 *
 * @param[in] aggregates Aggregates to lay out, in output order.
 * @return The deduplicated partial list, the per-aggregate output mapping, and the state size and
 *         alignment.
 */
[[nodiscard]] AggregateLayout build_aggregate_layout(
  std::vector<AggregationNode::Aggregate> const& aggregates);

/**
 * @brief Returns the storage DataType of each column of partial values in the local output.
 *
 * The local output has one column per entry of `layout.partials`, in the same order.
 */
[[nodiscard]] std::vector<DataType> partial_column_types(AggregateLayout const& layout);

}  // namespace dbcompiler
