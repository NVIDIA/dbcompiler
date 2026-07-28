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

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/types.hpp>

#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Output of emit_reduce: one libNVVM bitcode buffer holding the four
 * `aggregate_*` symbols, an optional filter bitcode buffer, plus the byte size and output column
 * types of the aggregate state. Feeds directly into ReduceCodeContainer's NVVM ctors.
 *
 * The filter source is empty when emit_reduce is called without a predicate. The state size and
 * output column types are reported alongside the bitcode so the caller does not need to mirror the
 * emitter's SUM-output rule (INT32 -> INT64, DECIMAL64(s) -> DECIMAL64(s)).
 */
struct ReduceBitcode {
  NvvmSource aggregate_source;
  NvvmSource filter_source;
  SizeType state_size;
  std::vector<DataType> output_column_types;
};

/**
 * @brief Emits reduce aggregate bitcode, and optionally filter bitcode, from a predicate AST and a
 * list of aggregates.
 *
 * Current limitations:
 *   - exactly one `Aggregate` (multi-aggregate layout is deferred).
 *   - `function_ == AggregateFunction::SUM`.
 *   - input type is INT32 (accumulator INT64) or DECIMAL64(s) (accumulator
 *     DECIMAL64(s) -- SUM preserves the scale).
 *   - input expression must be non-nullable.
 *
 * @param[in] predicate Optional root of the filter predicate AST. When non-null, must have BOOL
 * type.
 * @param[in] aggregates List of aggregates to lower.
 * @param[in] input_column_types Element type of each input column, in column order. Slot
 * assignment depends on these, so they must describe the table the ReduceOperator is given.
 * @param[in] preload_columns Indices of input columns staged into shared memory. Must match the
 * set passed to ReduceOperator.
 * @param[in] bitpacked_columns Indices of FOR-bitpack encoded input columns. Must match the
 * columns the ReduceOperator fills as FOR-bitpacked.
 * @param[in] pos_list_columns Indices of input columns read through a position list. Must match
 * the input table's position-list-backed columns.
 *
 * @return Bitcode buffers, state size, and output column types.
 */
[[nodiscard]] ReduceBitcode emit_reduce(Expression const* predicate,
                                        std::vector<AggregationNode::Aggregate> const& aggregates,
                                        std::vector<DataType> const& input_column_types,
                                        std::vector<SizeType> const& preload_columns   = {},
                                        std::vector<SizeType> const& bitpacked_columns = {},
                                        std::vector<SizeType> const& pos_list_columns  = {});

}  // namespace dbcompiler
