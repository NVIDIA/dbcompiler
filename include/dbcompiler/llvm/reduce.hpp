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
#include <dbcompiler/plan/column_descriptor.hpp>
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
 * output column types are reported alongside the bitcode so the caller does not need to mirror
 * the emitter's output-type rules (SUM(INT32/INT64) -> INT64,
 * SUM/AVG(DECIMAL64(s)) -> DECIMAL64(s), COUNT -> INT64).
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
 * The aggregates are laid out by `build_aggregate_layout`, so the supported set matches the
 * groupby emitters: any number of SUM(INT32, INT64, or DECIMAL64), COUNT(*), and AVG(DECIMAL64)
 * aggregates over non-nullable input expressions, with equivalent inputs sharing one partial
 * accumulator. MIN/MAX and nullable inputs are rejected with NotImplementedError.
 *
 * With no matching rows the extracted row holds each aggregate's zero state (SUM and COUNT are 0,
 * and AVG extracts 0 rather than SQL's NULL, since the output columns are non-nullable).
 *
 * @param[in] predicate Optional root of the filter predicate AST. When non-null, must have BOOL
 * type.
 * @param[in] aggregates List of aggregates to lower.
 * @param[in] input_columns Type and encoding of each input column, in column order. Slot assignment
 * and the emitted reads depend on these, so they must describe the table the ReduceOperator is
 * given.
 * @param[in] preload_columns Indices of input columns staged into shared memory. Must match the
 * set passed to ReduceOperator.
 *
 * @return Bitcode buffers, state size, and output column types.
 */
[[nodiscard]] ReduceBitcode emit_reduce(Expression const* predicate,
                                        std::vector<AggregationNode::Aggregate> const& aggregates,
                                        std::vector<ColumnDescriptor> const& input_columns,
                                        std::vector<SizeType> const& preload_columns = {});

}  // namespace dbcompiler
