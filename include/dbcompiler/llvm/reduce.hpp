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

[[nodiscard]] ReduceBitcode emit_reduce(Expression const* predicate,
                                        std::vector<AggregationNode::Aggregate> const& aggregates,
                                        std::vector<DataType> const& input_column_types,
                                        std::vector<SizeType> const& preload_columns       = {},
                                        std::vector<SizeType> const& bitpacked_columns     = {},
                                        std::vector<SizeType> const& pos_list_columns      = {});

}  // namespace dbcompiler
