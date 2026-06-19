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

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Output of emit_groupby_local_aggregate: one libNVVM bitcode buffer with the local
 * groupby `aggregate_init` and `aggregate_update` symbols, the shared-state byte size, and the
 * partial output column types (the local phase emits one column per shared partial).
 *
 * NOTE: this is the local-phase *aggregate* portion only (init + update over the shared partial
 * state). The grouping `row_hash` / `row_equal` and the key-aware `aggregate_extract` are emitted
 * by the full groupby emitter once key codegen lands; until then this bitcode is not yet
 * complete enough to feed LocalGroupbyCodeContainer (which needs all five symbols).
 */
struct GroupbyLocalAggregateBitcode {
  NvvmSource aggregate_source;
  SizeType state_size;
  std::vector<DataType> partial_column_types;
};

/**
 * @brief Emits the local groupby aggregate (`aggregate_init` + `aggregate_update`) as bitcode,
 * plus the state size and partial column types. The LLVMContext is created and destroyed
 * internally.
 */
[[nodiscard]] GroupbyLocalAggregateBitcode emit_groupby_local_aggregate(
  std::vector<AggregationNode::Aggregate> const& aggregates);

/**
 * @brief Output of emit_groupby_global_aggregate: one libNVVM bitcode buffer with the global
 * groupby `aggregate_init` and `aggregate_update` symbols, the shared-state byte size, and the
 * partial column types the global update consumes (identical to the local phase's partial
 * output columns).
 *
 * NOTE: like the local variant, this is the *aggregate* portion only -- it does not yet include
 * `row_hash` / `row_equal` or the key-aware `aggregate_extract`, so it is not yet complete enough
 * to feed GlobalGroupbyCodeContainer.
 */
struct GroupbyGlobalAggregateBitcode {
  NvvmSource aggregate_source;
  SizeType state_size;
  std::vector<DataType> partial_column_types;
};

/**
 * @brief Emits the global groupby aggregate (`aggregate_init` + `aggregate_update`) as bitcode,
 * plus the state size and partial column types. The LLVMContext is created and destroyed
 * internally.
 */
[[nodiscard]] GroupbyGlobalAggregateBitcode emit_groupby_global_aggregate(
  std::vector<AggregationNode::Aggregate> const& aggregates, SizeType num_key_columns);

/**
 * @brief Assembled LOCAL-phase groupby code + the metadata LocalGroupbyOperator needs.
 *
 * `groupby_source` holds the five groupby symbols (`row_hash`, `row_equal`, `aggregate_init`,
 * local `aggregate_update`, local `aggregate_extract`) in one module. When the aggregation has a
 * predicate it is fused: `filter_source` carries `filter_predicate` as a separate module and
 * `has_filter` is true (feed both to the filtered container ctor); otherwise `has_filter` is
 * false and `filter_source` is empty. `partial_column_types` are the local output's aggregate
 * columns (one per shared partial); the key columns are described by `key_input_column_indices`
 * (input column backing each output key) and `key_column_types`.
 */
struct GroupbyLocalBitcode {
  NvvmSource groupby_source;
  NvvmSource filter_source;
  bool has_filter;
  SizeType state_size;
  std::vector<SizeType> key_input_column_indices;
  std::vector<DataType> key_column_types;
  std::vector<DataType> partial_column_types;
};

/**
 * @brief Assembled GLOBAL-phase groupby code + metadata. Same shape as the local variant but the
 * `aggregate_update` merges partials, `aggregate_extract` writes finals, and there is no filter.
 * `final_column_types` are the final output's aggregate columns (one per output aggregate).
 */
struct GroupbyGlobalBitcode {
  NvvmSource groupby_source;
  SizeType state_size;
  std::vector<SizeType> key_input_column_indices;
  std::vector<DataType> key_column_types;
  std::vector<DataType> final_column_types;
};

/**
 * @brief Assembles the LOCAL-phase groupby bitcode and metadata from a (possibly null) predicate,
 * the grouping keys, and the aggregates. A non-null predicate is lowered to a fused filter.
 */
[[nodiscard]] GroupbyLocalBitcode emit_local_groupby(
  Expression const* predicate,
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates);

/**
 * @brief Assembles the GLOBAL-phase groupby bitcode and metadata from the keys and aggregates.
 */
[[nodiscard]] GroupbyGlobalBitcode emit_global_groupby(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates);

}  // namespace dbcompiler
