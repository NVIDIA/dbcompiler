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
 * @brief Bitcode fragments and execution metadata for the local groupby phase.
 *
 * Each `NvvmSource` contains one device symbol, allowing each link unit to consume only the
 * fragments its kernel references and allowing identical fragments to be deduplicated. When a
 * predicate is fused into the groupby, `has_filter` is true and `filter_source` defines
 * `filter_predicate`; otherwise `filter_source` is empty.
 *
 * `state_size` is the number of aggregate-state bytes allocated per group. The key index and type
 * vectors describe the input column copied into each output key column. `partial_column_types`
 * describes the aggregate-state columns appended after the keys, with one entry per partial
 * accumulator.
 */
struct LocalGroupbyBitcode {
  NvvmSource hasher_source;      ///< Defines `row_hash`.
  NvvmSource comparator_source;  ///< Defines `row_equal`.
  NvvmSource init_source;        ///< Defines `aggregate_init`.
  NvvmSource update_source;      ///< Defines the local `aggregate_update`.
  NvvmSource extract_source;     ///< Defines the local `aggregate_extract`.
  NvvmSource filter_source;      ///< Defines `filter_predicate`; empty unless has_filter.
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
struct GlobalGroupbyBitcode {
  NvvmSource hasher_source;      ///< Defines `row_hash`.
  NvvmSource comparator_source;  ///< Defines `row_equal`.
  NvvmSource init_source;        ///< Defines `aggregate_init`.
  NvvmSource update_source;      ///< Defines the global `aggregate_update`.
  NvvmSource extract_source;     ///< Defines the global `aggregate_extract`.
  SizeType state_size;
  std::vector<SizeType> key_input_column_indices;
  std::vector<DataType> key_column_types;
  std::vector<DataType> final_column_types;
};

/**
 * @brief Assembles the local groupby bitcode and metadata from a (possibly null) predicate,
 * the grouping keys, and the aggregates. A non-null predicate is lowered to a fused filter.
 *
 * Preload staging is configured per phase. `mapping_preload_columns` is baked into the
 * mapping-phase fragments (`row_hash`, `row_equal`, and the filter), so it should name the key and
 * filter columns the caller stages for the preaggregation mapping kernel.
 * `aggregate_preload_columns` is baked into `aggregate_update`, so it should name the measure
 * columns staged for the aggregate kernel. The non-preaggregation accumulate kernel runs both
 * fragments in one pass, so it stages the union of the two sets. The operator must be
 * constructed with the same two sets.
 */
[[nodiscard]] LocalGroupbyBitcode emit_local_groupby(
  Expression const* predicate,
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  std::vector<DataType> const& input_column_types,
  std::vector<SizeType> const& mapping_preload_columns,
  std::vector<SizeType> const& aggregate_preload_columns,
  std::vector<SizeType> const& bitpacked_columns);

/**
 * @brief Assembles the global groupby bitcode and metadata from the keys and aggregates.
 */
[[nodiscard]] GlobalGroupbyBitcode emit_global_groupby(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  std::vector<DataType> const& input_column_types,
  std::vector<SizeType> const& preload_columns,
  std::vector<SizeType> const& bitpacked_columns);

}  // namespace dbcompiler
