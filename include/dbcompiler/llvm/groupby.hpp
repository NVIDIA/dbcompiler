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
 * fragments its kernel references. When a predicate is fused into the groupby, `has_filter` is
 * true and `filter_source` defines `filter_predicate`; otherwise `filter_source` is empty.
 *
 * `state_size` is the number of aggregate-state bytes allocated per group. The key index and type
 * vectors describe each output key; a derived fixed-width key uses `no_key_input_column` because
 * the extract fragment evaluates it rather than copying an input column. `partial_column_types`
 * describes the aggregate-state columns appended after the keys, with one entry per partial
 * accumulator.
 */
struct LocalGroupbyBitcode {
  NvvmSource hasher_source;      ///< Defines `row_hash`.
  NvvmSource comparator_source;  ///< Defines `row_equal`.
  NvvmSource init_source;        ///< Defines `aggregate_init`.
  NvvmSource update_source;      ///< Defines the local `aggregate_update`.
  NvvmSource extract_source;     ///< Defines the local `aggregate_extract`.
  NvvmSource filter_source;      ///< Defines `filter_predicate`; empty unless filtered.
  bool has_filter;
  SizeType state_size;
  std::vector<SizeType> key_input_column_indices;
  std::vector<DataType> key_column_types;
  std::vector<DataType> partial_column_types;
};

/**
 * @brief Assembled GLOBAL-phase groupby code + metadata. Same shape as the local variant but
 * `aggregate_extract` writes finals and there is no filter. `aggregate_update` behavior is chosen
 * by `input_mode`. `final_column_types` are the final output's aggregate columns.
 * Independent run aggregation populates only `run_source` and metadata. Its aggregate columns
 * contain per-run values rather than complete groups.
 */
struct GlobalGroupbyBitcode {
  NvvmSource run_source;         ///< Defines `aggregate_run` only for independent run aggregation.
  NvvmSource hasher_source;      ///< Defines `row_hash`.
  NvvmSource comparator_source;  ///< Defines 32-bit `row_equal`.
  NvvmSource row_pack_source;    ///< Defines `row_pack` when the query enables packed keys.
  NvvmSource row_unpack_source;  ///< Defines `row_unpack` when the query enables packed keys.
  NvvmSource init_source;        ///< Defines `aggregate_init`.
  NvvmSource update_source;      ///< Defines the global `aggregate_update`.
  NvvmSource extract_source;     ///< Defines the global `aggregate_extract`.
  bool has_row_pack{false};
  bool uses_rle_runs{false};
  SizeType state_size;
  std::vector<SizeType> key_input_column_indices;
  std::vector<DataType> key_column_types;
  std::vector<DataType> final_column_types;
};

/**
 * @brief Hash and packed-key fragments for probing a packed global-groupby table.
 */
struct PackedGroupbyKeyBitcode {
  NvvmSource hasher_source;    ///< Defines `row_hash`.
  NvvmSource row_pack_source;  ///< Defines `row_pack`.
  std::vector<DataType> key_column_types;
};

/**
 * @brief Assembles the local groupby bitcode and metadata from a (possibly null) predicate,
 * the grouping keys, and the aggregates. A non-null predicate is lowered to a fused filter.
 *
 * Preload staging is configured per phase. `mapping_preload_columns` is baked into the
 * mapping-phase fragments (`row_hash`, `row_equal`, and the filter), so it should name the key and
 * filter columns to stage for the preaggregation mapping kernel. `aggregate_preload_columns` is
 * baked into `aggregate_update`, so it should name the measure columns to stage for the aggregate
 * kernel. Both sets are recorded on the emitted sources, so the LocalGroupbyCodeContainer built
 * from them is the single authority the operator stages from; the non-preaggregation accumulate
 * kernel runs both fragments in one pass and stages the union of the two sets.
 *
 * `hash_function` selects how each row's key is mapped into the local hash table.
 *
 * Non-nullable fixed-width keys may be derived expressions and are evaluated for hashing,
 * comparison, and extraction. STRING keys must remain bare column references because runtime
 * varlen ownership handling needs a concrete source column. `keys` must not be empty; keyless
 * aggregation is emitted by the reduce path instead.
 */
[[nodiscard]] LocalGroupbyBitcode emit_local_groupby(
  Expression const* predicate,
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& mapping_preload_columns,
  std::vector<SizeType> const& aggregate_preload_columns,
  AggregationNode::HashFunction hash_function = AggregationNode::HashFunction::xxhash32);

/**
 * @brief Output interface for a local groupby, used by the subsequent global phase.
 *
 * A local phase writes its group keys first and partial accumulators afterward as unencoded columns
 * without position lists. The descriptors and rewritten key expressions are returned together
 * because the global phase must address key positions in the local-output table, not reuse their
 * original input-column indices.
 */
struct LocalOutputInterface {
  std::vector<ColumnDescriptor> columns;  ///< Key columns followed by partial columns.
  /// One bare column reference per key, addressing that key's position in `columns`.
  std::vector<std::shared_ptr<Expression const>> keys;
};

/**
 * @brief Describes the table a local groupby writes, given the column types it reports.
 */
[[nodiscard]] LocalOutputInterface describe_local_output(
  std::vector<DataType> const& key_column_types, std::vector<DataType> const& partial_column_types);

/**
 * @brief Selects how a global groupby interprets its input rows.
 *
 * A global groupby can combine partial accumulators, fold raw rows, or fold the logical rows of an
 * RLE key run. All modes produce final aggregate values.
 */
enum class GlobalGroupbyInputMode {
  /// Combine partial accumulators from rows produced by a local groupby.
  merge_partials,
  /// Fold aggregate inputs from raw rows directly into the global state.
  fold_rows,
  /// Fold aggregate inputs from every logical row represented by an RLE key run.
  fold_rle_runs,
};

/**
 * @brief Emits the hash and packed-key functions for supported fixed-width group keys.
 *
 * Keys may be non-nullable INT32, DATE, INT64, or DECIMAL64 expressions whose total width does not
 * exceed the global groupby's 64-bit packed representation. This is the probe-side counterpart of
 * the fragments emitted for a packed global groupby.
 */
[[nodiscard]] PackedGroupbyKeyBitcode emit_packed_groupby_keys(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& preload_columns,
  AggregationNode::HashFunction hash_function = AggregationNode::HashFunction::xxhash32);

/**
 * @brief Emits device fragments and execution metadata for a global groupby.
 *
 * Non-nullable fixed-width keys may be derived expressions; STRING keys must remain bare column
 * references. With `merge_partials`, the input must contain the keys followed by the partial
 * accumulator columns; `describe_local_output()` produces the corresponding descriptors and
 * rewritten keys. With `fold_rows` and `fold_rle_runs`, the keys and aggregate input expressions
 * address the raw input columns directly.
 *
 * `preload_columns` is compiled into the fragments and recorded on their sources, so the
 * GlobalGroupbyCodeContainer built from them is the single authority the operator stages from.
 *
 * `hash_function` selects how each row's key is mapped into the global hash table.
 *
 * `keys` must not be empty; keyless aggregation is emitted by the reduce path instead.
 */
[[nodiscard]] GlobalGroupbyBitcode emit_global_groupby(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& preload_columns,
  GlobalGroupbyInputMode input_mode,
  AggregationNode::HashFunction hash_function = AggregationNode::HashFunction::xxhash32);

/**
 * @brief Emits fragments that produce one aggregate row per dense RLE key run.
 *
 * The key must be one non-nullable, packable column with plain run ends. Aggregate expressions
 * must not read the key, and AVG is not supported. Equal keys in different runs remain separate.
 * Only `run_source` and metadata are populated. The generated function owns a private state,
 * reduces one run without atomics, and writes its key and aggregate values to the output row.
 */
[[nodiscard]] GlobalGroupbyBitcode emit_rle_run_aggregate(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  std::vector<ColumnDescriptor> const& input_columns);

}  // namespace dbcompiler
