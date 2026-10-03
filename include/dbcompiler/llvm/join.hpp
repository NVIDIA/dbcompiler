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
#include <dbcompiler/plan/column_descriptor.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

class Expression;

/// Which logical input the probe kernel streams.
enum class JoinProbeSide { left, right };

/**
 * @brief Generated fragments consumed by equality-join build and probe operators.
 */
struct EqualityJoinBitcode {
  NvvmSource build_hasher_source;  ///< Defines `row_hash_build`.
  NvvmSource probe_hasher_source;  ///< Defines `row_hash_probe`.
  NvvmSource predicate_source;     ///< Defines 32-bit `row_predicate(probe, build)`.
};

/**
 * @brief Emits the hashers and match predicate shared by equality join variants.
 *
 * Keys currently must be bare, non-nullable column references. The emitted predicate compares
 * paired keys in order, stops at the first mismatch, and then evaluates `residual_predicate`, when
 * present. Side-scoped references may read either input; unscoped residual references are rejected.
 * Hashers and the predicate honor the supplied column descriptors, including position lists and
 * supported encodings. `row_predicate` returns a 32-bit zero or one at the external ABI boundary.
 *
 * `row_predicate` receives the probe side first and the build side second. `probe_side` maps those
 * physical roles to the logical inputs; `probe_preload_columns` applies only to the probe.
 */
[[nodiscard]] EqualityJoinBitcode emit_equality_join(
  std::vector<std::shared_ptr<Expression const>> const& left_keys,
  std::vector<std::shared_ptr<Expression const>> const& right_keys,
  Expression const* residual_predicate,
  std::vector<ColumnDescriptor> const& left_columns,
  std::vector<ColumnDescriptor> const& right_columns,
  JoinProbeSide probe_side                           = JoinProbeSide::left,
  std::vector<SizeType> const& probe_preload_columns = {});

/**
 * @brief Emits the match predicate of a singleton join.
 *
 * The result defines `row_predicate(probe, build)` without any key comparison: it evaluates
 * `predicate` over the probe (left) row and the one build (right) row. Side-scoped references read
 * either input; unscoped references are rejected.
 */
[[nodiscard]] NvvmSource emit_singleton_join_predicate(
  Expression const& predicate,
  std::vector<ColumnDescriptor> const& left_columns,
  std::vector<ColumnDescriptor> const& right_columns,
  std::vector<SizeType> const& left_preload_columns = {});

/**
 * @brief Generated fragments consumed by a join whose probe side is read as RLE runs.
 */
struct RleJoinBitcode {
  NvvmSource build_hasher_source;  ///< Defines `row_hash_build`.
  NvvmSource probe_hash_source;    ///< Defines `rle_probe_hash(int64)`.
  NvvmSource residual_source;  ///< Defines 32-bit `rle_probe_residual(build, probe, probe_key)`.
};

/**
 * @brief Emits RLE semi/anti join fragments for a logical-left build and logical-right probe.
 *
 * `build_hasher_source` defines `row_hash_build` over the logical-left input.
 *
 * @param[in] build_key          Build-side key, a bare reference to a non-nullable INT64 column.
 * @param[in] probe_key          Probe-side key, in the same form.
 * @param[in] residual_predicate Match condition beyond key equality, or null for a pure semi/anti
 *                               join. Probe-key references read the current run value.
 * @param[in] build_columns      Descriptors of the build (logical left) input.
 * @param[in] probe_columns      Descriptors of the probe (logical right) input.
 */
[[nodiscard]] RleJoinBitcode emit_rle_semi_join(std::shared_ptr<Expression const> const& build_key,
                                                std::shared_ptr<Expression const> const& probe_key,
                                                Expression const* residual_predicate,
                                                std::vector<ColumnDescriptor> const& build_columns,
                                                std::vector<ColumnDescriptor> const& probe_columns);

/**
 * @brief Emits RLE distinct-key inner join fragments for a logical-right build and logical-left
 * probe.
 *
 * `build_hasher_source` defines `row_hash_build` over the logical-right input. Residual references
 * retain their logical sides.
 *
 * @param[in] build_key          Build-side key, a bare reference to a non-nullable INT64 column.
 * @param[in] probe_key          Probe-side key, in the same form.
 * @param[in] residual_predicate Match condition beyond key equality, or null when the join has
 *                               none. Probe-key references read the current run value.
 * @param[in] build_columns      Descriptors of the build (logical right) input.
 * @param[in] probe_columns      Descriptors of the probe (logical left) input.
 */
[[nodiscard]] RleJoinBitcode emit_rle_distinct_inner_join(
  std::shared_ptr<Expression const> const& build_key,
  std::shared_ptr<Expression const> const& probe_key,
  Expression const* residual_predicate,
  std::vector<ColumnDescriptor> const& build_columns,
  std::vector<ColumnDescriptor> const& probe_columns);

}  // namespace dbcompiler
