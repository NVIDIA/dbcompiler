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

/**
 * @brief Generated logical fragments consumed by equality-join build and probe operators.
 */
struct EqualityJoinBitcode {
  NvvmSource left_hasher_source;   ///< Defines `row_hash_left`.
  NvvmSource right_hasher_source;  ///< Defines `row_hash_right`.
  NvvmSource predicate_source;     ///< Defines 32-bit `row_predicate(left, right)`.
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
 * `left_preload_columns` routes the logical-left hasher and the predicate's logical-left reads
 * through the staged shared-memory tile and is recorded on those two sources; the right hasher
 * always reads global memory. Pass it only for build-right joins -- the build-left probe and join
 * build kernels never stage a tile, and their containers reject sources compiled with one.
 */
[[nodiscard]] EqualityJoinBitcode emit_equality_join(
  std::vector<std::shared_ptr<Expression const>> const& left_keys,
  std::vector<std::shared_ptr<Expression const>> const& right_keys,
  Expression const* residual_predicate,
  std::vector<ColumnDescriptor> const& left_columns,
  std::vector<ColumnDescriptor> const& right_columns,
  std::vector<SizeType> const& left_preload_columns = {});

}  // namespace dbcompiler
