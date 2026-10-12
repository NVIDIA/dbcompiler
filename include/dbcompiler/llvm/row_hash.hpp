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
#include <dbcompiler/types.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace dbcompiler {

class Expression;

/// Partition routing uses a different initial seed from local joins and grouped aggregation (0).
inline constexpr uint32_t hash_partition_seed = 1u;

/**
 * @brief Emits `row_hash` for partitioning over one or more non-null input expressions.
 *
 * Fixed-width values and strings use chained xxHash32 with `hash_partition_seed` as the initial
 * seed. This separates partition selection from downstream local hash-table bucket selection.
 * STRING keys must be direct column references so their character buffer can be addressed.
 */
[[nodiscard]] NvvmSource emit_row_hash_bitcode(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& preload_columns = {});

}  // namespace dbcompiler
