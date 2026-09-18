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

#include <memory>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Aggregate fragments and metadata for direct-build-row GroupJoin.
 */
struct GroupJoinBitcode {
  NvvmSource init_source;
  NvvmSource update_source;
  NvvmSource extract_source;
  SizeType state_size;
  std::vector<DataType> key_column_types;
  std::vector<DataType> output_aggregate_column_types;
};

/**
 * @brief Emits COUNT-only aggregation over matched probe rows, keyed by unique build rows.
 *
 * `build_group_keys` are bare, non-nullable fixed-width references into `build_columns`.
 * `probe_aggregates` contain COUNT(*) or COUNT of bare references into `probe_columns`.
 */
[[nodiscard]] GroupJoinBitcode emit_group_join(
  std::vector<std::shared_ptr<Expression const>> const& build_group_keys,
  std::vector<AggregationNode::Aggregate> const& probe_aggregates,
  std::vector<ColumnDescriptor> const& build_columns,
  std::vector<ColumnDescriptor> const& probe_columns,
  std::vector<SizeType> const& probe_preload_columns = {});

}  // namespace dbcompiler
