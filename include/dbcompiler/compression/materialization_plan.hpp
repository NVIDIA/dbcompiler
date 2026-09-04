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

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/column_encoding.hpp>
#include <dbcompiler/types.hpp>

#include <string_view>
#include <vector>

namespace dbcompiler {

/// @brief One ordered codec-preparation step in a materialization plan.
enum class CodecAccessAction {
  decode_run_ends,
  decode_run_values,
  decode_position_list,
  decode_value_stream,
  dispatch_rle_strategy,
};

/// @brief The operation that carries a column to a target, and the encoding it leaves behind.
struct MaterializationPlan {
  ColumnEncoding result;                        ///< Encoding after all steps.
  std::vector<CodecAccessAction> codec_recipe;  ///< Ordered codec-preparation steps.
  bool gather_to_dense = false;                 ///< Whether preparation is followed by a gather.
};

/**
 * @brief Plans the cheapest rewrites that bring a column to `target`.
 *
 * A column that already meets both dimensions gets an empty recipe. Otherwise the plan prepares
 * its codecs and optionally gathers a positioned column to dense values.
 *
 * Generated code is compiled against `result` rather than against `target`, because kernels are
 * built for an exact codec shape while `codec_access` is an upper bound that may leave a cheaper
 * codec standing. `row_layout` is exact: positioned results have a position list and dense results
 * do not.
 *
 * @param[in] type     Element type, which decides whether the runs and the gather support it.
 * @param[in] encoding Layout the column has now.
 * @param[in] target   Codec-access and row-layout requirements of the consumer.
 * @param[in] context  Consumer named in the error message when no rewrite reaches `target`.
 *
 * @return The operation to run and the encoding it produces.
 * @throw NotImplementedError if no sequence of rewrites reaches `target` for this shape, naming the
 *        offending stream and `context`.
 */
[[nodiscard]] MaterializationPlan plan_materialization(DataType type,
                                                       ColumnEncoding const& encoding,
                                                       MaterializationTarget target,
                                                       std::string_view context);

}  // namespace dbcompiler
