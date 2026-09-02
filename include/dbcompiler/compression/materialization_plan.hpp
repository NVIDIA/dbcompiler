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

/**
 * @brief One action used to materialize a column to a cheaper access class.
 *
 * An action names a rewrite instead of describing its result, so deciding which rewrites a target
 * needs and carrying them out are separate concerns: `plan_materialization` picks the actions, and
 * `Column::materialize` executes them. A new codec is therefore added in one place.
 */
enum class MaterializationAction {
  decode_run_ends,       ///< Decode RLE run boundaries so they can be searched.
  decode_run_values,     ///< Decode RLE run values in place, leaving the runs standing.
  decode_position_list,  ///< Decode position-list indices so they can be read at any row.
  map_rows_to_runs,      ///< Map each logical row to its RLE run.
  decode_value_stream,   ///< Decode the whole value stream, keeping any position list over it.
  materialize_rle_for_random_access,  ///< Resolve RLE values for position-list reads adaptively.
  materialize_to_plain,               ///< Decode and gather the column into one dense plain buffer.
};

/// @brief The rewrites that carry a column to an access class, and the encoding they leave behind.
struct MaterializationPlan {
  ColumnEncoding result;                       ///< Encoding after all actions have run.
  std::vector<MaterializationAction> actions;  ///< Actions in execution order; may be empty.
};

/**
 * @brief Plans the cheapest rewrites that bring a column to `target`.
 *
 * Each action is skipped where it has nothing to do, and planning stops as soon as the result
 * reaches `target`. A column already that cheap gets an empty plan.
 *
 * Generated code is compiled against `result` rather than against `target`, because kernels are
 * built for an exact codec shape and a target below `plain` deliberately leaves part of the
 * encoding standing.
 *
 * @param[in] type     Element type, which decides whether the runs and the gather support it.
 * @param[in] encoding Layout the column has now.
 * @param[in] target   Weakest access class the consumer can work with.
 * @param[in] context  Consumer named in the error message when no rewrite reaches `target`.
 *
 * @return The actions to run and the encoding they produce.
 * @throw NotImplementedError if no sequence of rewrites reaches `target` for this shape, naming the
 *        offending stream and `context`.
 */
[[nodiscard]] MaterializationPlan plan_materialization(DataType type,
                                                       ColumnEncoding const& encoding,
                                                       AccessClass target,
                                                       std::string_view context);

}  // namespace dbcompiler
