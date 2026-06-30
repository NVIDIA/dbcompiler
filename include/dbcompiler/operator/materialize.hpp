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

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

/**
 * @brief A streaming operator that materializes selected late-materialized columns.
 *
 * For each configured column index, `execute()` resolves that column's position list in place via
 * `Column::materialize`, gathering its data (and validity) so that downstream operators index it
 * densely instead of resolving a position list on every access. Columns not listed pass through
 * unchanged. (A still-RLE column is decoded by `Column::materialize`; see its docs.)
 *
 * This trades a gather pass now for cheaper repeated access later -- for example a join key read
 * once per build row and again on every probe match, or a groupby key hashed and compared many
 * times. It does not change a column's logical values or row count.
 */
class MaterializeOperator : public Operator {
 public:
  /**
   * @brief Constructs a materialize operator.
   *
   * @param[in] column_indices Indices of the columns to materialize on each chunk, in any order.
   */
  explicit MaterializeOperator(std::vector<SizeType> column_indices);

  /**
   * @brief Materializes the configured columns of the input chunk in place.
   *
   * @param[in]  input  The input table (consumed by the call).
   * @param[out] output The input table with the configured columns materialized.
   * @param[in]  stream CUDA stream on which the gather kernels are launched.
   * @param[in]  mr     Device memory resource used for the materialized buffers.
   *
   * @return Always returns OperatorState::finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<SizeType> column_indices_;
};

}  // namespace dbcompiler
