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
 * @brief A streaming operator that projects a table down to a chosen set of columns.
 *
 * `execute()` keeps the columns named by `column_indices` -- in the order given, so the projection
 * may also reorder columns -- and drops every other column. The row count is preserved unchanged.
 */
class ProjectOperator : public Operator {
 public:
  /**
   * @brief Constructs a project operator.
   *
   * @param[in] column_indices Indices of the input columns to keep, in output order. Must be
   *                           non-overlapping (no duplicate index).
   *
   * @throw LogicError if `column_indices` contains a duplicate index.
   */
  explicit ProjectOperator(std::vector<SizeType> column_indices);

  /**
   * @brief Projects the input chunk onto the configured columns.
   *
   * @param[in]  input  The input table (consumed by the call).
   * @param[out] output The projected table containing only the configured columns, in order.
   * @param[in]  stream CUDA stream.
   * @param[in]  mr     Device memory resource.
   *
   * @return Always returns OperatorState::finished.
   *
   * @throw LogicError if `input` is null or any configured index is out of range for the input.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<SizeType> column_indices_;
};

}  // namespace dbcompiler
