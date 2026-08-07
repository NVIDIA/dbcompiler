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

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/base.hpp>
#include <dbcompiler/types.hpp>

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Selects and optionally reorders columns without changing the rows.
 *
 * A project is a logical column-selection boundary. Lowering may implement it as a zero-copy
 * streaming operator or push it into an adjacent operator that can avoid producing unused
 * columns.
 */
class ProjectNode : public PlanNode {
 public:
  /**
   * @brief Constructs a projection over `input`.
   *
   * @param[in] input          Input plan node.
   * @param[in] column_indices Zero-based input positions to keep, in output order.
   *
   * @throw LogicError if `input` is null, no columns are selected, or a position is duplicated.
   */
  ProjectNode(std::shared_ptr<PlanNode const> input, std::vector<SizeType> column_indices)
    : input_{std::move(input)}, column_indices_{std::move(column_indices)}
  {
    DBCOMPILER_EXPECTS(input_ != nullptr, "ProjectNode input must not be null");
    DBCOMPILER_EXPECTS(!column_indices_.empty(), "ProjectNode must select at least one column");
    for (SizeType column_idx = 0; column_idx < column_indices_.size(); ++column_idx) {
      DBCOMPILER_EXPECTS(
        std::find(column_indices_.begin(),
                  column_indices_.begin() + column_idx,
                  column_indices_[column_idx]) == column_indices_.begin() + column_idx,
        "ProjectNode column positions must be unique");
    }
  }

  [[nodiscard]] PlanNode const& input() const { return *input_; }

  [[nodiscard]] std::vector<SizeType> const& column_indices() const { return column_indices_; }

 private:
  std::shared_ptr<PlanNode const> input_;
  std::vector<SizeType> column_indices_;
};

}  // namespace dbcompiler
