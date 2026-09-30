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
 * @brief Relocates and materializes selected input columns without changing the logical result.
 *
 * The node preserves row count, row order, schema, and values. Relocation first makes all buffers
 * of its selected columns local to the execution GPU, including string character storage. It
 * preserves encodings and position lists and reuses buffers already on that GPU. New copies use
 * the execution memory resource. Borrowed buffers retain their dependencies on earlier storage.
 * Materialization then makes its selected columns dense and plain by resolving position lists and
 * decoding supported encoded values. Either selection can be empty, and the selections may overlap.
 */
class MaterializeNode : public PlanNode {
 public:
  /**
   * @brief Constructs a relocation and materialization boundary over `input`.
   *
   * Column positions are validated against the input schema by `compile_plan`, where that schema
   * is available.
   *
   * @param[in] input                   Input plan node.
   * @param[in] column_indices          Zero-based positions of columns to materialize.
   * @param[in] relocate_column_indices Zero-based positions of columns to relocate first.
   *
   * @throw LogicError if `input` is null, both selections are empty, or a selection has duplicates.
   */
  MaterializeNode(std::shared_ptr<PlanNode const> input,
                  std::vector<SizeType> column_indices,
                  std::vector<SizeType> relocate_column_indices = {})
    : input_{std::move(input)},
      column_indices_{std::move(column_indices)},
      relocate_column_indices_{std::move(relocate_column_indices)}
  {
    DBCOMPILER_EXPECTS(input_ != nullptr, "MaterializeNode input must not be null");
    DBCOMPILER_EXPECTS(!column_indices_.empty() || !relocate_column_indices_.empty(),
                       "MaterializeNode must select at least one column");
    auto validate_unique = [](std::vector<SizeType> const& selected_columns) {
      for (SizeType column_idx = 0; column_idx < selected_columns.size(); ++column_idx) {
        DBCOMPILER_EXPECTS(
          std::find(selected_columns.begin(),
                    selected_columns.begin() + column_idx,
                    selected_columns[column_idx]) == selected_columns.begin() + column_idx,
          "MaterializeNode column positions must be unique within each selection");
      }
    };
    validate_unique(column_indices_);
    validate_unique(relocate_column_indices_);
  }

  [[nodiscard]] PlanNode const& input() const { return *input_; }

  [[nodiscard]] std::vector<SizeType> const& column_indices() const { return column_indices_; }

  [[nodiscard]] std::vector<SizeType> const& relocate_column_indices() const
  { return relocate_column_indices_; }

 private:
  std::shared_ptr<PlanNode const> input_;
  std::vector<SizeType> column_indices_;
  std::vector<SizeType> relocate_column_indices_;
};

}  // namespace dbcompiler
