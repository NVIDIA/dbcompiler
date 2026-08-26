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

#include <dbcompiler/plan/base.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/types.hpp>

#include <initializer_list>
#include <memory>
#include <variant>
#include <vector>

namespace dbcompiler {

/**
 * @brief Selects, reorders, and computes columns.
 *
 * An index output moves the corresponding input column into the result without copying it. An
 * expression output is evaluated for every input row into a newly allocated column. Outputs may
 * freely interleave the two forms. Lowering may push an index-only project into an adjacent
 * operator that can avoid producing unused columns.
 */
class ProjectNode : public PlanNode {
 public:
  /// One output position: either a zero-based input index or a computed expression.
  using Projection = std::variant<SizeType, std::shared_ptr<Expression const>>;

  /**
   * @brief Constructs an index-only projection over `input`.
   *
   * @param[in] input          Input plan node.
   * @param[in] column_indices Zero-based input positions to keep, in output order.
   *
   * @throw LogicError if `input` is null, no columns are selected, or a position is duplicated.
   */
  ProjectNode(std::shared_ptr<PlanNode const> input, std::vector<SizeType> column_indices);

  /// Preserves the convenient `ProjectNode(input, {0, 2})` form without making it ambiguous with
  /// the generalized vector overload.
  ProjectNode(std::shared_ptr<PlanNode const> input,
              std::initializer_list<SizeType> column_indices);

  /**
   * @brief Constructs a generalized projection over `input`.
   *
   * @param[in] input       Input plan node.
   * @param[in] projections Output positions. An integer selects and moves an input column; an
   *                        expression computes a new column from the input row.
   * @param[in] preload     TMA config; index-only projections must not request columns.
   *
   * @throw LogicError if `input` is null, no outputs are requested, an expression is null, or an
   *        input position is selected more than once.
   */
  ProjectNode(std::shared_ptr<PlanNode const> input,
              std::vector<Projection> projections,
              TmaPreloadConfig preload = {});

  [[nodiscard]] PlanNode const& input() const;

  [[nodiscard]] std::vector<Projection> const& projections() const;

  [[nodiscard]] TmaPreloadConfig const& preload() const;

  /**
   * @brief Returns whether every output selects an existing input column.
   */
  [[nodiscard]] bool is_index_only() const;

 private:
  [[nodiscard]] static std::vector<Projection> to_projections(std::vector<SizeType> column_indices);

  std::shared_ptr<PlanNode const> input_;
  std::vector<Projection> projections_;
  TmaPreloadConfig preload_;
};

}  // namespace dbcompiler
