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

#include <memory>
#include <utility>

namespace dbcompiler {

/**
 * @brief Materializes one input once so the same node may feed multiple downstream pipelines.
 *
 * The node preserves rows, order, schema, and values. Within each query execution, its input is
 * evaluated once and collected into chunks no longer point into memory owned by the upstream
 * operators. Reusing the same node object elsewhere in the plan creates a new borrowing source over
 * those chunks rather than lowering the input again. Results are not cached across query
 * executions.
 */
class ReusableMaterializeNode : public PlanNode {
 public:
  /**
   * @brief Constructs a reusable materialization boundary over `input`.
   *
   * @throw LogicError if `input` is null.
   */
  explicit ReusableMaterializeNode(std::shared_ptr<PlanNode const> input) : input_{std::move(input)}
  { DBCOMPILER_EXPECTS(input_ != nullptr, "ReusableMaterializeNode input must not be null"); }

  [[nodiscard]] PlanNode const& input() const { return *input_; }

 private:
  std::shared_ptr<PlanNode const> input_;
};

}  // namespace dbcompiler
