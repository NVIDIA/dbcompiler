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
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/tma_preload.hpp>

#include <memory>
#include <utility>

namespace dbcompiler {

/**
 * @brief Keeps the input rows for which a Boolean expression evaluates to true.
 */
class FilterNode : public PlanNode {
 public:
  FilterNode(std::shared_ptr<PlanNode const> input,
             std::shared_ptr<Expression const> predicate,
             TmaPreloadConfig preload = {})
    : input_{std::move(input)}, predicate_{std::move(predicate)}, preload_{std::move(preload)}
  {
    DBCOMPILER_EXPECTS(input_ != nullptr, "FilterNode input must not be null");
    DBCOMPILER_EXPECTS(predicate_ != nullptr, "FilterNode predicate must not be null");
    DBCOMPILER_EXPECTS(predicate_->type().type_id() == DataType::BOOL,
                       "FilterNode predicate must have BOOL type");
  }

  [[nodiscard]] PlanNode const& input() const { return *input_; }

  [[nodiscard]] Expression const& predicate() const { return *predicate_; }

  [[nodiscard]] TmaPreloadConfig const& preload() const { return preload_; }

 private:
  std::shared_ptr<PlanNode const> input_;
  std::shared_ptr<Expression const> predicate_;
  TmaPreloadConfig preload_;
};

}  // namespace dbcompiler
