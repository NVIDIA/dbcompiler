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

/// Sends every input chunk to every parallel instance. The input schema is preserved.
class BroadcastNode : public PlanNode {
 public:
  explicit BroadcastNode(std::shared_ptr<PlanNode const> input) : input_{std::move(input)}
  { DBCOMPILER_EXPECTS(input_ != nullptr, "BroadcastNode input must not be null"); }
  [[nodiscard]] PlanNode const& input() const { return *input_; }

 private:
  std::shared_ptr<PlanNode const> input_;
};

/// Sends every input chunk to instance 0. Row order across producers is unspecified.
/// A terminal gather collects an owning table without sorting or aggregating its rows.
class GatherNode : public PlanNode {
 public:
  explicit GatherNode(std::shared_ptr<PlanNode const> input) : input_{std::move(input)}
  { DBCOMPILER_EXPECTS(input_ != nullptr, "GatherNode input must not be null"); }
  [[nodiscard]] PlanNode const& input() const { return *input_; }

 private:
  std::shared_ptr<PlanNode const> input_;
};

}  // namespace dbcompiler
