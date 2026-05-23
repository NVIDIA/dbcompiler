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

#include <memory>
#include <vector>

namespace dbcompiler {

// Forward declaration: Aggregate / AggregationNode only hold `shared_ptr<Expression const>`,
// so the complete Expression definition is not needed here. Pulls in a minimal header to
// declare the type.
class Expression;

class AggregationNode : public PlanNode {
 public:
  enum class AggregateFunction {
    SUM,
  };

  struct Aggregate {
    std::shared_ptr<Expression const> expression_;
    AggregateFunction function_;
  };

 private:
  std::shared_ptr<PlanNode const> child_;
  std::vector<std::shared_ptr<Expression const>> key_expressions_;
  std::vector<Aggregate> aggregates_;
};

}  // namespace dbcompiler
