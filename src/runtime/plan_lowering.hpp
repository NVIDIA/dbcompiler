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

#include "operator_blueprint.hpp"

#include <vector>

namespace dbcompiler {

class Catalog;
class PlanNode;

/**
 * @brief Lowers a logical plan into typed physical pipelines.
 */
class PlanLowering {
 public:
  explicit PlanLowering(Catalog const& catalog);

  /**
   * @brief Lowers `root` and returns complete pipelines in execution order.
   */
  [[nodiscard]] std::vector<Pipeline> lower(PlanNode const& root) const;

 private:
  Catalog const& catalog_;
};

}  // namespace dbcompiler
