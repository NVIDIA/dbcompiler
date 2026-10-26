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

#include <dbcompiler/runtime/exchange.hpp>

#include <vector>

namespace dbcompiler {

class Catalog;
class PlanNode;

/**
 * @brief Translates a physical plan into symbolic pipeline templates.
 *
 * Query execution resolves symbolic instance scopes into concrete widths and GPU placement.
 */
class PlanLowering {
 public:
  /**
   * @brief Creates a lowering.
   *
   * @param[in] catalog         Catalog that registers the tables the plan reads. Must outlive this
   *                            object.
   * @param[in] exchange_layout Column shape of the chunks that broadcast and gather deliver. With
   *                            the dense layout, lowering resolves position lists before each
   *                            broadcast and gather.
   */
  explicit PlanLowering(Catalog const& catalog,
                        ExchangeLayout exchange_layout = ExchangeLayout::preserve);

  /**
   * @brief Lowers `root` and returns complete pipelines in stable topological order.
   */
  [[nodiscard]] std::vector<Pipeline> lower(PlanNode const& root) const;

 private:
  Catalog const& catalog_;
  ExchangeLayout exchange_layout_;
};

}  // namespace dbcompiler
