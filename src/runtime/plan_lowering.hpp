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

#include <span>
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
   * @param[in] multi_node      Decode exchange output to plain values for remote transfers.
   */
  explicit PlanLowering(Catalog const& catalog,
                        ExchangeLayout exchange_layout = ExchangeLayout::preserve,
                        bool multi_node = false);

  /**
   * @brief Lowers `root` and returns complete pipelines in stable topological order.
   */
  [[nodiscard]] std::vector<Pipeline> lower(PlanNode const& root) const;

 private:
  Catalog const& catalog_;
  ExchangeLayout exchange_layout_;
  bool multi_node_;
};

/**
 * @brief Rejects pipelines that a run spanning several nodes cannot place.
 *
 * Instances of pipelines with the same width pair up on one GPU, but a single pipeline runs only
 * on rank 0, while a parallel pipeline runs on every rank. A dependency between pipelines of
 * different widths therefore has to cross nodes, which only an exchange can do. Within one
 * process such a dependency works through peer access, so plans that use one compile for a single
 * node, and this check runs only for multi-node compiles.
 *
 * @throw NotImplementedError naming the two pipelines if a dependency between pipelines of
 *        different widths is not an exchange input.
 */
void require_node_local_dependencies(std::span<Pipeline const> pipelines);

/**
 * @brief Rejects conversions between strings and dictionary IDs, which ranks cannot share.
 *
 * Dictionary maintenance builds each global dictionary from the partitions in one process's
 * catalog, so the same string can have different IDs on different ranks. IDs that an exchange
 * carries to another rank would then decode to other strings. Maintaining dictionaries across
 * ranks would lift this restriction. This check runs only for multi-node compiles.
 *
 * @throw NotImplementedError naming the columns if a pipeline converts strings to dictionary IDs
 *        or back.
 */
void reject_dictionary_id_conversions(std::span<Pipeline const> pipelines);

}  // namespace dbcompiler
