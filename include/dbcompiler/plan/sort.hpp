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

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Orders every row produced by an input plan.
 *
 * Sort keys name output-column positions rather than expressions because the precompiled sort
 * compares existing columns directly. Keys are evaluated from first to last; rows equal on every
 * key may appear in any relative order. An optional limit selects only the first rows using
 * Top-K selection, with limits from zero through 128 currently supported.
 */
class SortNode : public PlanNode {
 public:
  /**
   * @brief One column in a lexicographic sort specification.
   */
  struct Key {
    /// Zero-based column position in the input plan's output.
    SizeType column_idx;
    /// True orders non-null values ascending; false orders them descending.
    bool ascending = true;
    /// True places nulls before non-null values, independently of `ascending`.
    bool nulls_first = false;
  };

  /**
   * @brief Constructs a sort over `input`.
   *
   * @param[in] input Input plan node.
   * @param[in] keys  Sort keys ordered from most to least significant.
   * @param[in] limit Optional maximum number of output rows.
   *
   * @throw LogicError if `input` is null or `keys` is empty.
   */
  SortNode(std::shared_ptr<PlanNode const> input,
           std::vector<Key> keys,
           std::optional<SizeType> limit = std::nullopt)
    : input_{std::move(input)}, keys_{std::move(keys)}, limit_{limit}
  {
    DBCOMPILER_EXPECTS(input_ != nullptr, "SortNode input must not be null");
    DBCOMPILER_EXPECTS(!keys_.empty(), "SortNode must have at least one sort key");
  }

  [[nodiscard]] PlanNode const& input() const { return *input_; }

  [[nodiscard]] std::vector<Key> const& keys() const { return keys_; }

  /// When set, select only the first limit rows using bounded Top-K selection.
  [[nodiscard]] std::optional<SizeType> limit() const { return limit_; }

 private:
  std::shared_ptr<PlanNode const> input_;
  std::vector<Key> keys_;
  std::optional<SizeType> limit_;
};

}  // namespace dbcompiler
