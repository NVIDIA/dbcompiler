/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/base.hpp>

#include <memory>
#include <utility>

namespace dbcompiler {

/**
 * @brief Combines all chunks from an input plan into one owning table on each execution instance.
 *
 * Many plan nodes, such as scans, filters, and projections, only stream chunks and cannot end a
 * compiled query on their own because a query must return a single table whose storage outlives
 * the operators that produced it. Placing `ConcatenateNode` at the root turns a streaming plan
 * into a valid query result. Placing it inside a plan consolidates each instance's chunks into one
 * self-contained table before downstream operators read it.
 *
 * The output preserves the input's schema and rows. Encoded columns are decoded and position lists
 * are resolved, so every output column stores its values contiguously without compression. The
 * result table owns all of its device buffers, including validity masks and variable-length string
 * storage, so it never borrows memory from upstream operators, device caches, or catalog tables.
 * If the input produces no chunks or only zero-row chunks, the output is a zero-row table with the
 * input's schema.
 *
 * Row order is preserved within each input chunk. Across chunks, rows are appended in chunk
 * arrival order, which is unspecified when multiple worker threads produce chunks concurrently.
 *
 * This node runs with as many execution instances as its input and moves no rows between them, so
 * each instance builds a table from its own chunks only. In contrast, `GatherNode` sends every
 * instance's chunks to instance 0 and narrows downstream execution to that single instance.
 */
class ConcatenateNode : public PlanNode {
 public:
  /**
   * @brief Constructs a node that concatenates all chunks produced by `input`.
   *
   * @param[in] input Child plan node whose output chunks are collected and combined.
   *
   * @throw LogicError if `input` is null.
   */
  explicit ConcatenateNode(std::shared_ptr<PlanNode const> input) : input_{std::move(input)}
  { DBCOMPILER_EXPECTS(input_ != nullptr, "ConcatenateNode input must not be null"); }

  /**
   * @brief Returns the child plan node whose chunks are concatenated.
   */
  [[nodiscard]] PlanNode const& input() const { return *input_; }

 private:
  std::shared_ptr<PlanNode const> input_;
};

}  // namespace dbcompiler
