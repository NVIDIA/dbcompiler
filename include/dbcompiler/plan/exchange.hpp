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
#include <dbcompiler/plan/tma_preload.hpp>

#include <memory>
#include <utility>
#include <variant>
#include <vector>

namespace dbcompiler {

class Expression;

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

/**
 * @brief Partitions rows by a hash of one or more key expressions.
 *
 * The run's `num_hash_partitions` determines the number of logical partitions. Logical partition
 * `p` is delivered to instance `p % num_instances`. Keys must be non-null and use a type supported
 * by the generated row hasher.
 */
class HashPartitioner {
 public:
  explicit HashPartitioner(std::vector<std::shared_ptr<Expression const>> keys,
                           TmaPreloadConfig preload = {})
    : keys_{std::move(keys)}, preload_{std::move(preload)}
  {
    DBCOMPILER_EXPECTS(!keys_.empty(), "HashPartitioner requires at least one key");
    for (std::shared_ptr<Expression const> const& key : keys_) {
      DBCOMPILER_EXPECTS(key != nullptr, "HashPartitioner key must not be null");
    }
  }

  [[nodiscard]] std::vector<std::shared_ptr<Expression const>> const& keys() const { return keys_; }
  [[nodiscard]] TmaPreloadConfig const& preload() const { return preload_; }

 private:
  std::vector<std::shared_ptr<Expression const>> keys_;
  TmaPreloadConfig preload_;
};

/**
 * @brief Splits every producer's complete input approximately evenly across receiving instances.
 *
 * Rows are divided into contiguous pieces after the producer has consumed all input chunks. Cuts
 * within a chunk round up to multiples of 16 rows, preserving alignment for borrowed dense buffers.
 * Chunk tails remain intact. Small inputs can leave receivers empty. Row values do not affect
 * routing.
 */
struct SplitPartitioner {};

using ShufflePartitioner = std::variant<HashPartitioner, SplitPartitioner>;

/**
 * @brief Redistributes rows many-to-many according to a partitioner.
 *
 * Every input row is delivered to exactly one parallel receiving instance. The logical schema is
 * preserved, output chunks are dense, and row order across producers and chunks is unspecified.
 */
class ShuffleNode : public PlanNode {
 public:
  ShuffleNode(std::shared_ptr<PlanNode const> input, ShufflePartitioner partitioner)
    : input_{std::move(input)}, partitioner_{std::move(partitioner)}
  { DBCOMPILER_EXPECTS(input_ != nullptr, "ShuffleNode input must not be null"); }

  [[nodiscard]] PlanNode const& input() const { return *input_; }
  [[nodiscard]] ShufflePartitioner const& partitioner() const { return partitioner_; }

 private:
  std::shared_ptr<PlanNode const> input_;
  ShufflePartitioner partitioner_;
};

}  // namespace dbcompiler
