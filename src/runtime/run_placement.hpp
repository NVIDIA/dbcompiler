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

#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/exchange.hpp>

#include <optional>
#include <span>
#include <vector>

namespace dbcompiler {

/**
 * @brief Each rank's placement for a run.
 *
 * Each rank builds its own placement for a run. Resolved once per run, before operators or worker
 * threads start.
 *
 * A run spans one or more ranks, which are processes on different nodes that each contribute the
 * same number of GPUs. The GPUs of all ranks form one node-major list: rank 0's GPUs in `gpus`
 * order, then rank 1's, and so on. Instance i runs on entry i modulo the list's length, so every
 * rank derives the same placement. A single-node run is rank 0 of 1, where this reduces to instance
 * i running on `gpus[i % gpus.size()]`.
 */
struct RunPlacement {
  RunPlacement(std::span<GPUDeviceId const> available,
               ExecuteOptions const& options,
               SizeType rank      = 0,
               SizeType num_ranks = 1);

  /// This rank's GPUs only. The other ranks' GPUs are not listed.
  std::vector<GPUDeviceId> gpus;
  /// This process's position among the ranks, which decides where its GPUs fall in the list.
  SizeType rank;
  /// Processes that take part in the run. A single-node run has one.
  SizeType num_ranks;
  /// Pipeline instances across all ranks.
  SizeType num_instances;
  /// Host worker threads on this rank.
  SizeType num_threads;
  /// Hash partitions across all ranks.
  SizeType num_hash_partitions;
  /// Empty chooses each GPU pair's delivery class from how the pair is linked.
  std::optional<ExchangeDeliveryClass> exchange_delivery;

  /**
   * @brief Number of GPUs across all ranks.
   */
  [[nodiscard]] SizeType total_gpus() const { return gpus.size() * num_ranks; }

  /**
   * @brief Rank that runs the instance with global index `instance`, in `[0, num_instances)`.
   */
  [[nodiscard]] SizeType rank_of(SizeType instance) const
  { return instance % total_gpus() / gpus.size(); }

  /**
   * @brief Whether this rank runs the instance with global index `instance`.
   */
  [[nodiscard]] bool is_local(SizeType instance) const { return rank_of(instance) == rank; }

  /**
   * @brief Index into `gpus` of the GPU running the local instance with global index `instance`.
   */
  [[nodiscard]] SizeType gpu_index(SizeType instance) const { return instance % gpus.size(); }
};

}  // namespace dbcompiler
