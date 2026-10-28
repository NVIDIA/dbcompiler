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

#include <functional>
#include <mutex>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Holds delivery work that a stage defers until its producers' GPU work has completed.
 *
 * Producers register deliveries while a stage runs. Once the stage's workers have finished and
 * their GPU work has completed, the coordinator calls `wait()` to run the deliveries before the
 * next stage starts, or `drain()` to discard them on failure.
 */
class StageCompletion {
 public:
  /**
   * @brief Registers a delivery to run when the stage completes.
   *
   * Sink workers may call this concurrently. The delivery runs before any downstream operator
   * exists, so it must complete without them.
   */
  void defer_delivery(std::function<void()> delivery)
  {
    std::lock_guard const lock{mutex_};
    deliveries_.push_back(std::move(delivery));
  }

  /**
   * @brief Runs the deferred deliveries in registration order.
   *
   * The caller must ensure that no worker can still call `defer_delivery()` and that all producer
   * GPU work for the stage has completed. The first failing delivery propagates its exception,
   * and the remaining deliveries are discarded.
   */
  void wait()
  {
    std::vector<std::function<void()>> deliveries;
    deliveries.swap(deliveries_);
    for (auto const& deliver : deliveries) {
      deliver();
    }
  }

  /**
   * @brief Discards the deferred deliveries without running them, for failure cleanup.
   *
   * The caller must ensure that no worker can still call `defer_delivery()`.
   */
  void drain() noexcept { deliveries_.clear(); }

 private:
  std::mutex mutex_;
  std::vector<std::function<void()>> deliveries_;
};

}  // namespace dbcompiler
