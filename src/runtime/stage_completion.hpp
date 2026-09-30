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

#include <dbcompiler/runtime/buffer_transport.hpp>

#include <algorithm>
#include <exception>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Accounts for delivery work not ordered on the stage's worker streams.
 *
 * Register a context before its first submission, including submissions that might throw. The
 * endpoint or query owns the context and all referenced buffers until wait() or drain() returns.
 * Registration and deferred publication support concurrent sink workers. Waiting starts only
 * after workers and finalization finish, and delivery must progress without downstream operators.
 */
class StageCompletion {
 public:
  void register_context(TransferContext const& context)
  {
    std::lock_guard const lock{mutex_};
    if (std::find(contexts_.begin(), contexts_.end(), &context) == contexts_.end()) {
      contexts_.push_back(&context);
    }
  }

  /// Runs after producer GPU completion. A callback must register its context before submitting.
  void defer_delivery(std::function<void()> delivery)
  {
    std::lock_guard const lock{mutex_};
    deliveries_.push_back(std::move(delivery));
  }

  /// Publishes deferred deliveries, then waits for every registered context. Reports the first
  /// error.
  void wait()
  {
    std::vector<std::function<void()>> deliveries;
    deliveries.swap(deliveries_);
    std::exception_ptr error;
    try {
      for (auto const& deliver : deliveries) {
        deliver();
      }
    } catch (...) {
      error = std::current_exception();
    }
    // Even a failed checkpoint or submission may leave copies in flight. Drain every context
    // before allowing endpoint destruction, preserving the original failure.
    for (TransferContext const* context : contexts_) {
      try {
        context->completion()->wait();
      } catch (...) {
        if (!error) { error = std::current_exception(); }
        try {
          context->synchronize();
        } catch (...) {
        }
      }
    }
    contexts_.clear();
    if (error) { std::rethrow_exception(error); }
  }

  /// Failure cleanup skips unpublished deliveries and drains even partially submitted transfers.
  void drain() noexcept
  {
    deliveries_.clear();
    for (TransferContext const* context : contexts_) {
      try {
        context->synchronize();
      } catch (...) {
      }
    }
    contexts_.clear();
  }

 private:
  std::mutex mutex_;
  std::vector<TransferContext const*> contexts_;
  std::vector<std::function<void()>> deliveries_;
};

}  // namespace dbcompiler
