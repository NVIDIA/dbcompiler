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
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <atomic>
#include <memory>

namespace dbcompiler {

/**
 * @brief Selects whether a result source transfers or borrows its sink's tables.
 */
enum class ResultEmission {
  transfer,  ///< Move a one-shot result out of a ResultSink.
  borrow     ///< Emit independent views of every chunk in a BorrowableResultSink.
};

/**
 * @brief Turns a finalized sink back into a source for a later pipeline.
 *
 * Transfer mode preserves the traditional continuation behavior: it moves one table out of a
 * `ResultSink`. Borrow mode leaves the sink intact and emits each chunk exposed by a
 * `BorrowableResultSink`, allowing multiple independent continuation pipelines to consume the
 * same result. Borrowed outputs remain valid only while the sink remains alive.
 */
class ResultEmitter : public Operator {
 public:
  /**
   * @brief Constructs an emitter over an already finalized endpoint.
   *
   * @param[in] endpoint Sink endpoint; must implement the interface selected by `emission` and
   *                     outlive this operator and all borrowed output views.
   * @param[in] emission Whether to transfer one result or borrow all result chunks.
   */
  ResultEmitter(Operator* endpoint, ResultEmission emission) : emission_{emission}
  {
    DBCOMPILER_EXPECTS(endpoint != nullptr, "ResultEmitter: endpoint must not be null");
    if (emission_ == ResultEmission::transfer) {
      transfer_sink_ = dynamic_cast<ResultSink*>(endpoint);
      DBCOMPILER_EXPECTS(transfer_sink_ != nullptr,
                         "ResultEmitter: transfer endpoint has no table result");
    } else {
      borrowable_sink_ = dynamic_cast<BorrowableResultSink const*>(endpoint);
      DBCOMPILER_EXPECTS(borrowable_sink_ != nullptr,
                         "ResultEmitter: borrow endpoint has no borrowable table result");
    }
  }

  /**
   * @brief Emits the next sink result chunk.
   *
   * Transfer mode emits at most one table and always finishes on its first call. Borrow mode emits
   * one view per call and reports `has_more_output` until it emits the final chunk.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        [[maybe_unused]] rmm::cuda_stream_view stream,
                        [[maybe_unused]] rmm::device_async_resource_ref mr) override
  {
    DBCOMPILER_EXPECTS(input == nullptr,
                       "ResultEmitter::execute: input must be null (source operator)");
    SizeType const chunk_idx = next_chunk_.fetch_add(1);
    if (emission_ == ResultEmission::transfer) {
      output = chunk_idx == 0 ? transfer_sink_->release_result() : nullptr;
      return OperatorState::finished;
    }

    SizeType const num_chunks = borrowable_sink_->num_result_chunks();
    if (chunk_idx >= num_chunks) {
      output = nullptr;
      return OperatorState::finished;
    }
    output = borrowable_sink_->result_chunk_view(chunk_idx);
    return chunk_idx + 1 < num_chunks ? OperatorState::has_more_output : OperatorState::finished;
  }

 private:
  ResultEmission emission_;
  ResultSink* transfer_sink_{nullptr};
  BorrowableResultSink const* borrowable_sink_{nullptr};
  std::atomic<SizeType> next_chunk_{0};
};

}  // namespace dbcompiler
