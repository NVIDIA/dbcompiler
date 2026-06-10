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
#include <dbcompiler/table/table.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <concepts>
#include <memory>

namespace dbcompiler {

/**
 * @brief Requirement on the sink type that SingleEmitter adapts.
 *
 * A SingleResultSink exposes a `release_result()` that transfers ownership of the sink's single
 * result table to the caller.
 */
template <typename Sink>
concept SingleResultSink = requires(Sink& sink) {
  { sink.release_result() } -> std::same_as<std::unique_ptr<Table>>;
};

/**
 * @brief Source operator that emits a sink's single result table into a new pipeline.
 *
 * Many sink operators (ReduceOperator, GlobalGroupbyOperator, GlobalSortOperator, ...) accumulate
 * their input and expose one result table through a `release_result()` accessor once finalized.
 * SingleEmitter adapts such a sink into a source: on its first execute() it releases the sink's
 * result and emits it as a single chunk. This lets the output of one pipeline feed the next through
 * execute_single_thread, e.g. the pipeline
 * `[SingleEmitter<GlobalGroupbyOperator>(&groupby), global_sort_sink]`.
 *
 * @tparam Sink A SingleResultSink: any type exposing `std::unique_ptr<Table> release_result()`.
 */
template <SingleResultSink Sink>
class SingleEmitter : public Operator {
 public:
  /**
   * @brief Constructs a single-result emitter over a finalized sink.
   *
   * @param[in] sink The sink whose result is emitted
   */
  explicit SingleEmitter(Sink* sink) : sink_{sink}
  { DBCOMPILER_EXPECTS(sink_ != nullptr, "SingleEmitter: sink must not be null"); }

  /**
   * @brief Emits the sink's result table on the first call, then reports finished.
   *
   * @param[in]  input  Must be null (source operator).
   * @param[out] output The sink's released result on the first call.
   * @param[in]  stream Unused; accepted for Operator interface compatibility.
   * @param[in]  mr     Unused; accepted for Operator interface compatibility.
   *
   * @return Always returns OperatorState::finished -- the whole result is emitted in one chunk.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        [[maybe_unused]] rmm::cuda_stream_view stream,
                        [[maybe_unused]] rmm::device_async_resource_ref mr) override
  {
    DBCOMPILER_EXPECTS(input == nullptr,
                       "SingleEmitter::execute: input must be null (source operator)");
    if (emitted_) {
      output = nullptr;
      return OperatorState::finished;
    }
    emitted_ = true;
    output   = sink_->release_result();
    return OperatorState::finished;
  }

 private:
  Sink* sink_;
  bool emitted_{false};
};

}  // namespace dbcompiler
