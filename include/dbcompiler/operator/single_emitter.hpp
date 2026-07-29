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

#include <memory>

namespace dbcompiler {

/**
 * @brief Turns a finished sink back into a source, so one pipeline can feed the next.
 *
 * A pipeline ends when some operator has collected everything it needs, but a query is often not
 * over at that point: grouped rows may still have to be sorted, for instance. That continuation
 * has to start by reading the collected result, and reading is what a source does. This operator
 * is that source. It hands the whole result on as one chunk, which is what "single" refers to.
 *
 * Because it works through `ResultSink`, it adapts any operator that collects a result without
 * needing to know which one, which is what lets a query be assembled without naming concrete
 * operator types.
 */
class SingleEmitter : public Operator {
 public:
  /**
   * @brief Constructs an emitter over a sink whose pipeline has already finished.
   *
   * @param[in] sink The sink whose result is emitted; must outlive this operator.
   */
  explicit SingleEmitter(ResultSink* sink) : sink_{sink}
  { DBCOMPILER_EXPECTS(sink_ != nullptr, "SingleEmitter: sink must not be null"); }

  /**
   * @brief Emits the sink's result on the first call, and nothing afterwards.
   *
   * @param[in]  input  Must be null, as this operator reads from its sink rather than upstream.
   * @param[out] output The sink's result on the first call, null on any later one.
   * @param[in]  stream Unused; accepted for Operator interface compatibility.
   * @param[in]  mr     Unused; accepted for Operator interface compatibility.
   *
   * @return Always OperatorState::finished, since the whole result is emitted at once.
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
  ResultSink* sink_;
  bool emitted_{false};
};

}  // namespace dbcompiler
