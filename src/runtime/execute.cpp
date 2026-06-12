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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/nvtx.hpp>

#include <cstddef>
#include <memory>
#include <utility>

namespace dbcompiler {

void execute_single_thread(std::span<Operator* const> pipeline,
                           rmm::cuda_stream_view stream,
                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_FUNC_RANGE();

  DBCOMPILER_EXPECTS(
    pipeline.size() >= 2,
    "execute_single_thread: pipeline must have at least 2 operators (source + sink)");
  for (auto* op : pipeline) {
    DBCOMPILER_EXPECTS(op != nullptr,
                       "execute_single_thread: pipeline operator pointers must not be null");
  }

  Operator* source = pipeline.front();
  Operator* sink   = pipeline.back();

  OperatorState source_state = OperatorState::has_more_output;
  while (source_state == OperatorState::has_more_output) {
    std::unique_ptr<Table> table;
    source_state = source->execute(nullptr, table, stream, mr);
    DBCOMPILER_EXPECTS(table != nullptr || source_state == OperatorState::finished,
                       "execute_single_thread: source returned null output before finishing");

    if (table != nullptr) {
      // Thread the chunk through every intermediate streaming operator.
      for (std::size_t op_idx = 1; op_idx + 1 < pipeline.size(); ++op_idx) {
        std::unique_ptr<Table> next;
        OperatorState streaming_state =
          pipeline[op_idx]->execute(std::move(table), next, stream, mr);
        DBCOMPILER_EXPECTS(
          streaming_state == OperatorState::finished,
          "execute_single_thread does not handle operator emitting multiple chunks",
          NotImplementedError);
        table = std::move(next);
      }

      std::unique_ptr<Table> sink_output;
      OperatorState sink_state = sink->execute(std::move(table), sink_output, stream, mr);
      DBCOMPILER_EXPECTS(sink_state == OperatorState::finished,
                         "execute_single_thread does not handle operator emitting multiple chunks",
                         NotImplementedError);
    }
  }

  for (auto* op : pipeline) {
    op->finalize(stream, mr);
  }
}

}  // namespace dbcompiler
