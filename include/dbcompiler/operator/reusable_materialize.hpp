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

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler {

/**
 * @brief Collects replayable chunks that later pipelines may borrow repeatedly.
 *
 * Every input column is resolved, and every STRING column additionally gathers and rebases its
 * varlen storage. The stored chunks therefore stop depending on the input pipeline's operator
 * state. Finalized chunks may be read by any number of sequential `ResultEmitter`s in borrow mode.
 */
class ReusableMaterializeSinkOperator : public Operator, public BorrowableResultSink {
 public:
  /**
   * @brief Configures the sink for a known input schema.
   *
   * @param[in] num_columns Number of columns to resolve in every input chunk.
   * @param[in] string_columns Indices of STRING columns whose varlen storage must be gathered.
   */
  ReusableMaterializeSinkOperator(SizeType num_columns, std::vector<SizeType> string_columns);

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

  [[nodiscard]] SizeType num_result_chunks() const override;

  [[nodiscard]] std::unique_ptr<Table> result_chunk_view(SizeType chunk_idx) const override;

 private:
  SizeType num_columns_;
  MaterializeOperator materializer_;
  std::mutex chunks_mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
  bool finalized_{false};
};

}  // namespace dbcompiler
