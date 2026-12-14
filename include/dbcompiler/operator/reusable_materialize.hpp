/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler {

/**
 * @brief Collects replayable chunks that later pipelines may borrow repeatedly.
 *
 * Every input column is resolved to dense plain values. A STRING column that still borrows its
 * words, validity mask or characters is also compacted into new storage that holds only the
 * characters its rows reference. A STRING column that already owns all three is stored as is,
 * because the sink needs ownership, not compaction. The stored chunks therefore stop depending on
 * the input pipeline's operator state. Finalized chunks may be read by any number of sequential
 * `ResultEmitter`s in borrow mode.
 */
class ReusableMaterializeSinkOperator : public Operator, public BorrowableResultSink {
 public:
  /**
   * @brief Configures the sink for a known input schema.
   *
   * @param[in] num_columns Number of columns to resolve in every input chunk.
   * @param[in] string_columns Indices of STRING columns that must own their storage.
   */
  ReusableMaterializeSinkOperator(SizeType num_columns, std::vector<SizeType> string_columns);

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override;

  void finalize(cuda::stream_ref stream, rmm::device_async_resource_ref mr) override;

  [[nodiscard]] SizeType num_result_chunks() const override;

  [[nodiscard]] std::unique_ptr<Table> result_chunk_view(SizeType chunk_idx) const override;

 private:
  SizeType num_columns_;
  std::vector<SizeType> string_columns_;
  std::mutex chunks_mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
  bool finalized_{false};
};

}  // namespace dbcompiler
