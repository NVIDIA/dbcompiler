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

#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/operator/base.hpp>

namespace dbcompiler {

/**
 * @brief Holds the device code for aggregating each encoded key run independently.
 *
 * Links the query-specific function produced by `emit_rle_run_aggregate()` with a precompiled
 * kernel. Together they write one key and its aggregate values per run. Equal keys in separate runs
 * remain separate. This container owns executable code, not aggregate values from an execution, and
 * can be shared by operators using the same compiled expressions and input layout.
 */
class RleRunAggregateCodeContainer : public CodeContainer {
 public:
  /// Consumes run-aggregation code for a single packable RLE key and its aggregate expressions.
  explicit RleRunAggregateCodeContainer(GlobalGroupbyBitcode bitcode);
  /// Returns the kernel handle after this container has been compiled and linked.
  [[nodiscard]] CUfunction kernel() const { return kernel_.get(); }

 private:
  DeviceKernel kernel_{};
};

/**
 * @brief Emits one row per RLE key run without merging repeated keys.
 *
 * Each input table is processed independently. Output columns contain the key followed by the
 * aggregate values, with output row r corresponding to encoded run r in that input table. Empty
 * input produces an empty table with the same output schema. Output columns own their storage
 * and do not retain references to input buffers.
 *
 * No aggregate state is retained between calls. A downstream aggregate must merge repeated keys
 * across runs and input chunks before these values are used as complete grouped results. For
 * example, run SUM and COUNT values require SUM in the downstream aggregate.
 *
 * Input must match the layout used to compile the code, including a dense, non-nullable RLE key
 * with plain run ends. The key must not have a position list. Supported aggregate expressions
 * and key types are defined by `emit_rle_run_aggregate()`.
 */
class RleRunAggregateOperator : public Operator {
 public:
  /**
   * @brief Constructs an operator using already compiled run-aggregation code.
   *
   * @param code Non-null code container that must outlive this operator and its executions.
   * @param key_column_idx Position of the RLE grouping key in each input table.
   * @param key_types Output key types. Must match the code's single grouping key.
   * @param aggregate_types Output aggregate types, in the order used to compile the code.
   */
  RleRunAggregateOperator(RleRunAggregateCodeContainer const* code,
                          SizeType key_column_idx,
                          std::vector<DataType> key_types,
                          std::vector<DataType> aggregate_types);
  /**
   * @brief Consumes one non-null input table and writes its run results to output.
   *
   * Allocates output on the supplied stream using mr. For nonempty input, waits for the kernel
   * to finish reading input and writing output before returning, so borrowed input buffers can
   * be released safely. Returns `OperatorState::finished` for this input, with no buffered rows
   * to drain. Separate calls do not share mutable aggregation state.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  RleRunAggregateCodeContainer const* code_;
  SizeType key_column_idx_;
  std::vector<DataType> key_types_;
  std::vector<DataType> aggregate_types_;
};

}  // namespace dbcompiler
