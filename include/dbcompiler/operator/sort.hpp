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

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda.h>
#include <cuda/stream_ref>

#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace dbcompiler {

/**
 * @brief Compiled sort comparator code ready for execution.
 *
 * Links the caller-supplied less-than comparator with the pre-compiled sort kernel; the compiled
 * code can be shared across multiple SortOperator instances. The two constructor overloads select
 * between the NVRTC and libNVVM compile paths via the argument type.
 */
class SortCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures a comparator to compile via NVRTC and link with the sort kernel LTO IR.
   *
   * @param[in] source CUDA source wrapped as an NvrtcSource. The source must define
   * @code
   * extern "C" __device__ bool sort_less(
   *     ColumnLayout const* cols, unsigned int lhs_row_idx, unsigned int rhs_row_idx);
   * @endcode
   * Returning `true` orders `lhs_row_idx` before `rhs_row_idx`.
   */
  explicit SortCodeContainer(NvrtcSource source);

  /**
   * @brief Captures a comparator bitcode buffer to compile via libNVVM and link with the sort
   * kernel LTO IR.
   *
   * Use this overload when the comparator is built programmatically from a query plan and
   * lowered to LLVM bitcode by `emit_sort_bitcode`. The bitcode must define
   * the same `sort_less` symbol the NVRTC path produces.
   *
   * @param[in] source LLVM bitcode wrapped as an NvvmSource.
   */
  explicit SortCodeContainer(NvvmSource source);

  /**
   * @brief Returns the compiled sort kernel function handle.
   */
  [[nodiscard]] CUfunction sort_kernel() const;

 private:
  void resolve_kernels(LTOIRModule const& module);

  DeviceKernel sort_kernel_{};
};

/**
 * @brief A sort operator that emits a position list permuting input rows by `sort_less`.
 *
 * Each execute() call consumes a non-null input table and writes an output table that
 * references the input data through a position list whose entries are the sorted order of
 * the input rows. Data and validity buffers are never copied -- only the position list is
 * materialized, matching the FilterOperator output convention.
 */
class SortOperator : public Operator {
 public:
  /**
   * @brief Constructs a sort operator.
   *
   * @param[in] code The compiled sort code container (must outlive this object)
   */
  explicit SortOperator(SortCodeContainer const* code);

  /**
   * @brief Sorts the input table by evaluating `sort_less` pairwise.
   *
   * @param[in]  input  The input table (consumed by the call)
   * @param[out] output The output table containing the input rows in sorted order
   * @param[in]  stream CUDA stream on which all work is launched
   * @param[in]  mr     Device memory resource used for output index allocations
   * @return Always returns OperatorState::finished
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  SortCodeContainer const* code_;
};

/**
 * @brief Sink operator that performs a global sort across all input chunks.
 *
 * Buffers every non-null input chunk passed to execute(), then in finalize() concatenates the
 * buffered chunks into one contiguous table and sorts it by constructing a SortOperator over the
 * same SortCodeContainer and invoking SortOperator::execute(). Concatenation returns a table that
 * owns every buffer, so the sorted result outlives the buffered inputs. The result is exposed
 * through release_result(). Callers must ensure no execute() call is in flight when finalize()
 * starts.
 */
class GlobalSortOperator : public Operator, public ResultSink {
 public:
  /**
   * @brief Constructs a global sort sink.
   *
   * @param[in] code The compiled sort code container (must outlive this object).
   */
  explicit GlobalSortOperator(SortCodeContainer const* code);

  /**
   * @brief Buffers one input chunk for sorting during finalize().
   *
   * Safe to call concurrently from multiple worker threads. Throws if finalize() has already been
   * called.
   *
   * @param[in]  input  Input table; consumed by the call.
   * @param[out] output Always set to nullptr; the result is exposed via release_result().
   * @param[in]  stream Unused by execute(); accepted for Operator interface compatibility.
   * @param[in]  mr     Unused by execute(); accepted for Operator interface compatibility.
   * @return Always returns OperatorState::finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override;

  /**
   * @brief Concatenates all buffered chunks and sorts them into the final result.
   *
   * Single-use: further execute()/finalize() calls throw.
   *
   * @param[in] stream CUDA stream on which concatenation and the sort kernel are launched.
   * @param[in] mr     Device memory resource used for temporary and result allocations.
   */
  void finalize(cuda::stream_ref stream, rmm::device_async_resource_ref mr) override;

  /**
   * @brief Releases the sorted result table produced by finalize().
   *
   * One-shot transfer of ownership. Returns nullptr if no input chunk was buffered. Throws if
   * finalize() has not been called.
   */
  [[nodiscard]] std::unique_ptr<Table> release_result() override;

 private:
  SortCodeContainer const* code_;
  std::mutex chunks_mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
  bool finalized_{false};
  std::unique_ptr<Table> result_;
};

/**
 * @brief Describes one key column of a precompiled sort.
 *
 * `nulls_first` places null keys before all non-null keys in the output when true and after them
 * when false. A key column without a validity mask is treated as all-valid.
 */
struct SortKey {
  /// Index of the key column in the input table.
  SizeType column_idx;
  /// True sorts this key ascending, false descending.
  bool ascending = true;
  /// True orders null keys before all non-null keys, false after.
  bool nulls_first = false;
};

/**
 * @brief Orders all rows or selects the first rows of one input chunk without JIT compilation.
 *
 * Keys identify columns rather than arbitrary expressions. Without a limit, the output contains
 * every input row in key order. With a limit, it contains the first min(limit, input row count)
 * rows in that order. A zero limit produces an empty table with the input schema.
 *
 * Matches SortOperator's output convention: the output table references the input data through a
 * position list holding the sorted order; no data or validity buffers are copied. Rows that compare
 * equal on every key appear in unspecified order.
 *
 * Limits from zero through 128 are supported. A larger limit throws NotImplementedError during
 * construction. Each execute() call applies the limit independently to its input chunk.
 *
 * All element types are supported, including STRING. Key columns must have uncompressed data
 * buffers and uncompressed position lists. Floating-point NaN values order after all non-NaN
 * values.
 */
class PrecompiledSortOperator : public Operator {
 public:
  /**
   * @brief Constructs a precompiled sort operator.
   *
   * @param[in] keys Sort keys ordered from most to least significant; must be non-empty.
   * @param[in] limit Optional Top-K row count, at most 128.
   */
  explicit PrecompiledSortOperator(std::vector<SortKey> keys,
                                   std::optional<SizeType> limit = std::nullopt);

  /**
   * @brief Returns all input rows or at most limit rows in the configured key order.
   *
   * @param[in]  input  The input table (consumed by the call)
   * @param[out] output Sorted input rows, capped by limit when set, with the input schema
   * @param[in]  stream CUDA stream on which all work is launched
   * @param[in]  mr     Device memory resource used for output index and scratch allocations
   * @return Always returns OperatorState::finished
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<SortKey> keys_;
  std::optional<SizeType> limit_;
};

/**
 * @brief Orders all rows or selects the first rows across this instance's input chunks.
 *
 * Without a limit, the result contains every input row in key order. With a limit, the result
 * contains the first min(limit, total input row count) rows across all chunks, not that many rows
 * per chunk. Limits from zero through 128 are supported. A larger limit throws NotImplementedError
 * during construction. This operator does not combine results across GPUs.
 *
 * execute() retains input rows, or compacted candidates when a limit is set. finalize() produces
 * the ordered result, exposed through release_result(). The result owns its underlying data and
 * remains valid after the input chunks are released. Empty input chunks preserve the schema,
 * including when the limit is zero. No input chunks produce a null result.
 * Callers must ensure no execute() call is in flight when finalize() starts.
 */
class PrecompiledGlobalSortOperator : public Operator, public ResultSink {
 public:
  /**
   * @brief Constructs a precompiled global sort sink.
   *
   * @param[in] keys Sort keys ordered from most to least significant. Must be non-empty.
   * @param[in] limit Optional Top-K row count, at most 128.
   */
  explicit PrecompiledGlobalSortOperator(std::vector<SortKey> keys,
                                         std::optional<SizeType> limit = std::nullopt);

  /**
   * @brief Retains one chunk, selecting and compacting its best rows when a limit is set.
   *
   * Safe to call concurrently from multiple worker threads. Throws if finalize() has already been
   * called.
   *
   * @param[in]  input  Input table consumed by the call.
   * @param[out] output Always set to nullptr. The result is exposed via release_result().
   * @param[in]  stream CUDA stream used for bounded selection and compaction.
   * @param[in]  mr     Device resource used for bounded selection and compaction.
   * @return Always returns OperatorState::finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override;

  /**
   * @brief Produces the ordered result across all chunks, capped by limit when set.
   *
   * Single-use: further execute()/finalize() calls throw.
   *
   * @param[in] stream CUDA stream used to combine and order retained rows.
   * @param[in] mr     Device memory resource used for temporary and result allocations.
   */
  void finalize(cuda::stream_ref stream, rmm::device_async_resource_ref mr) override;

  /**
   * @brief Releases the sorted result table produced by finalize().
   *
   * One-shot transfer of ownership. Returns nullptr if no input chunk was buffered. Throws if
   * finalize() has not been called.
   */
  [[nodiscard]] std::unique_ptr<Table> release_result() override;

 private:
  std::vector<SortKey> keys_;
  std::optional<SizeType> limit_;
  std::mutex chunks_mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
  bool finalized_{false};
  std::unique_ptr<Table> result_;
};

}  // namespace dbcompiler
