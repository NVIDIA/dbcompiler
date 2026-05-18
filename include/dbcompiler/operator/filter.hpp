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
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/table/table.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <memory>

namespace dbcompiler {

/**
 * @brief Compiled filter predicate code ready for execution.
 *
 * Compiles a caller-supplied predicate source into LTO IR via NVRTC or libNVVM, then links
 * it with the pre-compiled filter kernel LTO IR object using nvJitLink to produce a
 * ready-to-launch CUDA kernel. The compiled code can be shared across multiple
 * FilterOperator instances.
 *
 * The two constructor overloads select between the NVRTC and libNVVM compile paths via the
 * argument type. Callers that build a predicate from an Expression AST should run
 * `LlvmIrEmitter::emit_bitcode` themselves and wrap the result in an NvvmSource.
 */
class FilterCodeContainer {
 public:
  /**
   * @brief Compiles a predicate via NVRTC and links it with the filter kernel LTO IR.
   *
   * @param[in] source CUDA source wrapped as an NvrtcSource. The source must define
   * @code
   * extern "C" __device__ bool filter_predicate(
   *     void const* const* columns, unsigned int row_idx);
   * @endcode
   * Returning `true` keeps the row, and `false` filters it out.
   */
  explicit FilterCodeContainer(NvrtcSource source);

  /**
   * @brief Compiles a predicate bitcode buffer via libNVVM and links it with the filter
   * kernel LTO IR.
   *
   * Use this overload when the predicate is built programmatically from a query plan
   * and lowered to LLVM bitcode by `LlvmIrEmitter::emit_bitcode`. The bitcode must define
   * the same `filter_predicate` symbol the NVRTC path produces; see `LlvmIrEmitter` for the
   * current v1 scope (INT32 columns only).
   *
   * @param[in] source LLVM bitcode wrapped as an NvvmSource.
   */
  explicit FilterCodeContainer(NvvmSource source);

  /**
   * @brief Returns the JIT compilation timing breakdown.
   */
  [[nodiscard]] JitTimings const& jit_timings() const;

  /**
   * @brief Returns the compiled kernel function handle.
   */
  [[nodiscard]] CUfunction filter_kernel() const;

  FilterCodeContainer(FilterCodeContainer const&)            = delete;
  FilterCodeContainer& operator=(FilterCodeContainer const&) = delete;

 private:
  LTOIRModule ltoir_module_;
  CUfunction filter_kernel_;
};

/**
 * @brief A streaming filter operator.
 */
class FilterOperator : public Operator {
 public:
  /**
   * @brief Constructs a filter operator.
   *
   * @param[in] code The compiled filter code container (must outlive this object)
   */
  explicit FilterOperator(FilterCodeContainer const* code);

  /**
   * @brief Filters the input table by evaluating the predicate per row.
   *
   * Each call to execute() consumes an input table, applies the predicate, and writes an output
   * table that references the input data through a position list of the passing rows.
   *
   * @param[in]  input  The input table (consumed by the call)
   * @param[out] output The output table containing only rows that passed the predicate
   * @param[in]  stream CUDA stream on which all work is launched
   * @param[in]  mr     Device memory resource used for output index allocations
   * @return Always returns OperatorState::finished
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  FilterCodeContainer const* code_;
};

}  // namespace dbcompiler
