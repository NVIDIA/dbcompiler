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

#include <dbcompiler/table/table.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>

namespace dbcompiler {

/**
 * @brief Return state from an operator's execute() method.
 *
 * Operators return this to indicate whether they have finished processing the current input or have
 * more output to emit.
 */
enum class OperatorState {
  has_more_output,  ///< The operator has more output to produce; call execute() again.
  finished          ///< The operator has finished processing the current input.
};

/**
 * @brief Abstract base class for operators.
 */
class Operator {
 public:
  Operator()                           = default;
  virtual ~Operator()                  = default;
  Operator(Operator const&)            = delete;
  Operator& operator=(Operator const&) = delete;
  Operator(Operator&&)                 = delete;
  Operator& operator=(Operator&&)      = delete;

  /**
   * @brief Consumes the input table and produces an output table.
   *
   * @param[in]  input  Input table; consumed by the call.
   * @param[out] output Output table produced by the operator.
   * @param[in]  stream CUDA stream on which all work is launched.
   * @param[in]  mr     Device memory resource for any allocations owned by the output.
   * @return            Whether the operator has more output to emit on subsequent calls.
   */
  virtual OperatorState execute(std::unique_ptr<Table> input,
                                std::unique_ptr<Table>& output,
                                rmm::cuda_stream_view stream,
                                rmm::device_async_resource_ref mr) = 0;

  /**
   * @brief Finalize the operator after the input stream is exhausted.
   *
   * Pipeline drivers call this on every operator once `execute()` will no longer be called.
   * Usually, this is used by sink operators. For example, `ReduceOperator` runs its extract phase
   * so the result becomes retrievable through a sink-specific accessor. `JoinBuildOperator` uses it
   * to insert the build table rows into the hash table.
   *
   * @param[in] stream CUDA stream on which finalization work is launched.
   * @param[in] mr     Device memory resource for any allocations the sink owns.
   */
  virtual void finalize(rmm::cuda_stream_view /* stream */, rmm::device_async_resource_ref /* mr */)
  {
  }
};

}  // namespace dbcompiler
