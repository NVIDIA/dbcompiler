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
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <memory>
#include <vector>

namespace dbcompiler {

/**
 * @brief Default tile size in rows.
 *
 * Tradeoff between per-tile barrier overhead versus shared-memory occupancy. the optimal point is
 * query-dependent, so each `FilterOperator` may override it. Must be a positive multiple of 128 so
 * every tile slice starts on the 16B boundary cp.async.bulk requires.
 */
constexpr SizeType filter_default_tile_rows = 1024;

/**
 * @brief Compiled filter predicate code ready for execution.
 *
 * Compiles a caller-supplied predicate source into LTO IR via NVRTC or libNVVM, then links
 * it with the pre-compiled filter kernel LTO IR object using nvJitLink to produce a
 * ready-to-launch CUDA kernel. The compiled code can be shared across multiple
 * FilterOperator instances.
 *
 * The two constructor overloads select between the NVRTC and libNVVM compile paths via the
 * argument type.
 */
class FilterCodeContainer {
 public:
  /**
   * @brief Compiles a predicate via NVRTC and links it with the filter kernel LTO IR.
   *
   * @param[in] source CUDA source wrapped as an NvrtcSource. The source must define
   * @code
   * extern "C" __device__ bool filter_predicate(
   *     ColumnLayout const* cols, void const* shared_base,
   *     unsigned int local_idx, unsigned int global_idx);
   * @endcode
   * Buffers staged into shared memory are read from the tile at `local_idx`; the rest are read
   * from global memory at `global_idx`.
   * Returning `true` keeps the row, and `false` filters it out.
   */
  explicit FilterCodeContainer(NvrtcSource source);

  /**
   * @brief Compiles a predicate bitcode buffer via libNVVM and links it with the filter
   * kernel LTO IR.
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

  /**
   * @brief Returns the kernel's dynamic shared-memory ceiling (opt-in limit minus the kernel's
   * static shared usage), set once at construction.
   */
  [[nodiscard]] SizeType max_dynamic_smem_bytes() const;

  FilterCodeContainer(FilterCodeContainer const&)            = delete;
  FilterCodeContainer& operator=(FilterCodeContainer const&) = delete;

 private:
  LTOIRModule ltoir_module_;
  CUfunction filter_kernel_;
  SizeType max_dynamic_smem_bytes_;
};

/**
 * @brief A streaming filter operator.
 */
class FilterOperator : public Operator {
 public:
  /**
   * @brief Constructs a filter operator.
   *
   * @param[in] code            The compiled filter code container (must outlive this object)
   * @param[in] preload_columns Input-column indices to stage into shared memory via TMA.
   * @param[in] tile_rows       Number of rows in each processing tile. Must be a positive
   *                            multiple of 128.
   */
  explicit FilterOperator(FilterCodeContainer const* code,
                          std::vector<SizeType> preload_columns = {},
                          SizeType tile_rows                    = filter_default_tile_rows);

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
  std::vector<SizeType> preload_columns_;  ///< Columns to TMA-stage; empty => no staging.
  SizeType tile_rows_;                     ///< Per-query processing tile size in rows.
};

}  // namespace dbcompiler
