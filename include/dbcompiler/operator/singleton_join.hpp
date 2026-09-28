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
#include <mutex>
#include <vector>

namespace dbcompiler {

/// Default number of streamed probe rows in one singleton-join TMA tile.
inline constexpr SizeType singleton_join_default_tma_preload_tile_rows = 1024;

// Singleton join: keep each left row whose predicate holds against the one right row. Unlike the
// hash joins there is no key, no hash table, and no build kernel: the sink below merely holds the
// row, and the probe evaluates the predicate against it for every left row, exactly like a filter
// with a second input.

/**
 * @brief Sink that holds the single row of a singleton join's right input.
 *
 * execute() buffers the right input's chunks, ignoring empty ones. finalize() concatenates them
 * into one dense, plain table that owns every buffer, checks that it holds exactly one row, and
 * exposes that row together with the `ColumnLayout` the probe kernel reads it through. Owning the
 * row is deliberate: it is one row, so copying it is free, and afterwards nothing upstream has to
 * stay alive while probes run. Encoded columns must be decoded before they reach the sink, because
 * the concatenation gathers position lists but does not decode codecs.
 */
class SingletonBuildOperator : public Operator {
 public:
  SingletonBuildOperator() = default;

  /**
   * @brief Buffers one chunk for finalize().
   *
   * `output` is set to nullptr. Null and empty chunks are ignored. Safe to call concurrently.
   * Throws if finalize() already ran.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

  /**
   * @brief Rebuilds the buffered chunks into one owning row and prepares it for probing.
   * Single-use.
   *
   * @throw LogicError if the right input produced zero rows or more than one row, meaning the
   *        plan's singleton guarantee was violated.
   */
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

  /**
   * @brief Non-owning access to the one right row, a dense table that owns all its buffers.
   *
   * @throw LogicError if finalize() has not completed.
   */
  [[nodiscard]] Table const* singleton() const;

  /**
   * @brief ColumnLayout describing `singleton()`.
   *
   * @throw LogicError if finalize() has not completed.
   */
  [[nodiscard]] ColumnLayout const& column_layout() const;

 private:
  std::mutex chunks_mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
  std::unique_ptr<Table> singleton_;
  ColumnLayout column_layout_{};
  bool finalized_{false};
};

/**
 * @brief Compiled fragment for the singleton join probe.
 */
class SingletonJoinProbeCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures the predicate to compile and link with the singleton probe kernel.
   *
   * @param[in] predicate Source defining `uint32_t row_predicate(probe, build)`. The kernel calls
   * it with build row 0.
   */
  explicit SingletonJoinProbeCodeContainer(NvrtcSource predicate);

  /**
   * @brief Captures an LLVM bitcode predicate and links it with the singleton probe kernel.
   */
  explicit SingletonJoinProbeCodeContainer(NvvmSource predicate);

  [[nodiscard]] CUfunction probe_kernel() const;

  /**
   * @brief Returns the kernel's dynamic shared-memory ceiling.
   */
  [[nodiscard]] SizeType max_dynamic_smem_bytes() const;

  /**
   * @brief Returns the set of probe (left) columns using TMA preload.
   */
  [[nodiscard]] std::vector<SizeType> const& preload_columns() const;

 private:
  void resolve_kernels(LTOIRModule const& module);

  DeviceKernel probe_kernel_{};
  SizeType max_dynamic_smem_bytes_{};
  std::vector<SizeType> preload_columns_;
};

/**
 * @brief A streaming operator that filters left chunks against the held right row.
 *
 * Before the first execute(), the referenced `SingletonBuildOperator` must be finalized and must
 * outlive this operator. Each execute() evaluates the predicate for every row of one left chunk
 * and emits a single output chunk, late-materialized as a position list over the input chunk.
 */
class SingletonJoinProbeOperator : public Operator {
 public:
  /**
   * @brief Constructs the singleton join probe.
   *
   * @param[in] code      Compiled predicate and kernel; must outlive this object.
   * @param[in] build     Finalized sink holding the right row; must outlive this object.
   * @param[in] tile_rows Probe rows per tile. Must be a positive multiple of 128 and at least the
   *                      kernel block size.
   */
  SingletonJoinProbeOperator(SingletonJoinProbeCodeContainer const* code,
                             SingletonBuildOperator const* build,
                             SizeType tile_rows = singleton_join_default_tma_preload_tile_rows);

  /**
   * @brief Probes one left chunk. Returns finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  SingletonJoinProbeCodeContainer const* code_;
  SingletonBuildOperator const* build_;
  SizeType tile_rows_;
};

}  // namespace dbcompiler
