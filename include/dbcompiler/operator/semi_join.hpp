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
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler {

/// Default number of streamed probe rows in one semi-join TMA tile, for either build strategy.
inline constexpr SizeType semi_join_default_tma_preload_tile_rows = 1024;

// Left semi join: emit each left row that has at least one match in the right table. The same
// logical result is produced two ways, differing only in which side builds the hash map so the
// caller can build over the smaller input:
//   * build-right: build the hash map from the right table, stream the left as probe, emit matched
//                  left rows directly.
//   * build-left:  build the hash map from the left table, stream the right as probe to mark a
//                  match mask, then emit the marked left rows from a separate source operator.

/**
 * @brief Compiled fragments for build-right left semi join.
 */
class SemiJoinBuildRightProbeCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures the probe fragments to compile and link with the build-right probe kernel.
   *
   * @param[in] left_hasher Source defining `row_hash_left` (the probe side).
   * @param[in] predicate   Source defining 32-bit `row_predicate(probe, build)`.
   */
  SemiJoinBuildRightProbeCodeContainer(NvrtcSource left_hasher, NvrtcSource predicate);

  /**
   * @brief Captures LLVM bitcode probe fragments and links them with the build-right kernel.
   *
   * @param[in] probe_hasher Source defining `row_hash_probe`.
   * @param[in] predicate Source defining 32-bit `row_predicate(probe, build)`.
   */
  SemiJoinBuildRightProbeCodeContainer(NvvmSource probe_hasher, NvvmSource predicate);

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
 * @brief A streaming operator for build-right left semi join probing.
 *
 * Before the first execute(), the referenced `JoinBuildMultiChunkOperator` must be finalized so
 * that the hash map has been built and outlive this operator. Each execute() probes one left chunk
 * against the right-built hash table and emits a single output chunk, late-materialized as a
 * position list over the input chunk.
 */
class SemiJoinBuildRightProbeOperator : public Operator {
 public:
  /**
   * @brief Constructs the build-right semi-join probe.
   *
   * @param[in] code      Compiled probe fragments and kernel; must outlive this object.
   * @param[in] build     Finalized multi-chunk build operator over the right table; must outlive
   *                      this object.
   * @param[in] tile_rows Probe rows per tile. Must be a positive multiple of 128 and at least the
   *                      kernel block size.
   */
  SemiJoinBuildRightProbeOperator(SemiJoinBuildRightProbeCodeContainer const* code,
                                  JoinBuildMultiChunkOperator const* build,
                                  SizeType tile_rows = semi_join_default_tma_preload_tile_rows);

  /**
   * @brief Probes one left chunk. Returns finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  SemiJoinBuildRightProbeCodeContainer const* code_;
  JoinBuildMultiChunkOperator const* build_;
  SizeType tile_rows_;
};

/**
 * @brief Compiled fragments for build-left left semi join.
 */
class SemiJoinBuildLeftProbeCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures the probe fragments to compile and link with the build-left probe kernel.
   *
   * @param[in] right_hasher Source defining `row_hash_right` (the probe side).
   * @param[in] predicate    Source defining 32-bit `row_predicate(probe, build)`.
   */
  SemiJoinBuildLeftProbeCodeContainer(NvrtcSource right_hasher, NvrtcSource predicate);

  /**
   * @brief Captures LLVM bitcode probe fragments and links them with the build-left kernel.
   *
   * @param[in] probe_hasher Source defining `row_hash_probe`.
   * @param[in] predicate Source defining 32-bit `row_predicate(probe, build)`.
   */
  SemiJoinBuildLeftProbeCodeContainer(NvvmSource probe_hasher, NvvmSource predicate);

  [[nodiscard]] CUfunction probe_kernel() const;

  /// Returns the kernel's dynamic shared-memory ceiling.
  [[nodiscard]] SizeType max_dynamic_smem_bytes() const;

  /// Returns the probe columns using TMA preload.
  [[nodiscard]] std::vector<SizeType> const& preload_columns() const;

 private:
  void resolve_kernels(LTOIRModule const& module);

  DeviceKernel probe_kernel_{};
  SizeType max_dynamic_smem_bytes_{};
  std::vector<SizeType> preload_columns_;
};

/**
 * @brief Read interface for a per-build-chunk semi-join match mask.
 *
 * A build-left probe sink marks which build (left) rows were matched into a byte mask and exposes
 * it one slice per build chunk. `SemiJoinBuildLeftEmitOperator` reads the mask through this
 * interface instead of a concrete probe type, so any probe that produces the same build-row match
 * mask -- the row-oriented `SemiJoinBuildLeftProbeOperator` or the run-oriented
 * `RleSemiJoinBuildLeftProbeOperator` -- can feed the same emit source.
 */
class MatchMaskSource {
 public:
  virtual ~MatchMaskSource() = default;

  /**
   * @brief Device pointer to build chunk `chunk_idx`'s slice of the match mask.
   *
   * Returns nullptr if no chunk was ever probed (the mask was never allocated), which the emit
   * source treats as "no matches".
   */
  [[nodiscard]] virtual uint8_t const* chunk_mask(SizeType chunk_idx) const = 0;
};

/**
 * @brief A sink operator for build-left left semi join probing.
 *
 * Before the first execute(), the referenced `JoinBuildMultiChunkOperator` must be finalized so
 * that the hash map has been built and outlive this operator. A left row's matched status is not
 * final until the whole right (probe) stream is consumed, so this is a sink: each execute() marks
 * matches into a shared byte mask and emits no output. This operator owns the match state, one
 * contiguous `byte_mask` sized `total_build_rows()`. The matched rows are emitted later by
 * `SemiJoinBuildLeftEmitOperator`, which reads this mask.
 */
class SemiJoinBuildLeftProbeOperator : public Operator, public MatchMaskSource {
 public:
  /**
   * @brief Constructs the build-left semi-join probe sink.
   *
   * @param[in] code      Compiled probe fragments and kernel; must outlive this object.
   * @param[in] build     Finalized multi-chunk build operator over the left table; must outlive
   *                      this object.
   * @param[in] tile_rows Probe rows per tile. Must be a positive multiple of 128 and at least the
   *                      kernel block size.
   */
  SemiJoinBuildLeftProbeOperator(SemiJoinBuildLeftProbeCodeContainer const* code,
                                 JoinBuildMultiChunkOperator const* build,
                                 SizeType tile_rows = semi_join_default_tma_preload_tile_rows);

  /**
   * @brief Marks the build rows matched by this right chunk. Sets output to null; returns finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

  /**
   * @brief Device pointer to build chunk `chunk_idx`'s slice of the match mask.
   *
   * Returns nullptr if no chunk was ever probed (the mask was never allocated), which the emit
   * source treats as "no matches".
   */
  [[nodiscard]] uint8_t const* chunk_mask(SizeType chunk_idx) const override;

 private:
  // Lazily allocates and zeros the match mask.
  void initialize_byte_mask(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  SemiJoinBuildLeftProbeCodeContainer const* code_;
  JoinBuildMultiChunkOperator const* build_;
  SizeType tile_rows_;

  std::mutex init_mutex_;
  bool initialized_{false};
  std::unique_ptr<rmm::device_uvector<uint8_t>> byte_mask_;  ///< One byte per build row.
  std::vector<SizeType> chunk_offsets_;  ///< Host prefix sum of chunk row counts.
  std::unique_ptr<rmm::device_uvector<uint8_t*>>
    chunk_mask_ptrs_;  ///< Per-chunk mask base pointers.
};

/**
 * @brief Source operator that emits the matched build (left) rows after probing completes.
 *
 * Emits one output chunk per build chunk via `execute(nullptr, ...)`: it compacts that build
 * chunk's mask slice into local matched row indices and late-materializes them as a position list
 * over a non-owning view of the build chunk (projected to the build operator's output columns).
 * Returns `has_more_output` until the build chunks are exhausted, then `finished` with a null
 * output. It depends on both phases during emit -- the build columns and per-chunk row counts from
 * the `JoinBuildMultiChunkOperator`, and the match mask from a `MatchMaskSource` (the build-left
 * probe sink) -- both of which must outlive output consumption.
 */
class SemiJoinBuildLeftEmitOperator : public Operator {
 public:
  /**
   * @brief Constructs the build-left emit source.
   *
   * @param[in] build Finalized multi-chunk build operator over the left table; owns the build
   *                  columns the output references, so it must outlive output consumption.
   * @param[in] probe The match-mask source (a build-left probe sink) whose mask is read; must
   *                  outlive this object.
   */
  SemiJoinBuildLeftEmitOperator(JoinBuildMultiChunkOperator const* build,
                                MatchMaskSource const* probe);

  /**
   * @brief Emits the next build chunk's matched rows. `input` must be null (source operator).
   *
   * Safe to call concurrently from multiple threads on distinct streams.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  JoinBuildMultiChunkOperator const* build_;
  MatchMaskSource const* probe_;

  std::atomic<SizeType> next_chunk_{0};
};

}  // namespace dbcompiler
