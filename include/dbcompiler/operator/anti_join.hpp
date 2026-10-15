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
#include <dbcompiler/operator/semi_join.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <atomic>
#include <memory>

namespace dbcompiler {

// Left anti join: emit each left row that has no match in the right table -- the complement of left
// semi join. As with semi join the same logical result is produced two ways, differing only in
// which side builds the hash map so the caller can build over the smaller input:
//   * build-right: build the hash map from the right table, stream the left as probe, emit the
//                  unmatched left rows directly.
//   * build-left:  build the hash map from the left table, stream the right as probe to mark a
//                  match mask, then emit the *unmarked* left rows from a separate source operator.
// LLVM hashers use physical build/probe names. `row_predicate` uses (probe, build) order.
//
// build-left reuses the semi-join probe verbatim -- its mark-mask kernel and probe sink only record
// which build (left) rows matched, which is exactly the information the anti emit needs; the anti
// semantics live entirely in the emit step, which keeps the *unmarked* rows. Those reused pieces
// are exposed below under anti-join names. Only build-right needs a distinct kernel, because it
// emits during probing and must also invert how a negative Bloom answer is treated (a guaranteed
// non-match is kept, not dropped).

/**
 * @brief Compiled fragments for build-right left anti join.
 */
class AntiJoinBuildRightProbeCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures the probe fragments to compile and link with the build-right anti probe
   * kernel.
   *
   * @param[in] left_hasher Source defining `row_hash_left` (the probe side).
   * @param[in] predicate   Source defining 32-bit `row_predicate(probe, build)`.
   */
  AntiJoinBuildRightProbeCodeContainer(NvrtcSource left_hasher, NvrtcSource predicate);

  /**
   * @brief Captures LLVM bitcode probe fragments and links them with the build-right kernel.
   *
   * @param[in] probe_hasher Source defining `row_hash_probe`.
   * @param[in] predicate Source defining 32-bit `row_predicate(probe, build)`.
   */
  AntiJoinBuildRightProbeCodeContainer(NvvmSource probe_hasher, NvvmSource predicate);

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
 * @brief A streaming operator for build-right left anti join probing.
 *
 * Before the first execute(), the referenced `JoinBuildMultiChunkOperator` must be finalized so
 * that the hash map has been built and outlive this operator. Each execute() probes one left chunk
 * against the right-built hash table and emits a single output chunk, late-materialized as a
 * position list over the input chunk.
 */
class AntiJoinBuildRightProbeOperator : public Operator {
 public:
  /**
   * @brief Constructs the build-right anti-join probe.
   *
   * @param[in] code      Compiled probe fragments and kernel; must outlive this object.
   * @param[in] build     Finalized multi-chunk build operator over the right table; must outlive
   *                      this object.
   * @param[in] tile_rows Probe rows per tile. Must be a positive multiple of 128 and at least the
   *                      kernel block size.
   */
  AntiJoinBuildRightProbeOperator(AntiJoinBuildRightProbeCodeContainer const* code,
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
  AntiJoinBuildRightProbeCodeContainer const* code_;
  JoinBuildMultiChunkOperator const* build_;
  SizeType tile_rows_;
};

// Build-left anti join reuses the semi-join mark-mask probe unchanged: it only records which build
// (left) rows were matched by some probe (right) row, which is exactly the information the anti
// emit needs. These aliases let anti-join pipelines name the reused pieces consistently; the anti
// semantics live entirely in `AntiJoinBuildLeftEmitOperator` below.
using AntiJoinBuildLeftProbeCodeContainer = SemiJoinBuildLeftProbeCodeContainer;
using AntiJoinBuildLeftProbeOperator      = SemiJoinBuildLeftProbeOperator;

/**
 * @brief Source operator that emits the unmatched build (left) rows after probing completes.
 *
 * With replicated input, combines delivered match masks and emits each assigned row only if no
 * instance matched it. The publishing endpoint must retain borrowed mask storage until emit
 * completes.
 *
 * The local build-left anti counterpart of `SemiJoinBuildLeftEmitOperator`. Emits one output chunk
 * per build chunk via `execute(nullptr, ...)`: it compacts that build chunk's mask slice into the
 * local indices of the rows that were never matched (mask == 0) and late-materializes them as a
 * position list over a non-owning view of the build chunk (projected to the build operator's output
 * columns). Returns `has_more_output` until the build chunks are exhausted, then `finished` with a
 * null output.
 *
 * It depends on both phases during emit -- the build columns and per-chunk row counts from the
 * `JoinBuildMultiChunkOperator`, and the match mask from the probe sink -- both of which must
 * outlive output consumption.
 */
class AntiJoinBuildLeftEmitOperator : public Operator {
 public:
  /**
   * @brief Constructs the build-left anti emit source.
   *
   * @param[in] build Finalized multi-chunk build operator over the left table; owns the build
   *                  columns the output references, so it must outlive output consumption.
   * @param[in] probe The match-mask source (a build-left probe sink) whose mask is read; must
   *                  outlive this object. Typed to `MatchMaskSource` so either the row-oriented
   *                  `AntiJoinBuildLeftProbeOperator` or the run-oriented RLE probe can feed it.
   */
  AntiJoinBuildLeftEmitOperator(JoinBuildMultiChunkOperator const* build,
                                MatchMaskSource const* probe);

  /// Emit globally unmatched rows after combining delivered replica masks.
  AntiJoinBuildLeftEmitOperator(JoinBuildMultiChunkOperator const* build,
                                std::unique_ptr<ExchangeInput> masks,
                                SizeType num_instances,
                                rmm::cuda_stream_view stream);
  ~AntiJoinBuildLeftEmitOperator() override;

  /**
   * @brief Emits the next chunk of unmatched left rows. `input` must be null (source operator).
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

  std::unique_ptr<join_common::MergedMaskEmitOperator> merged_masks_;
  std::atomic<SizeType> next_chunk_{0};
};

}  // namespace dbcompiler
