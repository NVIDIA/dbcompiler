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
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <memory>

namespace dbcompiler {

/**
 * @brief Compiled fragments for distinct-key inner join.
 *
 * The build is the logical right (with unique keys), so probe is the left: this routes the caller's
 * `row_hash_left` into the probe kernel's `row_hash_probe`.
 */
class DistinctKeyInnerJoinProbeCodeContainer {
 public:
  /**
   * @brief Compiles the probe fragments and links them with the distinct-inner probe kernel.
   *
   * @param[in] left_hasher Source defining `row_hash_left` (the probe side).
   * @param[in] predicate   Source defining `row_predicate(left, right)`.
   */
  DistinctKeyInnerJoinProbeCodeContainer(NvrtcSource left_hasher, NvrtcSource predicate);

  [[nodiscard]] JitTimings const& jit_timings() const;
  [[nodiscard]] CUfunction probe_kernel() const;

  DistinctKeyInnerJoinProbeCodeContainer(DistinctKeyInnerJoinProbeCodeContainer const&) = delete;
  DistinctKeyInnerJoinProbeCodeContainer& operator=(DistinctKeyInnerJoinProbeCodeContainer const&) =
    delete;

 private:
  LTOIRModule ltoir_module_;
  CUfunction probe_kernel_;
};

/**
 * @brief A streaming operator for distinct-key inner join probing.
 *
 * Before the first execute(), the referenced `JoinBuildMultiChunkOperator` must be finalized so
 * that the hash map has been built and outlive this operator. Each execute() probes one left chunk
 * against the right-built (concatenate-mode) hash table and emits a single output chunk pairing
 * each matched probe row with its one build row. Output columns are in logical order -- the probe
 * (left) columns first, then the build columns named by the build operator's
 * `build_output_column_indices`, all late-materialized.
 *
 * A probe-side carried column that is still whole-column RLE passes through encoded, carrying the
 * matched rows' position list; it is decoded downstream by `Column::materialize`.
 */
class DistinctKeyInnerJoinProbeOperator : public Operator {
 public:
  /**
   * @brief Constructs the distinct-key inner join probe.
   *
   * @param[in] code  Compiled probe fragments and kernel; must outlive this object.
   * @param[in] build Finalized concatenate build operator over the right table; must outlive this
   *                  object and any output it backs.
   */
  DistinctKeyInnerJoinProbeOperator(DistinctKeyInnerJoinProbeCodeContainer const* code,
                                    JoinBuildConcatenateOperator const* build);

  /**
   * @brief Probes one left chunk and emits a table with matched row pairs.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  DistinctKeyInnerJoinProbeCodeContainer const* code_;
  JoinBuildConcatenateOperator const* build_;
};

/**
 * @brief Compiled fragments for the generic inner join probe.
 *
 * The build is the logical right and the probe is the logical left, so the caller's `row_hash_left`
 * is routed into `row_hash_probe`.
 */
class GenericInnerJoinProbeCodeContainer {
 public:
  /**
   * @brief Compiles the probe fragments and links them with the generic-inner probe kernels.
   *
   * @param[in] left_hasher Source defining `row_hash_left` (the probe side).
   * @param[in] predicate   Source defining `row_predicate(left, right)`.
   */
  GenericInnerJoinProbeCodeContainer(NvrtcSource left_hasher, NvrtcSource predicate);

  [[nodiscard]] JitTimings const& jit_timings() const;
  [[nodiscard]] CUfunction count_kernel() const;
  [[nodiscard]] CUfunction emit_kernel() const;

  GenericInnerJoinProbeCodeContainer(GenericInnerJoinProbeCodeContainer const&)            = delete;
  GenericInnerJoinProbeCodeContainer& operator=(GenericInnerJoinProbeCodeContainer const&) = delete;

 private:
  LTOIRModule ltoir_module_;
  CUfunction count_kernel_;
  CUfunction emit_kernel_;
};

/**
 * @brief A streaming operator for generic inner join probing.
 *
 * Probes one left chunk per execute() against a finalized concatenate-mode build and emits output
 * columns in logical probe-then-build order, all late-materialized. Because the output is
 * unbounded, execute() runs two passes over the chunk: a counting pass sizes the output exactly,
 * then an emit pass fills it. Output row order is unspecified.
 *
 * Before the first execute(), the referenced build must be finalized and must outlive this operator
 * and any output it backs.
 */
class GenericInnerJoinProbeOperator : public Operator {
 public:
  /**
   * @brief Constructs the generic inner join probe.
   *
   * @param[in] code  Compiled probe fragments and kernels; must outlive this object.
   * @param[in] build Finalized concatenate build operator over the right table; must outlive this
   *                  object and any output it backs.
   */
  GenericInnerJoinProbeOperator(GenericInnerJoinProbeCodeContainer const* code,
                                JoinBuildConcatenateOperator const* build);

  /**
   * @brief Probes one left chunk and emits a table pairing each probe row with every matched build
   * row.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  GenericInnerJoinProbeCodeContainer const* code_;
  JoinBuildConcatenateOperator const* build_;
};

}  // namespace dbcompiler
