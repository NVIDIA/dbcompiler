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

}  // namespace dbcompiler
