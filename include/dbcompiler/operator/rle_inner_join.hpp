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

#include <dbcompiler/compression/codec_spec.hpp>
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

// Distinct-key inner join specialized for a probe side whose join key is whole-column RLE encoded
// (e.g. TPC-H Q5: orders is the build/right side with unique o_orderkey, lineitem the probe/left
// side with l_orderkey RLE encoded). It produces exactly what
// `DistinctKeyInnerJoinProbeOperator` produces -- the same matched `(probe row, build row)` pairs,
// emitted as the same late-materialized left-then-right columns -- but consumes the key column as
// runs instead of rows: each run is hashed and looked up once, and a match then repeats its one
// build row across the run's rows.
//
// The saving is the key column itself. The row-oriented probe needs the key at every row, which
// forces lowering to decode the runs into a dense column first; this probe reads one value per run
// straight out of the compressed value stream, so nothing decodes and the hash-table traffic drops
// by the average run length.
//
// Like the run-oriented semi join, this operator is a specialization and not a separate join
// semantics: whether a plan uses it is decided during lowering from the probe key's physical
// encoding, and any key it cannot read falls back to the row-oriented probe.

/**
 * @brief Compiled JIT fragments for the run-oriented distinct-key inner join probe.
 *
 * The two fragments are the same seams the run-oriented semi join defines, so one pair of generated
 * fragments serves both:
 *   * `rle_probe_hash`     hashes one int64 run/key value; must agree with the build-side hasher.
 *   * `rle_probe_residual` the match condition for one (build row, probe row, probe key) tuple, as
 *                          a 32-bit zero or nonzero; nonzero when the query has no residual.
 *
 * The probe kernel is precompiled once per run-values encoding it can read, and the container links
 * the one that `run_values_codec` names.
 */
class RleDistinctKeyInnerJoinProbeCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures the probe fragments to compile and link with the run-oriented probe kernel.
   *
   * Throws `NotImplementedError` if no probe kernel reads run values encoded as
   * `run_values_codec`.
   *
   * @param[in] hash             Source defining `rle_probe_hash(long long)`.
   * @param[in] residual         Source defining `rle_probe_residual(build_cols, build_row,
   *                             probe_cols, probe_row, probe_key)`.
   * @param[in] run_values_codec Encoding of the probe key's run values.
   */
  RleDistinctKeyInnerJoinProbeCodeContainer(NvrtcSource hash,
                                            NvrtcSource residual,
                                            CodecKind run_values_codec);

  /**
   * @brief Captures LLVM bitcode probe fragments and links them with the run-oriented probe kernel.
   */
  RleDistinctKeyInnerJoinProbeCodeContainer(NvvmSource hash,
                                            NvvmSource residual,
                                            CodecKind run_values_codec);

  /**
   * @brief The linked probe kernel. Throws `LogicError` unless `run_values_codec` is the encoding
   * this container was constructed for.
   */
  [[nodiscard]] CUfunction probe_kernel(CodecKind run_values_codec) const;

 private:
  void resolve_kernels(LTOIRModule const& module);

  CodecKind run_values_codec_;
  DeviceKernel probe_kernel_{};
};

/**
 * @brief A streaming operator for distinct-key inner join probing over an RLE-encoded probe key.
 *
 * Before the first execute(), the referenced `JoinBuildConcatenateOperator` must be finalized so
 * its hash map is built, and it must outlive this operator and any output it backs. Each execute()
 * probes one left chunk and emits one output chunk in logical left-then-right order: the probe
 * columns, then the build columns named by the build operator's `build_output_column_indices`, all
 * late-materialized. Output row order is unspecified.
 *
 * The probe key must be searchable whole-column INT64 RLE with plain run boundaries and a supported
 * run-values encoding, and it keeps that encoding in the output, where it carries the matched rows'
 * position list for a downstream `Column::materialize` to decode. The build key must be a plain
 * INT64 column, which is what the concatenating build always produces. Other columns are available
 * to the residual predicate.
 */
class RleDistinctKeyInnerJoinProbeOperator : public Operator {
 public:
  /**
   * @brief Constructs the run-oriented distinct-key inner join probe.
   *
   * @param[in] code                 Compiled probe fragments and kernel; must outlive this object.
   * @param[in] build                Finalized concatenate build operator over the right table; must
   *                                 outlive this object and any output it backs.
   * @param[in] build_key_column_idx Index of the join key in the concatenated build table.
   * @param[in] probe_key_column_idx Index of the RLE join key in each probe chunk.
   * @param[in] has_residual         Whether the linked `rle_probe_residual` tests anything. False
   *                                 takes the whole-run output path, which never reads a probe row.
   */
  RleDistinctKeyInnerJoinProbeOperator(RleDistinctKeyInnerJoinProbeCodeContainer const* code,
                                       JoinBuildConcatenateOperator const* build,
                                       SizeType build_key_column_idx,
                                       SizeType probe_key_column_idx,
                                       bool has_residual);

  /**
   * @brief Probes one left chunk's runs and emits a table with matched row pairs.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  RleDistinctKeyInnerJoinProbeCodeContainer const* code_;
  JoinBuildConcatenateOperator const* build_;
  SizeType build_key_column_idx_;
  SizeType probe_key_column_idx_;
  bool has_residual_;
};

}  // namespace dbcompiler
