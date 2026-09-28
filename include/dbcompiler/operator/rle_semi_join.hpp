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
#include <dbcompiler/operator/semi_join.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler {

// Build-left semi join specialized for a probe side whose join key is whole-column RLE encoded
// (e.g. TPC-H Q4: orders is the build/left side, lineitem the probe/right side, with l_orderkey RLE
// encoded). It mirrors `SemiJoinBuildLeftProbeOperator` / `SemiJoinBuildLeftEmitOperator` but the
// probe consumes the key column as runs instead of rows: one warp recovers `rle_runs_per_warp` runs
// (each run's row span is read directly from the blob's run_offsets section), then probes the build
// hash table once per run and, on an int64 key match, marks the build row if any row in the run
// satisfies the residual predicate (EXISTS).
//
// The probe is query-agnostic: the key hash and the residual predicate are JIT fragments supplied
// through `RleSemiJoinBuildLeftProbeCodeContainer` (just like the row-oriented
// `SemiJoinBuildLeftProbe`), not baked into the kernel. The injected hash, the Bloom filter, and
// the open-addressed slot protocol must match the build kernel exactly, so this operator pairs only
// with a `JoinBuildMultiChunkOperator` built with the matching int64-key hasher.
//
// Only the build-left layout is implemented. A build-right RLE variant -- hash the small filter
// side and RLE-probe the large output side, emitting matched probe rows directly like
// `SemiJoinBuildRightProbeOperator` -- is feasible but not yet needed by any query.

/**
 * @brief Compiled JIT fragments for the run-oriented build-left semi-join probe.
 *
 * The two probe-side fragments are linked with the precompiled run-oriented probe kernel and
 * define its query-specific seams:
 *   * `rle_probe_hash`     hashes one int64 run/key value; must agree with the build-side hasher.
 *   * `rle_probe_residual` the match condition for one (build row, probe row, probe key) tuple, as
 *                          a 32-bit zero or nonzero; nonzero for a pure semi join with no extra
 *                          condition.
 *
 * The probe kernel is precompiled once per run-values encoding it can read, and the container links
 * the one that `run_values_codec` names.
 */
class RleSemiJoinBuildLeftProbeCodeContainer : public CodeContainer {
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
  RleSemiJoinBuildLeftProbeCodeContainer(NvrtcSource hash,
                                         NvrtcSource residual,
                                         CodecKind run_values_codec);

  /**
   * @brief Captures LLVM bitcode probe fragments and links them with the run-oriented probe kernel.
   */
  RleSemiJoinBuildLeftProbeCodeContainer(NvvmSource hash,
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
 * @brief A sink operator for build-left semi join probing over an RLE-encoded probe key.
 *
 * Before the first execute(), the referenced `JoinBuildMultiChunkOperator` must be finalized so its
 * hash map is built, and it must outlive this operator. Each execute() marks the build rows matched
 * by one probe chunk into a shared byte mask and emits no output; the matched rows are emitted
 * later by `SemiJoinBuildLeftEmitOperator` (shared with the row-oriented semi join), which reads
 * this mask through the `MatchMaskSource` interface.
 *
 * The probe key must be searchable whole-column INT64 RLE with plain run boundaries and a supported
 * run-values encoding. The build key must be plain INT64. Either key may be in any column. Other
 * columns are available to the residual predicate.
 */
class RleSemiJoinBuildLeftProbeOperator : public Operator, public MatchMaskSource {
 public:
  /**
   * @brief Constructs the RLE build-left semi-join probe sink.
   *
   * @param[in] code                  Compiled probe fragments and kernel; must outlive this object.
   * @param[in] build                 Finalized multi-chunk build operator over the left table; must
   *                                  outlive this.
   * @param[in] build_key_column_idx  Index of the join key in the build chunks.
   * @param[in] probe_key_column_idx  Index of the RLE join key in each probe chunk.
   */
  RleSemiJoinBuildLeftProbeOperator(RleSemiJoinBuildLeftProbeCodeContainer const* code,
                                    JoinBuildMultiChunkOperator const* build,
                                    SizeType build_key_column_idx,
                                    SizeType probe_key_column_idx);

  /**
   * @brief Marks the build rows matched by this probe chunk. Sets output to null; returns finished.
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

  RleSemiJoinBuildLeftProbeCodeContainer const* code_;
  JoinBuildMultiChunkOperator const* build_;
  SizeType build_key_column_idx_;
  SizeType probe_key_column_idx_;

  std::mutex init_mutex_;
  bool initialized_{false};
  std::unique_ptr<rmm::device_uvector<uint8_t>> byte_mask_;  ///< One byte per build row.
  std::vector<SizeType> chunk_offsets_;  ///< Host prefix sum of chunk row counts.
  std::unique_ptr<rmm::device_uvector<uint8_t*>>
    chunk_mask_ptrs_;  ///< Per-chunk mask base pointers.
  std::unique_ptr<rmm::device_uvector<long long const*>>
    build_key_ptrs_;  ///< Per-chunk build key base pointers.
};

// The emit (mask-compaction) stage is identical for the row- and run-oriented build-left semi joins
// -- both just compact this probe's match mask into the matched build rows -- so the RLE pipeline
// reuses `SemiJoinBuildLeftEmitOperator` unchanged: it reads the mask through the `MatchMaskSource`
// interface that `RleSemiJoinBuildLeftProbeOperator` implements. This alias lets RLE pipelines name
// the reused emit under the `RleSemiJoinBuildLeft...` family.
using RleSemiJoinBuildLeftEmitOperator = SemiJoinBuildLeftEmitOperator;

}  // namespace dbcompiler
