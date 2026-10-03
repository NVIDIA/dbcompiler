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
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/plan/left_outer_join.hpp>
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

/**
 * @brief Compiled fragments for a generic equality outer-join probe.
 */
class OuterJoinProbeCodeContainer : public CodeContainer {
 public:
  OuterJoinProbeCodeContainer(NvrtcSource probe_hasher,
                              NvrtcSource predicate,
                              JoinBuildSide probe_side);

  /**
   * @brief Captures LLVM bitcode probe fragments and links them with the outer-join probe kernels.
   *
   * @param[in] probe_hasher Source defining `row_hash_probe`.
   * @param[in] predicate    Source defining 32-bit `row_predicate(probe, build)`.
   */
  OuterJoinProbeCodeContainer(NvvmSource probe_hasher, NvvmSource predicate);

  [[nodiscard]] CUfunction count_kernel() const;
  [[nodiscard]] CUfunction emit_kernel() const;
  [[nodiscard]] CUfunction distinct_probe_kernel() const;
  [[nodiscard]] SizeType max_dynamic_smem_bytes() const;
  [[nodiscard]] std::vector<SizeType> const& preload_columns() const;

 private:
  void resolve_kernels(LTOIRModule const& module);

  DeviceKernel count_kernel_{};
  DeviceKernel emit_kernel_{};
  DeviceKernel distinct_probe_kernel_{};
  SizeType max_dynamic_smem_bytes_{};
  std::vector<SizeType> preload_columns_;
};

/**
 * @brief Probes one physical side and emits all matching row pairs.
 *
 * Physical output order is all probe columns followed by the selected build columns. When the
 * probe is preserved, an unmatched probe row is emitted with the build's synthetic NULL row and
 * output streams immediately. When the build is preserved, matched chunks also stream immediately,
 * build matches are marked, and drain() emits the NULL-extended unmatched build rows.
 */
class OuterJoinProbeOperator : public Operator {
 public:
  OuterJoinProbeOperator(OuterJoinProbeCodeContainer const* code,
                         JoinBuildConcatenateOperator const* build,
                         bool preserve_probe,
                         OuterJoinStrategy strategy,
                         std::vector<DataType> probe_output_types,
                         SizeType tile_rows = default_tma_preload_tile_rows);

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

  OperatorState drain(std::unique_ptr<Table>& output,
                      rmm::cuda_stream_view stream,
                      rmm::device_async_resource_ref mr) override;

 private:
  void initialize_match_mask(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);
  [[nodiscard]] std::unique_ptr<Table> compose_unmatched_output(rmm::cuda_stream_view stream,
                                                                rmm::device_async_resource_ref mr);

  OuterJoinProbeCodeContainer const* code_;
  JoinBuildConcatenateOperator const* build_;
  bool preserve_probe_;
  OuterJoinStrategy strategy_;
  std::vector<DataType> probe_output_types_;
  SizeType tile_rows_;

  std::mutex state_mutex_;
  bool mask_initialized_{false};
  std::unique_ptr<rmm::device_uvector<uint8_t>> match_mask_;
};

}  // namespace dbcompiler
