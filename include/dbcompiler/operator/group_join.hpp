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
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/plan/join.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler {

/**
 * @brief Compiled fragments for probing a unique build and aggregating by build row.
 */
class GroupJoinCodeContainer : public CodeContainer {
 public:
  GroupJoinCodeContainer(NvrtcSource probe_hasher,
                         NvrtcSource predicate,
                         NvrtcSource init,
                         NvrtcSource update,
                         NvrtcSource extract,
                         JoinBuildSide probe_side);

  GroupJoinCodeContainer(NvvmSource probe_hasher,
                         NvvmSource predicate,
                         NvvmSource init,
                         NvvmSource update,
                         NvvmSource extract,
                         JoinBuildSide probe_side);

  [[nodiscard]] CUfunction init_kernel() const;
  [[nodiscard]] CUfunction probe_kernel() const;
  [[nodiscard]] CUfunction extract_kernel() const;
  [[nodiscard]] SizeType max_dynamic_smem_bytes() const;
  [[nodiscard]] std::vector<SizeType> const& preload_columns() const;

 private:
  void add_init_unit(std::vector<NvrtcSource> nvrtc_sources, std::vector<NvvmSource> nvvm_sources);
  void add_probe_unit(std::vector<NvrtcSource> nvrtc_sources,
                      std::vector<NvvmSource> nvvm_sources,
                      JoinBuildSide probe_side);
  void add_extract_unit(std::vector<NvrtcSource> nvrtc_sources,
                        std::vector<NvvmSource> nvvm_sources);

  DeviceKernel init_kernel_{};
  DeviceKernel probe_kernel_{};
  DeviceKernel extract_kernel_{};
  SizeType max_dynamic_smem_bytes_{};
  std::vector<SizeType> preload_columns_;
};

/**
 * @brief Result sink that aggregates unique-build outer-join matches by build row.
 */
class GroupJoinOperator : public Operator, public ResultSink {
 public:
  GroupJoinOperator(GroupJoinCodeContainer const* code,
                    JoinBuildConcatenateOperator const* build,
                    SizeType aggregate_state_size,
                    std::vector<DataType> probe_column_types,
                    std::vector<DataType> key_column_types,
                    std::vector<DataType> output_aggregate_column_types,
                    SizeType tile_rows);

  ~GroupJoinOperator() override;

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

  [[nodiscard]] std::unique_ptr<Table> release_result() override;

 private:
  struct State;

  [[nodiscard]] std::unique_ptr<State> make_state(rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr) const;

  GroupJoinCodeContainer const* code_;
  JoinBuildConcatenateOperator const* build_;
  SizeType aggregate_state_size_;
  std::vector<DataType> probe_column_types_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> output_aggregate_column_types_;
  SizeType tile_rows_;

  std::mutex state_mutex_;
  std::unique_ptr<State> state_;
  bool finalized_{false};
  std::unique_ptr<Table> result_;
};

}  // namespace dbcompiler
