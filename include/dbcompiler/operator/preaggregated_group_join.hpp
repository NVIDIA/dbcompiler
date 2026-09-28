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
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/types.hpp>

#include <cuda.h>

#include <memory>
#include <vector>

namespace dbcompiler {

/**
 * @brief Compiles the probe kernel for a packed preaggregated GroupJoin.
 */
class PreaggregatedGroupJoinProbeCodeContainer : public CodeContainer {
 public:
  PreaggregatedGroupJoinProbeCodeContainer(NvvmSource hasher_source, NvvmSource row_pack_source);

  [[nodiscard]] CUfunction probe_kernel() const;
  [[nodiscard]] std::vector<SizeType> const& preload_columns() const;
  [[nodiscard]] SizeType max_dynamic_smem_bytes() const;

 private:
  DeviceKernel probe_kernel_{};
  std::vector<SizeType> preload_columns_;
  SizeType max_dynamic_smem_bytes_{};
};

/**
 * @brief Probes a preaggregated packed hash table with unique preserved keys.
 *
 * The output moves the selected preserved group-key columns from the input and appends one
 * non-nullable INT64 count. A missing packed key contributes the empty aggregate value zero.
 */
class PreaggregatedGroupJoinProbeOperator : public Operator {
 public:
  PreaggregatedGroupJoinProbeOperator(PreaggregatedGroupJoinProbeCodeContainer const* code,
                                      GlobalGroupbyRetainedOperator const* preaggregation,
                                      std::vector<SizeType> key_column_indices,
                                      std::vector<DataType> key_column_types,
                                      SizeType tile_rows);

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  PreaggregatedGroupJoinProbeCodeContainer const* code_;
  GlobalGroupbyRetainedOperator const* preaggregation_;
  std::vector<SizeType> key_column_indices_;
  std::vector<DataType> key_column_types_;
  SizeType tile_rows_;
};

}  // namespace dbcompiler
