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

#include "mask_compaction.hpp"

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/runtime/exchange.hpp>

#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler::join_common {
/**
 * @brief Retains delivered replica mask fragments and selects assigned rows by polarity.
 *
 * Borrowed mask storage remains owned by the publishing endpoint, which must retain it until
 * emission completes. Replica fragments are read on first execution, outside pipeline
 * construction. Concurrent workers share the initialized masks and any initialization failure.
 */
class MergedMaskEmitOperator : public Operator {
 public:
  MergedMaskEmitOperator(JoinBuildMultiChunkOperator const* build,
                         std::unique_ptr<ExchangeInput> masks,
                         SizeType num_instances,
                         MaskPolarity polarity);
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  JoinBuildMultiChunkOperator const* build_;
  MaskPolarity polarity_;
  std::unique_ptr<ExchangeInput> masks_;
  SizeType num_instances_;
  std::exception_ptr initialization_failure_;
  struct MaskRange {
    SizeType chunk_idx;
    SizeType offset;
    std::vector<std::unique_ptr<Table>> fragments;
    std::unique_ptr<rmm::device_uvector<SizeType>> selected_indices;
  };
  std::vector<MaskRange> mask_ranges_;
  std::once_flag prepare_masks_once_;
  void read_mask_ranges(cuda::stream_ref stream);
  void prepare_mask_indices(cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  std::atomic<SizeType> next_chunk_{0};
};
}  // namespace dbcompiler::join_common
