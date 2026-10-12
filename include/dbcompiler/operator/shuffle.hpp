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
#include <dbcompiler/runtime/exchange.hpp>

#include <cuda.h>

#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler {

/// Compiled row hasher linked with the precompiled hash-partition metadata kernel.
class HashPartitionCodeContainer : public CodeContainer {
 public:
  explicit HashPartitionCodeContainer(NvvmSource row_hash_source);

  /// Computes the row routing shared by all columns during buffered hash partitioning.
  [[nodiscard]] CUfunction partition_kernel() const;
  [[nodiscard]] SizeType max_dynamic_smem_bytes() const;
  [[nodiscard]] std::vector<SizeType> const& preload_columns() const;

 private:
  void resolve_kernel(LTOIRModule const& module);

  DeviceKernel partition_kernel_{};
  SizeType max_dynamic_smem_bytes_{};
  std::vector<SizeType> preload_columns_;
};

/// Hash-partitions each input chunk and publishes dense owning partitions to their receivers.
/// Counts above 65,536 logical partitions throw NotImplementedError during construction.
class HashShuffleSinkOperator : public Operator {
 public:
  HashShuffleSinkOperator(HashPartitionCodeContainer const* code,
                          SizeType tile_rows,
                          SizeType num_partitions,
                          SizeType num_instances,
                          std::unique_ptr<ExchangePublication> publication);

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

 private:
  HashPartitionCodeContainer const* code_;
  SizeType tile_rows_;
  SizeType num_partitions_;
  SizeType num_instances_;
  std::unique_ptr<ExchangePublication> publication_;
};

/// Splits each producer's complete input into approximately equal contiguous pieces.
/// Cuts within each input chunk start at multiples of 16 rows, preserving TMA alignment.
/// Aligned plain dense columns borrow input ranges. Other columns materialize into owning storage.
class SplitShuffleSinkOperator : public Operator {
 public:
  SplitShuffleSinkOperator(SizeType num_instances,
                           std::unique_ptr<ExchangePublication> publication);

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

 private:
  SizeType num_instances_;
  // Declared before publication_ so published descriptors are destroyed before their storage.
  std::vector<std::unique_ptr<Column>> retained_columns_;
  std::unique_ptr<ExchangePublication> publication_;
  std::mutex mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
};

}  // namespace dbcompiler
