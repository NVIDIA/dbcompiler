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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <algorithm>
#include <utility>

namespace dbcompiler {

TableScanOperator::TableScanOperator(Catalog const* catalog,
                                     std::string table_name,
                                     std::vector<SizeType> projection,
                                     SizeType chunk_size)
  : projection_(std::move(projection)), chunk_size_(chunk_size)
{
  DBCOMPILER_EXPECTS(catalog != nullptr, "TableScanOperator: catalog must not be null");
  DBCOMPILER_EXPECTS(chunk_size_ > 0, "TableScanOperator: chunk_size must be positive");
  DBCOMPILER_EXPECTS(!projection_.empty(), "TableScanOperator: projection must be non-empty");

  auto const& schema     = catalog->get_schema(table_name);
  auto const num_columns = static_cast<SizeType>(schema.size());

  for (auto const col_idx : projection_) {
    DBCOMPILER_EXPECTS(col_idx < num_columns, "TableScanOperator: projection index out of range");
  }

  auto const& source_partitions = catalog->get_partitions(table_name);
  partitions_.reserve(source_partitions.size());
  for (auto const& partition : source_partitions) {
    partitions_.push_back(partition.get());
  }

  for (SizeType partition_idx = 0; partition_idx < partitions_.size(); ++partition_idx) {
    SizeType const partition_rows = partitions_[partition_idx]->num_rows();

    // Compressed columns can only be viewed as a whole partition (row-level slicing of a
    // FOR_BITPACK blob is future work), so a partition that projects any compressed column is
    // emitted as a single chunk regardless of chunk_size.
    bool partition_has_compressed = false;
    for (auto const col_idx : projection_) {
      if (partitions_[partition_idx]->column(col_idx)->data_compression() != Compression::NONE) {
        partition_has_compressed = true;
        break;
      }
    }
    if (partition_has_compressed) {
      chunks_.push_back({partition_idx, 0, partition_rows});
      continue;
    }

    SizeType const num_chunks = divide_round_up(partition_rows, chunk_size_);
    for (SizeType chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
      SizeType const row_start = chunk_idx * chunk_size_;
      SizeType const num_rows  = std::min(chunk_size_, partition_rows - row_start);
      chunks_.push_back({partition_idx, row_start, num_rows});
    }
  }
}

OperatorState TableScanOperator::execute(std::unique_ptr<Table> input,
                                         std::unique_ptr<Table>& output,
                                         rmm::cuda_stream_view /*stream*/,
                                         rmm::device_async_resource_ref /*mr*/)
{
  DBCOMPILER_EXPECTS(input == nullptr,
                     "TableScanOperator::execute: input must be null (source operator)");

  auto const chunk_idx = next_chunk_.fetch_add(1, std::memory_order_relaxed);
  if (chunk_idx >= chunks_.size()) {
    output = nullptr;
    return OperatorState::finished;
  }

  auto const& descriptor = chunks_[chunk_idx];
  output                 = partitions_[descriptor.partition_idx]->view(
    descriptor.row_start, descriptor.row_start + descriptor.num_rows, projection_);
  return chunk_idx + 1 < chunks_.size() ? OperatorState::has_more_output : OperatorState::finished;
}

}  // namespace dbcompiler
