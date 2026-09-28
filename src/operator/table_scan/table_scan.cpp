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

#include <utility>

namespace dbcompiler {

TableScanOperator::TableScanOperator(Catalog const* catalog,
                                     std::string table_name,
                                     std::vector<SizeType> projection,
                                     std::optional<ScanWork> work)
  : projection_(std::move(projection)), work_{std::vector<std::shared_ptr<ScanWorkQueue>>{}}
{
  DBCOMPILER_EXPECTS(catalog != nullptr, "TableScanOperator: catalog must not be null");
  DBCOMPILER_EXPECTS(!projection_.empty(), "TableScanOperator: projection must be non-empty");

  auto const& schema     = catalog->get_schema(table_name);
  auto const num_columns = static_cast<SizeType>(schema.size());

  for (auto const col_idx : projection_) {
    DBCOMPILER_EXPECTS(col_idx < num_columns, "TableScanOperator: projection index out of range");
  }

  work_ = work.has_value() ? std::move(*work) : local_scan_work(*catalog, table_name);

  auto const& source_partitions = catalog->get_partitions(table_name);
  partitions_.reserve(source_partitions.size());
  for (auto const& partition : source_partitions) {
    partitions_.push_back(partition.get());
  }
}

OperatorState TableScanOperator::execute(std::unique_ptr<Table> input,
                                         std::unique_ptr<Table>& output,
                                         rmm::cuda_stream_view /*stream*/,
                                         rmm::device_async_resource_ref /*mr*/)
{
  DBCOMPILER_EXPECTS(input == nullptr,
                     "TableScanOperator::execute: input must be null (source operator)");

  auto const partition_idx = work_.claim();
  if (!partition_idx.has_value()) {
    output = nullptr;
    return OperatorState::finished;
  }

  DBCOMPILER_EXPECTS(*partition_idx < partitions_.size(), "Scan queue partition exceeds input");

  output = partitions_[*partition_idx]->view(projection_);
  return work_.has_more() ? OperatorState::has_more_output : OperatorState::finished;
}

}  // namespace dbcompiler
