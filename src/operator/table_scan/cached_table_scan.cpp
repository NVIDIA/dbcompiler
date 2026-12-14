/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/cached_table_scan.hpp>
#include <dbcompiler/table/pos_list.hpp>

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <utility>

namespace dbcompiler {

CachedTableScanOperator::CachedTableScanOperator(
  Catalog const* catalog,
  std::string const& table_name,
  std::vector<SizeType> projection,
  std::vector<CachedBufferReleasePolicy> buffer_release_policies,
  DeviceInputCache* cache,
  CachedColumnPinSet* escaping_pins,
  std::shared_ptr<ScanWorkQueue> work_queue)
  : projection_(std::move(projection)),
    buffer_release_policies_{std::move(buffer_release_policies)},
    cache_{cache},
    escaping_pins_{escaping_pins}
{
  DBCOMPILER_EXPECTS(catalog != nullptr, "CachedTableScanOperator: catalog must not be null");
  DBCOMPILER_EXPECTS(cache != nullptr, "CachedTableScanOperator: cache must not be null");
  DBCOMPILER_EXPECTS(escaping_pins != nullptr,
                     "CachedTableScanOperator: escaping pin set must not be null");
  DBCOMPILER_EXPECTS(!projection_.empty(), "CachedTableScanOperator: projection must be non-empty");
  DBCOMPILER_EXPECTS(buffer_release_policies_.size() == projection_.size(),
                     "CachedTableScanOperator: cache policy must parallel the projection");

  std::vector<CatalogColumnSchema> const& schema = catalog->get_schema(table_name);
  SizeType const num_columns                     = static_cast<SizeType>(schema.size());
  for (SizeType const column_idx : projection_) {
    DBCOMPILER_EXPECTS(column_idx < num_columns,
                       "CachedTableScanOperator: projection index out of range");
  }

  work_queue_ =
    work_queue != nullptr ? std::move(work_queue) : local_scan_work_queue(*catalog, table_name);

  std::vector<std::unique_ptr<Table const>> const& source_partitions =
    catalog->get_partitions(table_name);
  partitions_.reserve(source_partitions.size());
  for (std::unique_ptr<Table const> const& partition : source_partitions) {
    partitions_.push_back(partition.get());
  }
}

OperatorState CachedTableScanOperator::execute(std::unique_ptr<Table> input,
                                               std::unique_ptr<Table>& output,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input == nullptr,
                     "CachedTableScanOperator::execute: input must be null (source operator)");

  // A worker no longer reads its previous partition when it requests the next one.
  streaming_pins_.release_for_stream(stream);

  auto const partition_idx = work_queue_->claim();
  if (!partition_idx.has_value()) {
    output = nullptr;
    return OperatorState::finished;
  }

  DBCOMPILER_EXPECTS(*partition_idx < partitions_.size(), "Scan queue partition exceeds input");

  Table const* const partition = partitions_[*partition_idx];
  std::vector<std::unique_ptr<Column>> columns;
  std::vector<CachedDeviceColumnHandle> streaming_pins;
  std::vector<CachedDeviceColumnHandle> pipeline_retained_pins;
  std::vector<CachedDeviceColumnHandle> escaping_pins;
  columns.reserve(projection_.size());
  std::unordered_map<PositionList const*, std::shared_ptr<PositionList>> pos_list_views;
  for (SizeType output_idx = 0; output_idx < projection_.size(); ++output_idx) {
    SizeType const column_idx  = projection_[output_idx];
    Column const* const source = partition->column(column_idx);
    // Shadow columns for each buffer type.
    Column const* data_source     = source;
    Column const* varlen_source   = source;
    Column const* validity_source = source;
    Column const* pos_list_source = source;

    CachedBufferReleasePolicy const& release_policy = buffer_release_policies_[output_idx];
    for (std::size_t buffer_idx = 0; buffer_idx < column_buffer_kinds.size(); ++buffer_idx) {
      std::optional<CachedBufferReleaseClass> const& release_class = release_policy[buffer_idx];
      if (!release_class.has_value()) { continue; }

      BufferMask const buffer         = column_buffer_kinds[buffer_idx];
      CachedDeviceColumnHandle handle = cache_->get_or_copy(partition, column_idx, buffer, stream);
      // An uncached buffer still borrows the source. Sibling buffers may remain cached.
      if (!handle) { continue; }

      Column const* const cached_buffer = handle.column();
      if (buffer == data_buffer) { data_source = cached_buffer; }
      if (buffer == varlen_buffer) { varlen_source = cached_buffer; }
      if (buffer == validity_buffer) { validity_source = cached_buffer; }
      if (buffer == pos_list_buffer) { pos_list_source = cached_buffer; }

      switch (*release_class) {
        case CachedBufferReleaseClass::streaming:
          streaming_pins.push_back(std::move(handle));
          break;
        case CachedBufferReleaseClass::pipeline_retained:
          pipeline_retained_pins.push_back(std::move(handle));
          break;
        case CachedBufferReleaseClass::escaping: escaping_pins.push_back(std::move(handle)); break;
      }
    }

    // Each source list is viewed once per chunk, so columns that shared it still share one view.
    std::shared_ptr<PositionList> pos_list = pos_list_source->pos_list();
    if (pos_list != nullptr) {
      std::shared_ptr<PositionList>& pos_list_view = pos_list_views[pos_list.get()];
      if (pos_list_view == nullptr) { pos_list_view = pos_list->view(); }
      pos_list = pos_list_view;
    }

    columns.push_back(
      std::make_unique<Column>(ColumnContents{source->type(),
                                              source->num_rows(),
                                              data_source->data_sequence().view(),
                                              Buffer{varlen_source->varlen(),
                                                     varlen_source->varlen_size(),
                                                     varlen_source->varlen_memory_resource(),
                                                     varlen_source->varlen_location()},
                                              std::move(pos_list),
                                              Buffer{validity_source->validity(),
                                                     validity_source->validity_size(),
                                                     validity_source->validity_memory_resource(),
                                                     validity_source->validity_location()}}));
  }

  streaming_pins_.add(std::move(streaming_pins));
  pipeline_retained_pins_.add(std::move(pipeline_retained_pins));
  escaping_pins_->add(std::move(escaping_pins));

  output = std::make_unique<Table>(partition->num_rows(), std::move(columns));
  return work_queue_->has_more() ? OperatorState::has_more_output : OperatorState::finished;
}

void CachedTableScanOperator::finalize(cuda::stream_ref /*stream*/,
                                       rmm::device_async_resource_ref /*mr*/)
{ streaming_pins_.clear(); }

}  // namespace dbcompiler
