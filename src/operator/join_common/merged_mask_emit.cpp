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

#include "merged_mask_emit.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cuda_runtime.h>

#include <map>
#include <unordered_map>
#include <utility>

namespace dbcompiler::join_common {

MergedMaskEmitOperator::MergedMaskEmitOperator(JoinBuildMultiChunkOperator const* build,
                                               std::unique_ptr<ExchangeInput> masks,
                                               SizeType num_instances,
                                               MaskPolarity polarity)
  : build_{build}, polarity_{polarity}, masks_{std::move(masks)}, num_instances_{num_instances}
{ DBCOMPILER_EXPECTS(build_ != nullptr && masks_ != nullptr, "Missing mask exchange input"); }

void MergedMaskEmitOperator::read_mask_ranges(cuda::stream_ref stream)
{
  std::unordered_map<std::size_t, SizeType> build_chunks;
  for (SizeType chunk_idx = 0; chunk_idx < build_->num_chunks(); ++chunk_idx) {
    auto const& identity = build_->build_chunk(chunk_idx)->exchange_chunk_id;
    DBCOMPILER_EXPECTS(identity.has_value(), "Missing local broadcast chunk identity");
    DBCOMPILER_EXPECTS(build_chunks.emplace(*identity, chunk_idx).second,
                       "Duplicate broadcast chunk identity");
  }
  std::map<std::pair<std::size_t, SizeType>, MaskRange> ranges;
  while (std::unique_ptr<Table> chunk = masks_->next(stream)) {
    DBCOMPILER_EXPECTS(chunk->source_row_range.has_value() && chunk->num_columns() == 1,
                       "Invalid mask exchange fragment");
    Table::SourceRowRange const identity = *chunk->source_row_range;
    auto const build_chunk               = build_chunks.find(identity.chunk_id);
    DBCOMPILER_EXPECTS(build_chunk != build_chunks.end(),
                       "Mask fragment refers to an unknown broadcast chunk");
    SizeType const chunk_idx  = build_chunk->second;
    SizeType const rows       = chunk->num_rows();
    SizeType const build_rows = build_->build_chunk(chunk_idx)->num_rows();
    DBCOMPILER_EXPECTS(identity.offset <= build_rows && rows <= build_rows - identity.offset,
                       "Mask fragment exceeds its build chunk");
    Column const& column = *chunk->column(0);
    DBCOMPILER_EXPECTS(column.type() == DataType{DataType::BOOL} && column.data_spec().is_plain() &&
                         column.pos_list() == nullptr,
                       "Mask exchange requires a dense byte column");
    MaskRange& range = ranges
                         .try_emplace(std::pair{identity.chunk_id, identity.offset},
                                      MaskRange{chunk_idx, identity.offset, {}, nullptr})
                         .first->second;
    DBCOMPILER_EXPECTS(range.fragments.empty() || range.fragments.front()->num_rows() == rows,
                       "Replica mask ranges do not align");
    range.fragments.push_back(std::move(chunk));
  }
  for (auto& entry : ranges) {
    MaskRange& range = entry.second;
    DBCOMPILER_EXPECTS(range.fragments.size() == num_instances_,
                       "Mask exchange is missing a replica fragment");
    mask_ranges_.push_back(std::move(range));
  }
}

void MergedMaskEmitOperator::prepare_mask_indices(cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr)
{
  read_mask_ranges(stream);
  if (mask_ranges_.empty()) { return; }
  std::vector<uint8_t const*> pointers;
  for (MaskRange const& range : mask_ranges_) {
    for (auto const& fragment : range.fragments) {
      pointers.push_back(static_cast<uint8_t const*>(fragment->column(0)->data()));
    }
  }
  auto device_pointers = copy_to_device(pointers, stream, mr);
  rmm::device_uvector<SizeType> counts(mask_ranges_.size(), stream, mr);
  DBCOMPILER_CUDA_TRY(
    cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(SizeType), stream.get()));
  std::size_t pointer_offset = 0;
  for (std::size_t range_idx = 0; range_idx < mask_ranges_.size(); ++range_idx) {
    MaskRange& range       = mask_ranges_[range_idx];
    SizeType const rows    = range.fragments.front()->num_rows();
    range.selected_indices = std::make_unique<rmm::device_uvector<SizeType>>(rows, stream, mr);
    join_common::launch_compact_merged_masks(device_pointers->data() + pointer_offset,
                                             range.fragments.size(),
                                             rows,
                                             range.offset,
                                             range.selected_indices->data(),
                                             counts.data() + range_idx,
                                             polarity_,
                                             stream);
    pointer_offset += range.fragments.size();
  }
  std::vector<SizeType> host_counts(mask_ranges_.size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_counts.data(),
                                      counts.data(),
                                      host_counts.size() * sizeof(SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  // All worker streams consume these indices only after call_once completes.
  stream.sync();
  for (std::size_t range_idx = 0; range_idx < mask_ranges_.size(); ++range_idx) {
    mask_ranges_[range_idx].selected_indices->resize(host_counts[range_idx], stream);
  }
}

OperatorState MergedMaskEmitOperator::execute(std::unique_ptr<Table> input,
                                              std::unique_ptr<Table>& output,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input == nullptr, "Merged mask emit does not accept input");
  // Reading replica masks can block on remote transfers. Do it on a worker, not while the
  // coordinator serializes pipeline construction. Cache failures because the input is consumable.
  std::call_once(prepare_masks_once_, [&] {
    try {
      prepare_mask_indices(stream, mr);
    } catch (...) {
      initialization_failure_ = std::current_exception();
    }
  });
  if (initialization_failure_) { std::rethrow_exception(initialization_failure_); }
  SizeType const num_chunks = static_cast<SizeType>(mask_ranges_.size());
  SizeType const output_idx = next_chunk_.fetch_add(1, std::memory_order_relaxed);
  if (output_idx >= num_chunks) {
    output.reset();
    return OperatorState::finished;
  }
  Table const* build_chunk = build_->build_chunk(mask_ranges_[output_idx].chunk_idx);
  MaskRange& range         = mask_ranges_[output_idx];
  range.selected_indices->set_stream(stream);
  output =
    compose_table_pos_list(build_chunk->view(build_->build_output_column_indices()),
                           PositionList::from_device_uvector(std::move(*range.selected_indices)),
                           stream,
                           mr);
  return output_idx + 1 < num_chunks ? OperatorState::has_more_output : OperatorState::finished;
}

}  // namespace dbcompiler::join_common
