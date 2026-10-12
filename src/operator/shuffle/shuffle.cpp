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

#include "partition_materialization.hpp"
#include "partition_metadata.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/shuffle.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/nvtx.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <utility>

namespace dbcompiler {

namespace {

constexpr SizeType split_alignment = 16;

void set_release_stream(Table& table, rmm::cuda_stream_view stream)
{
  for (SizeType column_idx = 0; column_idx < table.num_columns(); ++column_idx) {
    table.column(column_idx)->set_stream(stream);
  }
}

void release_consumed_chunk(std::unique_ptr<Table>& chunk,
                            rmm::cuda_stream_view stream,
                            std::span<SizeType const> borrowed_columns,
                            std::vector<std::unique_ptr<Column>>& retained_columns)
{
  std::vector<std::unique_ptr<Column>> columns = chunk->release();
  for (SizeType column_idx = 0; column_idx < columns.size(); ++column_idx) {
    if (std::find(borrowed_columns.begin(), borrowed_columns.end(), column_idx) !=
        borrowed_columns.end()) {
      retained_columns.push_back(std::move(columns[column_idx]));
      continue;
    }
    // Materialized outputs are independent. Release temporary input storage after pending reads.
    ColumnContents contents = columns[column_idx]->release();
    contents.data.order_release_after(stream);
    contents.varlen.order_release_after(stream);
    contents.validity.order_release_after(stream);
    if (contents.pos_list != nullptr) { contents.pos_list->order_release_after(stream); }
  }
  chunk.reset();
}

}  // namespace

HashPartitionCodeContainer::HashPartitionCodeContainer(NvvmSource row_hash_source)
  : preload_columns_{row_hash_source.preload_columns}
{
  add_link_unit(
    {},
    {std::move(row_hash_source)},
    {KernelObject{
      HASH_PARTITION_KERNEL_LTOIR_PATH, HASH_PARTITION_KERNEL_RELOC_PATH, "hash_partition_kernel"}},
    [this](LTOIRModule const& module) { resolve_kernel(module); });
}

void HashPartitionCodeContainer::resolve_kernel(LTOIRModule const& module)
{
  partition_kernel_       = module.get_kernel("hash_partition_kernel");
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(partition_kernel_));
}

CUfunction HashPartitionCodeContainer::partition_kernel() const { return partition_kernel_.get(); }

SizeType HashPartitionCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& HashPartitionCodeContainer::preload_columns() const
{ return preload_columns_; }

HashShuffleSinkOperator::HashShuffleSinkOperator(HashPartitionCodeContainer const* code,
                                                 SizeType tile_rows,
                                                 SizeType num_partitions,
                                                 SizeType num_instances,
                                                 std::unique_ptr<ExchangePublication> publication)
  : code_{code},
    tile_rows_{tile_rows},
    num_partitions_{num_partitions},
    num_instances_{num_instances},
    publication_{std::move(publication)}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "Hash shuffle requires compiled code");
  DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(tile_rows_),
                     "Hash shuffle tile rows must be a positive multiple of 128");
  DBCOMPILER_EXPECTS(num_partitions_ > 0, "Hash shuffle partition count must be positive");
  DBCOMPILER_EXPECTS(partition_metadata_fits(num_partitions_, hash_partition_batch_rows),
                     "Hash shuffle partition ID or shared-memory offset exceeds 16 bits",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(num_instances_ > 0, "Hash shuffle instance count must be positive");
  DBCOMPILER_EXPECTS(publication_ != nullptr, "Hash shuffle requires an exchange publication");
}

OperatorState HashShuffleSinkOperator::execute(std::unique_ptr<Table> input,
                                               std::unique_ptr<Table>& output,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "Hash shuffle requires an input table");
  set_release_stream(*input, stream);
  SizeType const num_rows      = input->num_rows();
  std::string const range_name = std::format("hash_shuffle rows={} columns={} partitions={}",
                                             num_rows,
                                             input->num_columns(),
                                             num_partitions_);
  ScopedRange range{range_name.c_str()};
  if (num_rows == 0) {
    output.reset();
    return OperatorState::finished;
  }
  ColumnLayoutResult layout = input->column_layout(code_->preload_columns(), tile_rows_, stream);
  rmm::device_uvector<SizeType> row_metadata(num_rows, stream, mr);
  SizeType const num_batches = divide_round_up(num_rows, hash_partition_batch_rows);
  rmm::device_uvector<BatchPartitionRange> batch_ranges(
    static_cast<std::size_t>(num_batches) * batch_partition_capacity(num_partitions_), stream, mr);
  rmm::device_uvector<SizeType> batch_partition_counts(num_batches, stream, mr);
  rmm::device_uvector<SizeType> partition_counts(num_partitions_, stream, mr);

  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(
    partition_counts.data(), 0, partition_counts.size() * sizeof(SizeType), stream.value()));
  std::size_t const dynamic_smem_bytes = layout.tile_buffer_bytes;
  DBCOMPILER_EXPECTS(
    dynamic_smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
    "Hash shuffle preload tile exceeds the per-block shared-memory limit");
  SizeType const grid_size =
    std::min(divide_round_up(num_rows, hash_partition_batch_rows), hash_partition_max_grid_size);
  SizeType num_rows_arg                 = num_rows;
  SizeType tile_rows_arg                = tile_rows_;
  SizeType partitions_arg               = num_partitions_;
  SizeType* row_metadata_ptr            = row_metadata.data();
  BatchPartitionRange* batch_ranges_ptr = batch_ranges.data();
  SizeType* batch_partition_counts_ptr  = batch_partition_counts.data();
  SizeType* partition_counts_ptr        = partition_counts.data();
  void* arguments[]                     = {&layout.cols,
                                           &num_rows_arg,
                                           &tile_rows_arg,
                                           &partitions_arg,
                                           &row_metadata_ptr,
                                           &batch_ranges_ptr,
                                           &batch_partition_counts_ptr,
                                           &partition_counts_ptr};
  DBCOMPILER_CU_TRY(cuLaunchKernel(code_->partition_kernel(),
                                   grid_size,
                                   1,
                                   1,
                                   hash_partition_block_size,
                                   1,
                                   1,
                                   static_cast<unsigned int>(dynamic_smem_bytes),
                                   stream.value(),
                                   arguments,
                                   nullptr));

  std::vector<std::unique_ptr<Table>> partitions =
    materialize_partitions(*input,
                           std::move(row_metadata),
                           std::move(batch_ranges),
                           std::move(batch_partition_counts),
                           std::move(partition_counts),
                           stream,
                           mr);
  for (SizeType partition = 0; partition < num_partitions_; ++partition) {
    if (partitions[partition] == nullptr) { continue; }
    publication_->append_to(partition % num_instances_, std::move(partitions[partition]));
  }
  output.reset();
  return OperatorState::finished;
}

void HashShuffleSinkOperator::finalize(rmm::cuda_stream_view, rmm::device_async_resource_ref)
{ publication_->finish(); }

SplitShuffleSinkOperator::SplitShuffleSinkOperator(SizeType num_instances,
                                                   std::unique_ptr<ExchangePublication> publication)
  : num_instances_{num_instances}, publication_{std::move(publication)}
{
  DBCOMPILER_EXPECTS(num_instances_ > 0, "Split shuffle instance count must be positive");
  DBCOMPILER_EXPECTS(publication_ != nullptr, "Split shuffle requires an exchange publication");
}

OperatorState SplitShuffleSinkOperator::execute(std::unique_ptr<Table> input,
                                                std::unique_ptr<Table>& output,
                                                rmm::cuda_stream_view,
                                                rmm::device_async_resource_ref)
{
  DBCOMPILER_EXPECTS(input != nullptr, "Split shuffle requires an input table");
  std::lock_guard lock{mutex_};
  chunks_.push_back(std::move(input));
  output.reset();
  return OperatorState::finished;
}

void SplitShuffleSinkOperator::finalize(rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<Table>> chunks;
  {
    std::lock_guard lock{mutex_};
    chunks = std::move(chunks_);
  }
  for (std::unique_ptr<Table>& chunk : chunks) {
    set_release_stream(*chunk, stream);
  }
  std::erase_if(chunks, [](auto const& chunk) { return chunk->num_rows() == 0; });

  // Replicated row ranges must be split identically despite producer thread scheduling.
  bool const has_row_ranges = std::any_of(chunks.begin(), chunks.end(), [](auto const& chunk) {
    return chunk->source_row_range.has_value();
  });
  if (has_row_ranges) {
    for (auto const& chunk : chunks) {
      DBCOMPILER_EXPECTS(chunk->source_row_range.has_value(),
                         "Split exchange cannot mix identified and unidentified row ranges");
    }
    std::sort(chunks.begin(), chunks.end(), [](auto const& lhs, auto const& rhs) {
      auto const& left  = *lhs->source_row_range;
      auto const& right = *rhs->source_row_range;
      return std::pair{left.chunk_id, left.offset} < std::pair{right.chunk_id, right.offset};
    });
  }

  std::size_t total_rows = 0;
  for (std::unique_ptr<Table> const& chunk : chunks) {
    total_rows += chunk->num_rows();
    DBCOMPILER_EXPECTS(total_rows <= std::numeric_limits<SizeType>::max(),
                       "Split shuffle producer row count exceeds SizeType");
  }

  SizeType chunk_idx    = 0;
  SizeType chunk_offset = 0;
  SizeType rows_sent    = 0;
  std::vector<SizeType> borrowed_columns;
  SizeType const rows  = static_cast<SizeType>(total_rows);
  SizeType const base  = rows / num_instances_;
  SizeType const extra = rows % num_instances_;
  for (SizeType receiver = 0; receiver < num_instances_; ++receiver) {
    // Cumulative targets prevent rounding errors from accumulating across receivers.
    SizeType const target_rows = (receiver + 1) * base + std::min(receiver + 1, extra);
    while (rows_sent < target_rows) {
      DBCOMPILER_EXPECTS(chunk_idx < chunks.size(),
                         "Split shuffle exhausted input before satisfying receiver quota");
      if (chunk_offset == 0) {
        Table const& chunk = *chunks[chunk_idx];
        for (SizeType column_idx = 0; column_idx < chunk.num_columns(); ++column_idx) {
          Column const& column = *chunk.column(column_idx);
          if (column.data_spec().is_plain() && column.pos_list() == nullptr &&
              reinterpret_cast<std::uintptr_t>(column.data()) % split_alignment == 0 &&
              reinterpret_cast<std::uintptr_t>(column.validity()) % split_alignment == 0) {
            borrowed_columns.push_back(column_idx);
          }
        }
        // Decide before preparation so decoded whole-stream temporaries can still be released.
        prepare_partition_input(*chunks[chunk_idx], stream, mr);
      }
      Table const& chunk = *chunks[chunk_idx];
      SizeType const requested_end =
        chunk_offset + std::min(target_rows - rows_sent, chunk.num_rows() - chunk_offset);
      // Align within each source buffer, not the concatenated producer input. Keep a short tail
      // intact. Sixteen rows also align byte-wide values and validity masks for borrowed views.
      SizeType const slice_end  = static_cast<SizeType>(std::min<std::size_t>(
        chunk.num_rows(), align_up(std::size_t{requested_end}, split_alignment)));
      SizeType const slice_rows = slice_end - chunk_offset;
      std::unique_ptr<Table> partition =
        make_split_partition(chunk, chunk_offset, slice_rows, stream, mr, borrowed_columns);
      if (chunk.source_row_range.has_value()) {
        partition->source_row_range = *chunk.source_row_range;
        partition->source_row_range->offset += chunk_offset;
      }
      publication_->append_to(receiver, std::move(partition));
      chunk_offset += slice_rows;
      rows_sent += slice_rows;
      if (chunk_offset == chunk.num_rows()) {
        release_consumed_chunk(chunks[chunk_idx], stream, borrowed_columns, retained_columns_);
        borrowed_columns.clear();
        ++chunk_idx;
        chunk_offset = 0;
      }
    }
  }

  chunks.clear();
  publication_->finish();
}

}  // namespace dbcompiler
