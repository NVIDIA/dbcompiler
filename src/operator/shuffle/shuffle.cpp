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

#include "row_indices.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/shuffle.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

namespace dbcompiler {

namespace {

constexpr SizeType hash_partition_block_size    = 128;
constexpr SizeType hash_partition_max_grid_size = 80000;

void set_release_stream(Table& table, rmm::cuda_stream_view stream)
{
  for (SizeType column_idx = 0; column_idx < table.num_columns(); ++column_idx) {
    table.column(column_idx)->set_stream(stream);
  }
}

std::unique_ptr<Table> materialize_selection(Table const& input,
                                             std::shared_ptr<PositionList> indices,
                                             rmm::cuda_stream_view stream,
                                             rmm::device_async_resource_ref mr)
{
  std::unique_ptr<Table> output = compose_table_pos_list(input.view(), indices, stream, mr);
  for (SizeType column_idx = 0; column_idx < output->num_columns(); ++column_idx) {
    Column* column = output->column(column_idx);
    if (column->type().type_id() == DataType::STRING) {
      column->gather_varlen(stream, mr);
    } else {
      column->materialize(stream, mr, {AccessClass::plain, RowLayout::dense});
    }
  }
  return output;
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
  kernel_                 = module.get_kernel("hash_partition_kernel");
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(kernel_));
}

CUfunction HashPartitionCodeContainer::kernel() const { return kernel_.get(); }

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
  SizeType const num_rows   = input->num_rows();
  ColumnLayoutResult layout = input->column_layout(code_->preload_columns(), tile_rows_, stream);
  rmm::device_uvector<SizeType> partition_ids(num_rows, stream, mr);
  rmm::device_uvector<SizeType> row_indices(num_rows, stream, mr);

  if (num_rows > 0) {
    std::size_t const dynamic_smem_bytes = layout.tile_buffer_bytes;
    DBCOMPILER_EXPECTS(
      dynamic_smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
      "Hash shuffle preload tile exceeds the per-block shared-memory limit");
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, tile_rows_), hash_partition_max_grid_size);
    SizeType num_rows_arg       = num_rows;
    SizeType tile_rows_arg      = tile_rows_;
    SizeType partitions_arg     = num_partitions_;
    SizeType* partition_ids_ptr = partition_ids.data();
    SizeType* row_indices_ptr   = row_indices.data();
    void* arguments[]           = {&layout.cols,
                                   &num_rows_arg,
                                   &tile_rows_arg,
                                   &partitions_arg,
                                   &partition_ids_ptr,
                                   &row_indices_ptr};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->kernel(),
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
  }

  PartitionedRowIndices partitioned = stable_partition_row_indices(
    std::move(partition_ids), std::move(row_indices), num_partitions_, stream, mr);
  for (SizeType partition = 0; partition < num_partitions_; ++partition) {
    SizeType const begin = partitioned.offsets[partition];
    SizeType const end   = partitioned.offsets[partition + 1];
    if (begin == end) { continue; }
    std::shared_ptr<PositionList> positions =
      PositionList::borrow(partitioned.row_indices.data() + begin, end - begin, mr);
    publication_->append_to(partition % num_instances_,
                            materialize_selection(*input, std::move(positions), stream, mr));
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

  std::size_t total_rows = 0;
  for (std::unique_ptr<Table> const& chunk : chunks) {
    total_rows += chunk->num_rows();
    DBCOMPILER_EXPECTS(total_rows <= std::numeric_limits<SizeType>::max(),
                       "Split shuffle producer row count exceeds SizeType");
  }

  SizeType chunk_idx    = 0;
  SizeType chunk_offset = 0;
  SizeType const rows   = static_cast<SizeType>(total_rows);
  SizeType const base   = rows / num_instances_;
  SizeType const extra  = rows % num_instances_;
  for (SizeType receiver = 0; receiver < num_instances_; ++receiver) {
    SizeType remaining = base + (receiver < extra ? 1 : 0);
    while (remaining > 0) {
      while (chunk_idx < chunks.size() && chunk_offset == chunks[chunk_idx]->num_rows()) {
        ++chunk_idx;
        chunk_offset = 0;
      }
      DBCOMPILER_EXPECTS(chunk_idx < chunks.size(),
                         "Split shuffle exhausted input before satisfying receiver quota");
      Table const& chunk        = *chunks[chunk_idx];
      SizeType const slice_rows = std::min(remaining, chunk.num_rows() - chunk_offset);
      rmm::device_uvector<SizeType> indices =
        make_contiguous_row_indices(chunk_offset, slice_rows, stream, mr);
      publication_->append_to(
        receiver,
        materialize_selection(
          chunk, PositionList::from_device_uvector(std::move(indices)), stream, mr));
      chunk_offset += slice_rows;
      remaining -= slice_rows;
    }
  }

  chunks.clear();
  publication_->finish();
}

}  // namespace dbcompiler
