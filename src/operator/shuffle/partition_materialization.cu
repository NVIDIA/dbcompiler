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

#include <dbcompiler/error.hpp>
#include <dbcompiler/primitive/gather.cuh>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_scalar.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

std::size_t partition_column_width(Column const& source)
{
  std::size_t const width = fixed_element_size(source.type().type_id());
  DBCOMPILER_EXPECTS(width == 1 || width == 4 || width == 8,
                     "Buffered shuffle does not support this element width",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(width != 1 || source.data_spec().is_plain(),
                     "Buffered shuffle does not support encoded one-byte values",
                     NotImplementedError);
  return width;
}

Buffer partition_varlen_view(Column const& source)
{
  if (source.type().type_id() != DataType::STRING) { return {}; }
  return Buffer{source.varlen(),
                source.varlen_size(),
                source.varlen_memory_resource(),
                source.varlen_location()};
}

detail::EncodedValueReader<SizeType> partition_position_reader(Column const& source)
{
  if (source.pos_list() == nullptr) { return {nullptr, CodecKind::plain, {}}; }
  PositionList const& positions = *source.pos_list();
  return {positions.raw_data(), positions.spec().kind(), positions.metadata()};
}

template <typename Value>
__global__ void gather_range_kernel(detail::EncodedValueReader<Value> values,
                                    detail::EncodedValueReader<SizeType> positions,
                                    std::uint8_t const* source_validity,
                                    Value* output_values,
                                    std::uint8_t* output_validity,
                                    SizeType start,
                                    SizeType count)
{
  for (SizeType output_row = blockIdx.x * blockDim.x + threadIdx.x; output_row < count;
       output_row += blockDim.x * gridDim.x) {
    SizeType const logical_row  = start + output_row;
    SizeType const physical_row = positions.data != nullptr ? positions(logical_row) : logical_row;
    output_values[output_row]   = values(physical_row);
    if (output_validity != nullptr) { output_validity[output_row] = source_validity[physical_row]; }
  }
}

template <typename Value>
void launch_range_gather(Column const& source,
                         void* values,
                         void* validity,
                         SizeType start,
                         SizeType count,
                         cuda::stream_ref stream)
{
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(count, block_size);
  detail::EncodedValueReader<Value> const reader{
    source.data(), source.data_spec().kind(), source.data_metadata()};
  gather_range_kernel<Value><<<grid_size, block_size, 0, stream.get()>>>(
    reader,
    partition_position_reader(source),
    static_cast<std::uint8_t const*>(source.validity()),
    static_cast<Value*>(values),
    static_cast<std::uint8_t*>(validity),
    start,
    count);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

Buffer dense_validity_view(Column const& source, SizeType start, SizeType count)
{
  if (!source.has_validity_mask()) { return {}; }
  Buffer const validity{source.validity(),
                        source.validity_size(),
                        source.validity_memory_resource(),
                        source.validity_location()};
  return validity.slice(start, count);
}

std::unique_ptr<Column> extract_column_range(Column const& source,
                                             SizeType start,
                                             SizeType count,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr,
                                             bool borrow)
{
  std::size_t const width = partition_column_width(source);
  std::size_t const bytes = static_cast<std::size_t>(count) * width;
  bool const dense_plain  = source.data_spec().is_plain() && source.pos_list() == nullptr;
  DBCOMPILER_EXPECTS(!borrow || dense_plain, "Borrowed partition columns must be plain and dense");
  if (dense_plain) {
    Buffer validity = dense_validity_view(source, start, count);
    Buffer source_values =
      source.data_sequence().slot(0).buffer.slice(static_cast<std::size_t>(start) * width, bytes);
    if (borrow) {
      return std::make_unique<Column>(source.type(),
                                      count,
                                      std::move(source_values),
                                      std::move(validity),
                                      partition_varlen_view(source));
    }
    validity = validity.copy(stream, mr);
    if (source.type().type_id() != DataType::STRING) {
      return std::make_unique<Column>(
        source.type(), count, source_values.copy(stream, mr), std::move(validity));
    }

    // Compact directly from the source range. Scatter writes both words and characters, avoiding
    // a separate copy of the words and any explicit row-index array.
    rmm::device_scalar<unsigned long long> total_size =
      zeroed_device_scalar<unsigned long long>(stream, mr);
    rmm::device_uvector<unsigned long long> block_offsets = plan_compact_varlen(
      source_values.data(), nullptr, count, validity.data(), total_size.data(), stream, mr);
    std::size_t const varlen_bytes = static_cast<std::size_t>(total_size.value(stream));
    Buffer values{std::make_unique<rmm::device_buffer>(bytes, stream, mr)};
    Buffer varlen;
    if (varlen_bytes > 0) {
      varlen = Buffer{std::make_unique<rmm::device_buffer>(varlen_bytes, stream, mr)};
    }
    scatter_compact_varlen(source_values.data(),
                           nullptr,
                           values.mutable_data(),
                           count,
                           validity.data(),
                           source.varlen(),
                           varlen.mutable_data(),
                           /*varlen_base=*/0,
                           block_offsets,
                           stream);
    return std::make_unique<Column>(
      source.type(), count, std::move(values), std::move(validity), std::move(varlen));
  }

  Buffer values{std::make_unique<rmm::device_buffer>(bytes, stream, mr)};
  Buffer validity;
  if (source.has_validity_mask()) {
    validity = Buffer{std::make_unique<rmm::device_buffer>(count, stream, mr)};
  }
  if (width == 1) {
    launch_range_gather<std::uint8_t>(
      source, values.mutable_data(), validity.mutable_data(), start, count, stream);
  } else if (width == 4) {
    launch_range_gather<std::uint32_t>(
      source, values.mutable_data(), validity.mutable_data(), start, count, stream);
  } else {
    launch_range_gather<std::uint64_t>(
      source, values.mutable_data(), validity.mutable_data(), start, count, stream);
  }
  auto output = std::make_unique<Column>(
    source.type(), count, std::move(values), std::move(validity), partition_varlen_view(source));
  if (source.type().type_id() == DataType::STRING) { output->gather_varlen(stream, mr); }
  return output;
}

template <typename Value>
__global__ void copy_block_partitions(detail::EncodedValueReader<Value> values,
                                      detail::EncodedValueReader<SizeType> positions,
                                      std::uint8_t const* validity,
                                      void* const* output_values,
                                      void* const* output_validity,
                                      SizeType const* row_metadata,
                                      BatchPartitionRange const* batch_ranges,
                                      SizeType const* batch_partition_counts,
                                      SizeType partition_capacity,
                                      SizeType num_rows)
{
  extern __shared__ BatchPartitionRange shared_ranges[];
  __shared__ Value batch_values[hash_partition_batch_rows];
  __shared__ std::uint8_t batch_validity[hash_partition_batch_rows];
  __shared__ SizeType batch_metadata[hash_partition_batch_rows];
  SizeType const num_batches = divide_round_up(num_rows, hash_partition_batch_rows);
  for (SizeType batch_idx = blockIdx.x; batch_idx < num_batches; batch_idx += gridDim.x) {
    SizeType const batch_start      = batch_idx * hash_partition_batch_rows;
    SizeType const batch_rows       = min(hash_partition_batch_rows, num_rows - batch_start);
    SizeType const num_batch_ranges = batch_partition_counts[batch_idx];
    BatchPartitionRange const* const partitions =
      batch_ranges + static_cast<std::size_t>(batch_idx) * partition_capacity;
    for (SizeType partition_idx = threadIdx.x; partition_idx < num_batch_ranges;
         partition_idx += hash_partition_block_size) {
      shared_ranges[partition_idx] = partitions[partition_idx];
    }
    __syncthreads();

    // Dense inputs are read consecutively, independently of their destination partitions.
    for (SizeType local_row = threadIdx.x; local_row < batch_rows;
         local_row += hash_partition_block_size) {
      SizeType const logical_row = batch_start + local_row;
      SizeType const physical_row =
        positions.data != nullptr ? positions(logical_row) : logical_row;
      Value const value          = values(physical_row);
      SizeType const metadata    = row_metadata[logical_row];
      SizeType const shared_row  = unpack_shared_offset(metadata);
      batch_values[shared_row]   = value;
      batch_metadata[shared_row] = metadata;
      if (validity != nullptr) { batch_validity[shared_row] = validity[physical_row]; }
    }
    __syncthreads();

    // Reuse the packed routing from SMEM, deriving output rows from one start per partition. All
    // lanes participate even when high partition counts leave short runs in this batch.
    for (SizeType local_row = threadIdx.x; local_row < batch_rows;
         local_row += hash_partition_block_size) {
      SizeType const metadata  = batch_metadata[local_row];
      SizeType const partition = unpack_partition(metadata);
      // Run starts are sorted SMEM positions. Find the range containing this row without mapping
      // global partition IDs to a second set of partition numbers.
      SizeType range_idx = 0;
      SizeType upper     = num_batch_ranges;
      while (range_idx + 1 < upper) {
        SizeType const middle = range_idx + (upper - range_idx) / 2;
        if (shared_ranges[middle].shared_start <= local_row) {
          range_idx = middle;
        } else {
          upper = middle;
        }
      }
      BatchPartitionRange const range = shared_ranges[range_idx];
      SizeType const output_row       = range.output_start + local_row - range.shared_start;
      static_cast<Value*>(output_values[partition])[output_row] = batch_values[local_row];
      if (validity != nullptr) {
        static_cast<std::uint8_t*>(output_validity[partition])[output_row] =
          batch_validity[local_row];
      }
    }
    __syncthreads();
  }
}

template <typename Value>
void scatter_column(Column const& input,
                    void* const* output_values,
                    void* const* output_validity,
                    SizeType const* row_metadata,
                    BatchPartitionRange const* batch_ranges,
                    SizeType const* batch_partition_counts,
                    SizeType partition_capacity,
                    cuda::stream_ref stream)
{
  detail::EncodedValueReader<Value> const values{
    input.data(), input.data_spec().kind(), input.data_metadata()};
  detail::EncodedValueReader<SizeType> const positions = partition_position_reader(input);
  SizeType const grid_size = std::min(divide_round_up(input.num_rows(), hash_partition_batch_rows),
                                      hash_partition_max_grid_size);
  std::size_t const shared_bytes = partition_capacity * sizeof(BatchPartitionRange);
  copy_block_partitions<Value>
    <<<grid_size, hash_partition_block_size, shared_bytes, stream.get()>>>(
      values,
      positions,
      static_cast<std::uint8_t const*>(input.validity()),
      output_values,
      output_validity,
      row_metadata,
      batch_ranges,
      batch_partition_counts,
      partition_capacity,
      input.num_rows());
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

void scatter_columns(Table const& input,
                     void* const* output_pointers,
                     std::size_t pointer_stride,
                     SizeType num_partitions,
                     SizeType const* row_metadata,
                     BatchPartitionRange const* batch_ranges,
                     SizeType const* batch_partition_counts,
                     cuda::stream_ref stream)
{
  SizeType const partition_capacity = batch_partition_capacity(num_partitions);
  for (SizeType column_idx = 0; column_idx < input.num_columns(); ++column_idx) {
    Column const& source    = *input.column(column_idx);
    void* const* values     = output_pointers + column_idx * pointer_stride;
    void* const* validity   = values + num_partitions;
    std::size_t const width = fixed_element_size(source.type().type_id());
    if (width == 1) {
      scatter_column<std::uint8_t>(source,
                                   values,
                                   validity,
                                   row_metadata,
                                   batch_ranges,
                                   batch_partition_counts,
                                   partition_capacity,
                                   stream);
    } else if (width == 4) {
      scatter_column<std::uint32_t>(source,
                                    values,
                                    validity,
                                    row_metadata,
                                    batch_ranges,
                                    batch_partition_counts,
                                    partition_capacity,
                                    stream);
    } else {
      scatter_column<std::uint64_t>(source,
                                    values,
                                    validity,
                                    row_metadata,
                                    batch_ranges,
                                    batch_partition_counts,
                                    partition_capacity,
                                    stream);
    }
  }
}

}  // namespace

void prepare_partition_input(Table& input,
                             cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr)
{
  std::unordered_map<void const*, std::shared_ptr<PositionList>> decoded_indices;
  for (SizeType column_idx = 0; column_idx < input.num_columns(); ++column_idx) {
    Column* column                               = input.column(column_idx);
    std::shared_ptr<PositionList> const existing = column->pos_list();
    bool const rle_values                        = column->data_spec().kind() == CodecKind::rle;
    if (existing != nullptr && existing->is_compressed() &&
        (existing->spec().access_class() > AccessClass::random || rle_values)) {
      // Independent descriptors preserve the encoding seen by other users of these indices.
      auto [entry, inserted] = decoded_indices.try_emplace(existing->raw_data());
      if (inserted) {
        entry->second = existing->view();
        entry->second->decode_indices(stream, mr);
      }
      existing->order_release_after(stream);
      column->reindex(entry->second);
    }

    // Resolve sequential values and RLE once, preserving random-access compression and layout.
    RowLayout const layout = existing != nullptr ? RowLayout::positioned : RowLayout::dense;
    column->materialize(stream, mr, {AccessClass::random, layout});
    DBCOMPILER_EXPECTS(column->data_spec().num_nodes() == 1,
                       "Shuffle partitioning requires a prepared value leaf",
                       NotImplementedError);
  }
}

std::vector<std::unique_ptr<Table>> materialize_partitions(
  Table& input,
  rmm::device_uvector<SizeType> row_metadata,
  rmm::device_uvector<BatchPartitionRange> batch_ranges,
  rmm::device_uvector<SizeType> batch_partition_counts,
  rmm::device_uvector<SizeType> partition_counts,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  SizeType const num_partitions = static_cast<SizeType>(partition_counts.size());
  DBCOMPILER_EXPECTS(num_partitions > 0, "Partition count must be positive");
  DBCOMPILER_EXPECTS(partition_metadata_fits(num_partitions, hash_partition_batch_rows),
                     "Partition ID or shared-memory offset exceeds 16 bits",
                     NotImplementedError);
  SizeType const num_rows       = input.num_rows();
  std::size_t const num_batches = divide_round_up(num_rows, hash_partition_batch_rows);
  DBCOMPILER_EXPECTS(row_metadata.size() == num_rows,
                     "Packed partition metadata must cover the input rows");
  DBCOMPILER_EXPECTS(
    batch_partition_counts.size() == num_batches &&
      batch_ranges.size() == num_batches * batch_partition_capacity(num_partitions),
    "Partition ranges must cover the input batches");
  std::vector<std::unique_ptr<Table>> output(num_partitions);
  if (num_rows == 0) { return output; }

  std::vector<SizeType> counts(num_partitions);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(counts.data(),
                                      partition_counts.data(),
                                      counts.size() * sizeof(SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
  stream.sync();

  prepare_partition_input(input, stream, mr);

  // Each nonempty partition owns its allocations, so publication does not retain the input.
  std::size_t const pointer_stride = static_cast<std::size_t>(num_partitions) * 2;
  std::vector<void*> host_pointers(pointer_stride * input.num_columns(), nullptr);
  for (SizeType partition = 0; partition < num_partitions; ++partition) {
    SizeType const count = counts[partition];
    if (count == 0) { continue; }
    std::vector<std::unique_ptr<Column>> columns;
    columns.reserve(input.num_columns());
    for (SizeType column_idx = 0; column_idx < input.num_columns(); ++column_idx) {
      Column const* source    = input.column(column_idx);
      std::size_t const width = partition_column_width(*source);
      auto storage =
        std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(count) * width, stream, mr);
      Buffer validity;
      if (source->has_validity_mask()) {
        validity = Buffer{std::make_unique<rmm::device_buffer>(count, stream, mr)};
      }
      std::unique_ptr<Column> column   = std::make_unique<Column>(source->type(),
                                                                  count,
                                                                  Buffer{std::move(storage)},
                                                                  std::move(validity),
                                                                  partition_varlen_view(*source));
      std::size_t const pointer_offset = column_idx * pointer_stride;
      host_pointers[pointer_offset + partition]                  = column->mutable_data();
      host_pointers[pointer_offset + num_partitions + partition] = column->mutable_validity();
      columns.push_back(std::move(column));
    }
    output[partition] = std::make_unique<Table>(count, std::move(columns));
  }

  rmm::device_uvector<void*> device_pointers(host_pointers.size(), stream, mr);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(device_pointers.data(),
                                      host_pointers.data(),
                                      host_pointers.size() * sizeof(void*),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
  scatter_columns(input,
                  device_pointers.data(),
                  pointer_stride,
                  num_partitions,
                  row_metadata.data(),
                  batch_ranges.data(),
                  batch_partition_counts.data(),
                  stream);
  for (std::unique_ptr<Table> const& partition : output) {
    if (partition == nullptr) { continue; }
    for (SizeType column_idx = 0; column_idx < partition->num_columns(); ++column_idx) {
      Column* column = partition->column(column_idx);
      if (column->type().type_id() == DataType::STRING) { column->gather_varlen(stream, mr); }
    }
  }
  // Keep the host pointer array alive until its upload and all output writes have completed.
  stream.sync();
  return output;
}

std::unique_ptr<Table> make_split_partition(Table const& input,
                                            SizeType start,
                                            SizeType count,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr,
                                            std::span<SizeType const> borrowed_columns)
{
  DBCOMPILER_EXPECTS(start <= input.num_rows() && count > 0 && count <= input.num_rows() - start,
                     "Partition range must be a nonempty input row range");
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(input.num_columns());
  for (SizeType column_idx = 0; column_idx < input.num_columns(); ++column_idx) {
    bool const borrow = std::find(borrowed_columns.begin(), borrowed_columns.end(), column_idx) !=
                        borrowed_columns.end();
    columns.push_back(
      extract_column_range(*input.column(column_idx), start, count, stream, mr, borrow));
  }
  return std::make_unique<Table>(count, std::move(columns));
}

}  // namespace dbcompiler
