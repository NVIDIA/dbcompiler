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

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

constexpr std::uintptr_t tma_bulk_alignment = 16;

std::shared_ptr<PositionList> copy_pos_list(
  std::shared_ptr<PositionList> const& pos_list,
  std::unordered_map<PositionList const*, std::shared_ptr<PositionList>>& copied_by_original,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  if (pos_list == nullptr) { return nullptr; }
  auto const it = copied_by_original.find(pos_list.get());
  if (it != copied_by_original.end()) { return it->second; }

  std::shared_ptr<PositionList> copied = pos_list->copy(stream, mr);
  copied_by_original.emplace(pos_list.get(), copied);
  return copied;
}

}  // namespace

Table::Table(SizeType num_rows, std::vector<std::unique_ptr<Column>> columns)
  : num_rows_(num_rows), columns_(std::move(columns))
{
  for (auto const& col : columns_) {
    DBCOMPILER_EXPECTS(col != nullptr, "Table columns must not be null");
    DBCOMPILER_EXPECTS(col->num_rows() == num_rows_,
                       "Table column row count must match the table row count");
  }
}

std::unique_ptr<rmm::device_uvector<void const*>> Table::column_device_ptrs(
  rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) const
{
  auto const num_cols    = num_columns();
  auto const num_entries = 4 * num_cols;
  std::vector<void const*> host_ptrs(num_entries);
  for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
    std::shared_ptr<PositionList> const& pos_list = column(col_idx)->pos_list();
    // This interleaved-pointer path carries no per-slot codec metadata, so it cannot describe a
    // compressed position list. Such columns must be consumed through ColumnLayout.
    DBCOMPILER_EXPECTS(pos_list == nullptr || !pos_list->is_compressed(),
                       "Table::column_device_ptrs: compressed position lists are not addressable "
                       "through the interleaved-pointer path; use column_layout",
                       NotImplementedError);
    host_ptrs[4 * col_idx]     = column(col_idx)->data();
    host_ptrs[4 * col_idx + 1] = column(col_idx)->varlen();
    host_ptrs[4 * col_idx + 2] = pos_list ? pos_list->indices() : nullptr;
    host_ptrs[4 * col_idx + 3] = column(col_idx)->validity();
  }
  return copy_to_device(host_ptrs, stream, mr);
}

std::unique_ptr<rmm::device_uvector<void*>> Table::mutable_column_device_ptrs(
  rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  auto const num_cols    = num_columns();
  auto const num_entries = 4 * num_cols;
  std::vector<void*> host_ptrs(num_entries);
  for (SizeType col_idx = 0; col_idx < num_cols; ++col_idx) {
    DBCOMPILER_EXPECTS(column(col_idx)->pos_list() == nullptr,
                       "mutable_column_device_ptrs: output columns must not carry a position list");
    host_ptrs[4 * col_idx]     = column(col_idx)->mutable_data();
    host_ptrs[4 * col_idx + 1] = column(col_idx)->mutable_varlen();
    host_ptrs[4 * col_idx + 2] = nullptr;
    host_ptrs[4 * col_idx + 3] = column(col_idx)->mutable_validity();
  }
  return copy_to_device(host_ptrs, stream, mr);
}

ColumnLayoutResult Table::column_layout(std::vector<SizeType> const& preload_columns,
                                        SizeType tile_rows,
                                        rmm::cuda_stream_view stream) const
{
  SizeType const num_cols = num_columns();
  DBCOMPILER_EXPECTS(num_cols <= static_cast<SizeType>(column_layout_max_columns),
                     "Table::column_layout: table exceeds column_layout_max_columns columns",
                     NotImplementedError);
  if (!preload_columns.empty()) {
    DBCOMPILER_EXPECTS(tile_rows > 0 && tile_rows % 128 == 0,
                       "Table::column_layout: tile_rows must be a positive multiple of 128 when "
                       "preloading columns");
  }

  ColumnLayoutResult result;
  ColumnLayout& cols = result.cols;

  auto buffer_metadata = [](Compression compression,
                            std::optional<CompressionMetadata> const& cached,
                            std::size_t elem_size) -> CompressionMetadata {
    if (compression == Compression::NONE) {
      return CompressionMetadata{.packed = {0, static_cast<unsigned int>(8 * elem_size)}};
    }
    DBCOMPILER_EXPECTS(
      cached.has_value(),
      "Table::column_layout: compressed buffer is missing its host CompressionMetadata");
    return *cached;
  };

  // staged[slot] marks a buffer to preload into the shared-memory tile.
  std::vector<bool> staged(static_cast<std::size_t>(4 * num_cols), false);
  for (SizeType const col : preload_columns) {
    DBCOMPILER_EXPECTS(col < num_cols, "Table::column_layout: preload column index out of range");
    Column const* table_column = column(col);
    DBCOMPILER_EXPECTS(!table_column->has_validity_mask(),
                       "Table::column_layout: preloading columns with a validity mask is not "
                       "supported",
                       NotImplementedError);
    std::shared_ptr<PositionList> const& pos_list = table_column->pos_list();
    if (pos_list != nullptr) {
      // When a position list is present, stage the position list (the fixed-width code array)
      // rather than the variable-width data buffer. This allows preloading dict-encoded columns
      // including STRING. RLE is not stageable: the tile holds a run payload the decode path can't
      // expand from shared memory.
      DBCOMPILER_EXPECTS(pos_list->compression() != Compression::RLE,
                         "Table::column_layout: preloading an RLE position list is not supported",
                         NotImplementedError);
      staged[4 * col + 2] = true;
    } else {
      // No position list: stage the data buffer directly. Must be fixed-width and not RLE (see
      // above).
      DBCOMPILER_EXPECTS(table_column->type().type_id() != DataType::STRING,
                         "Table::column_layout: preloading variable-length columns without a "
                         "position list is not supported",
                         NotImplementedError);
      DBCOMPILER_EXPECTS(table_column->data_compression() != Compression::RLE,
                         "Table::column_layout: preloading an RLE data column is not supported",
                         NotImplementedError);
      std::size_t const elem_size = fixed_element_size(table_column->type().type_id());
      DBCOMPILER_EXPECTS(
        elem_size > 0 && elem_size <= 8,
        "Table::column_layout: preloaded columns must be fixed-width and at most 8 bytes",
        NotImplementedError);
      staged[4 * col + 0] = true;
    }
    void const* staged_buffer = pos_list != nullptr ? pos_list->raw_data() : table_column->data();
    DBCOMPILER_EXPECTS(
      reinterpret_cast<std::uintptr_t>(staged_buffer) % tma_bulk_alignment == 0,
      "Table::column_layout: preloaded buffer must be 16-byte aligned for cp.async.bulk");
  }

  // Fill the descriptor per column: codec metadata + buffer bases (header stripped). Non-staged
  // columns keep the `column_layout_not_preloaded` sentinel.
  for (SizeType col = 0; col < num_cols; ++col) {
    Column const* table_column    = column(col);
    Compression const compression = table_column->data_compression();
    std::size_t const elem_size   = fixed_element_size(table_column->type().type_id());
    // Fixed-width data buffer. A compressed blob is payload only, so the pointer already addresses
    // the payload and the codec metadata comes from the host-cached metadata. Fill the metadata for
    // every codec (NONE / FOR-bitpack / RLE): the staging and non-staged FOR-bitpack global-decode
    // paths read `min_val`/`bit_width`, and the RLE semi-join probe reads `num_runs` from this slot
    // even though the RLE blob itself is never staged.
    cols.buffer_ptr[4 * col + 0] = table_column->data();
    cols.comp_metadata[4 * col + 0] =
      buffer_metadata(compression, table_column->data_compression_metadata(), elem_size);
    // Varlen buffer
    cols.buffer_ptr[4 * col + 1] = table_column->varlen();
    // Position list
    std::shared_ptr<PositionList> const& pos_list = table_column->pos_list();
    if (pos_list) {
      cols.buffer_ptr[4 * col + 2]    = pos_list->raw_data();
      cols.comp_metadata[4 * col + 2] = buffer_metadata(
        pos_list->compression(), pos_list->compression_metadata(), sizeof(SizeType));
    } else {
      cols.buffer_ptr[4 * col + 2] = nullptr;
    }
    // Validity mask
    cols.buffer_ptr[4 * col + 3] = table_column->validity();
    // Initialize the shared offsets for the column's buffers. Staged buffers are set to their
    // preloaded offsets below.
    for (SizeType slot_idx = 0; slot_idx < 4; ++slot_idx) {
      cols.shared_offset[4 * col + slot_idx] = column_layout_not_preloaded;
    }
  }

  // Reserve a 16B-aligned shared tile slice for each staged buffer: one tile's packed bytes padded
  // to cp.async.bulk's 16B granularity, plus 16B so word-sized loads stay inside the slice.
  unsigned int running_offset = 0;
  // Operators like join and filter produce multiple columns aliasing one position list. We want
  // to preload the position list only once instead of once per alias. The first slot preloads the
  // slice and later slots carry its offset tagged with `column_layout_alias_flag`, which tells
  // stage_tile to skip the copy.
  struct StagedSlice {
    unsigned int shared_offset;
    unsigned int bit_width;
  };
  std::unordered_map<void const*, StagedSlice> slice_by_staged_buffer;
  for (SizeType slot = 0; slot < 4 * num_cols; ++slot) {
    if (!staged[slot]) { continue; }
    unsigned int const bit_width    = cols.comp_metadata[slot].packed.bit_width;
    auto const [slice_it, inserted] = slice_by_staged_buffer.try_emplace(
      cols.buffer_ptr[slot], StagedSlice{running_offset, bit_width});
    DBCOMPILER_EXPECTS(slice_it->second.bit_width == bit_width,
                       "Table::column_layout: aliased staged buffers must agree on bit width");
    cols.shared_offset[slot] = inserted
                                 ? slice_it->second.shared_offset
                                 : (slice_it->second.shared_offset | column_layout_alias_flag);
    if (!inserted) { continue; }
    std::size_t const packed_bits  = static_cast<std::size_t>(tile_rows) * bit_width;
    std::size_t const packed_bytes = divide_round_up(packed_bits, std::size_t{8});
    std::size_t const reservation  = ((packed_bytes + 15) & ~std::size_t{15}) + 16;
    running_offset += static_cast<unsigned int>(reservation);
    result.tile_buffer_bytes += reservation;
  }

  return result;
}

std::unique_ptr<Table> Table::view() const
{
  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(columns_.size());
  for (auto const& col : columns_) {
    view_columns.push_back(col->view());
  }
  return std::make_unique<Table>(num_rows_, std::move(view_columns));
}

std::unique_ptr<Table> Table::view(std::vector<SizeType> const& projection) const
{
  DBCOMPILER_EXPECTS(!projection.empty(), "Table::view: projection must be non-empty");

  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(projection.size());
  for (SizeType const col_idx : projection) {
    DBCOMPILER_EXPECTS(col_idx < num_columns(), "Table::view: projection index out of range");
    view_columns.push_back(columns_[col_idx]->view());
  }
  return std::make_unique<Table>(num_rows_, std::move(view_columns));
}

std::unique_ptr<Table> Table::view(SizeType start_idx,
                                   SizeType end_idx,
                                   std::vector<SizeType> const& projection) const
{
  DBCOMPILER_EXPECTS(start_idx <= end_idx, "Table::view: start_idx must be <= end_idx");
  DBCOMPILER_EXPECTS(end_idx <= num_rows_, "Table::view: end_idx must be <= num_rows()");
  DBCOMPILER_EXPECTS(!projection.empty(), "Table::view: projection must be non-empty");

  for (SizeType const col_idx : projection) {
    DBCOMPILER_EXPECTS(col_idx < num_columns(), "Table::view: projection index out of range");
  }

  SizeType const slice_rows = end_idx - start_idx;
  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(projection.size());
  for (SizeType const col_idx : projection) {
    Column const* col = columns_[col_idx].get();

    // A compressed column's data buffer is a whole-column codec payload, not a dense array, so it
    // cannot be row-sliced; only whole-partition views are supported. The view carries the full
    // blob, its compression tag, and its host-side CompressionMetadata through unchanged.
    if (col->data_compression() != Compression::NONE) {
      DBCOMPILER_EXPECTS(start_idx == 0 && end_idx == num_rows_,
                         "Table::view: row-slicing a compressed column is not yet supported",
                         NotImplementedError);
      view_columns.push_back(col->view());
      continue;
    }

    if (auto const& pos_list = col->pos_list()) {
      if (pos_list->is_compressed()) {
        // TODO: Support row-slicing a compressed position list. In principle, this should be
        // possible as long as the start index lands on a byte-aligned boundary.
        DBCOMPILER_EXPECTS(start_idx == 0 && end_idx == num_rows_,
                           "Table::view: row-slicing a compressed position list is not supported",
                           NotImplementedError);
        view_columns.push_back(col->view());
        continue;
      }
      SizeType const* pos_list_data = slice_rows > 0 ? pos_list->indices() + start_idx : nullptr;
      view_columns.push_back(std::make_unique<Column>(
        col->type(),
        slice_rows,
        Buffer{col->data(), col->data_size(), col->data_memory_resource()},
        Buffer{col->validity(), col->validity_size(), col->validity_memory_resource()},
        Buffer{col->varlen(), col->varlen_size(), col->varlen_memory_resource()},
        PositionList::borrow(pos_list_data, slice_rows, pos_list->memory_resource())));
      continue;
    }

    std::size_t const elem_size = fixed_element_size(col->type().type_id());

    // Slice the fixed-width data buffer to the requested row range.
    Buffer data_view;
    if (slice_rows > 0) {
      std::byte const* data_base = static_cast<std::byte const*>(col->data()) +
                                   static_cast<std::size_t>(start_idx) * elem_size;
      data_view                  = Buffer{
        data_base, static_cast<std::size_t>(slice_rows) * elem_size, col->data_memory_resource()};
    }

    // Slice the validity mask to the same row range when one is materialized.
    Buffer validity_view;
    if (col->has_validity_mask() && slice_rows > 0) {
      std::byte const* validity_base = static_cast<std::byte const*>(col->validity()) + start_idx;
      validity_view = Buffer{validity_base, slice_rows, col->validity_memory_resource()};
    }

    // STRING long-form offsets are absolute into the source varlen buffer, so the slice
    // shares the full buffer unchanged. Non-string columns carry an empty varlen.
    Buffer varlen_view{col->varlen(), col->varlen_size(), col->varlen_memory_resource()};

    view_columns.push_back(std::make_unique<Column>(col->type(),
                                                    slice_rows,
                                                    std::move(data_view),
                                                    std::move(validity_view),
                                                    std::move(varlen_view)));
  }
  return std::make_unique<Table>(slice_rows, std::move(view_columns));
}

std::unique_ptr<Table> Table::copy(rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr) const
{
  std::vector<std::unique_ptr<Column>> copied_columns;
  copied_columns.reserve(columns_.size());
  std::unordered_map<PositionList const*, std::shared_ptr<PositionList>> copied_pos_lists;

  for (auto const& column : columns_) {
    // Construct the intermediate Buffer instances to be copied into `mr` below.
    // Each carries the resource of the buffer it borrows from only for consistency since
    // `Buffer::copy` allocates from `mr` regardless.
    Buffer data{column->data(),
                column->data_size(),
                column->data_memory_resource(),
                column->data_compression(),
                column->data_compression_metadata()};
    Buffer validity{
      column->validity(), column->validity_size(), column->validity_memory_resource()};
    Buffer varlen{column->varlen(), column->varlen_size(), column->varlen_memory_resource()};
    std::shared_ptr<PositionList> pos_list =
      copy_pos_list(column->pos_list(), copied_pos_lists, stream, mr);

    copied_columns.push_back(std::make_unique<Column>(column->type(),
                                                      column->num_rows(),
                                                      data.copy(stream, mr),
                                                      validity.copy(stream, mr),
                                                      varlen.copy(stream, mr),
                                                      std::move(pos_list)));
  }

  return std::make_unique<Table>(num_rows_, std::move(copied_columns));
}

}  // namespace dbcompiler
