/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>
#include <dbcompiler/utilities/nvtx.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

constexpr std::uintptr_t tma_bulk_alignment = 16;

std::shared_ptr<PositionList> copy_pos_list(
  std::shared_ptr<PositionList> const& pos_list,
  std::unordered_map<PositionList const*, std::shared_ptr<PositionList>>& copied_by_original,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (pos_list == nullptr) { return nullptr; }
  auto const it = copied_by_original.find(pos_list.get());
  if (it != copied_by_original.end()) { return it->second; }

  std::shared_ptr<PositionList> copied = pos_list->copy(stream, mr);
  try {
    copied_by_original.emplace(pos_list.get(), copied);
    return copied;
  } catch (...) {
    // Keep the completed copy alive while draining if insertion allocates and fails.
    try {
      stream.sync();
    } catch (...) {
    }
    throw;
  }
}

/// The position-list views made for one table view, keyed by the source list.
using PositionListViews = std::unordered_map<PositionList const*, std::shared_ptr<PositionList>>;

/**
 * @brief Views a whole column, giving the table view its own descriptor for the position list.
 *
 * Each source list is viewed once per table view, so columns that shared the list keep sharing one
 * descriptor and a single decode serves them all.
 */
std::unique_ptr<Column> view_column(Column const& column, PositionListViews& pos_list_views)
{
  std::unique_ptr<Column> view = column.view();
  if (std::shared_ptr<PositionList> const& pos_list = column.pos_list()) {
    std::shared_ptr<PositionList>& pos_list_view = pos_list_views[pos_list.get()];
    if (pos_list_view == nullptr) { pos_list_view = pos_list->view(); }
    view->reindex(pos_list_view);
  }
  return view;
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

std::unique_ptr<rmm::device_uvector<void*>> Table::mutable_column_layout(
  cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  // Throws when the assignment does not fit `column_layout_max_slots`.
  SlotMap const slot_map = this->slot_map();

  std::vector<void*> buffers(slot_map.num_slots, nullptr);
  for (SizeType col_idx = 0; col_idx < num_columns(); ++col_idx) {
    Column* table_column = column(col_idx);
    DBCOMPILER_EXPECTS(table_column->pos_list() == nullptr,
                       "Table::mutable_column_layout: output columns must not carry a position "
                       "list");
    DBCOMPILER_EXPECTS(!table_column->is_data_compressed(),
                       "Table::mutable_column_layout: writing a compressed column is not supported",
                       NotImplementedError);

    ColumnSlots const& slots = slot_map.columns[col_idx];
    // An uncompressed value is a single codec-tree node, so it occupies exactly the one slot the
    // writers address. Anything wider would mean the assertion above missed an encoded buffer.
    DBCOMPILER_EXPECTS(slots.num_data_slots == 1,
                       "Table::mutable_column_layout: an output column's value must occupy one "
                       "slot");
    buffers[slots.data] = table_column->mutable_data();
    // A STRING column's varlen bytes and a nullable column's mask own slots from the moment the
    // schema says so. Either may still be null here: the groupby extracts fill varlen in a later
    // pass, and a nullable column need not have materialized a mask.
    if (slots.varlen != no_slot) { buffers[slots.varlen] = table_column->mutable_varlen(); }
    if (slots.validity != no_slot) { buffers[slots.validity] = table_column->mutable_validity(); }
  }
  return copy_to_device(buffers, stream, mr);
}

std::vector<ColumnDescriptor> Table::column_descriptors() const
{
  std::vector<ColumnDescriptor> descriptors;
  descriptors.reserve(columns_.size());
  for (std::unique_ptr<Column> const& table_column : columns_) {
    std::shared_ptr<PositionList> const& pos_list = table_column->pos_list();
    // The descriptor and the column now name the encoding with the same object: a chunk's actual
    // shape is what code generation sees, with nothing in between to translate or lose.
    descriptors.push_back(
      ColumnDescriptor{.type          = table_column->type(),
                       .has_pos_list  = pos_list != nullptr,
                       .value_spec    = table_column->data_sequence().spec_ptr(),
                       .pos_list_spec = pos_list ? pos_list->sequence().spec_ptr() : plain_spec()});
  }
  return descriptors;
}

SlotMap Table::slot_map() const { return make_slot_map(column_descriptors()); }

ColumnLayoutResult Table::column_layout(std::vector<SizeType> const& preload_columns,
                                        SizeType tile_rows,
                                        cuda::stream_ref stream) const
{
  SizeType const num_cols = num_columns();
  // Throws when the assignment does not fit `column_layout_max_slots`.
  SlotMap const slot_map = this->slot_map();
  if (!preload_columns.empty()) {
    DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(tile_rows),
                       "Table::column_layout: tile_rows must be a positive multiple of 128 when "
                       "preloading columns");
  }

  ColumnLayoutResult result;
  ColumnLayout& cols = result.cols;

  // A slot's metadata is the codec's own, except for an unencoded stream: there the element width
  // is not a property of the encoding at all, and the staging path reads it from here, so the
  // layout is what supplies it.
  auto slot_metadata = [](CodecSpec const& spec,
                          CompressionMetadata const& node_metadata,
                          std::size_t elem_size) -> CompressionMetadata {
    if (spec.is_plain()) {
      return CompressionMetadata{.packed = {0, static_cast<unsigned int>(8 * elem_size)}};
    }
    return node_metadata;
  };

  // staged[slot] marks a buffer to preload into the shared-memory tile.
  std::vector<ColumnDescriptor> const descriptors = column_descriptors();
  std::vector<bool> staged(static_cast<std::size_t>(slot_map.num_slots), false);
  for (SizeType const col : preload_columns) {
    DBCOMPILER_EXPECTS(col < num_cols, "Table::column_layout: preload column index out of range");
    Column const* table_column = column(col);
    DBCOMPILER_EXPECTS(!table_column->has_validity_mask(),
                       "Table::column_layout: preloading columns with a validity mask is not "
                       "supported",
                       NotImplementedError);
    std::string const unstageable = unstageable_reason(descriptors[col]);
    DBCOMPILER_EXPECTS(unstageable.empty(),
                       "Table::column_layout: cannot preload column " + std::to_string(col) +
                         ", which has " + unstageable,
                       NotImplementedError);
    std::shared_ptr<PositionList> const& pos_list = table_column->pos_list();
    staged[pos_list != nullptr ? slot_map.columns[col].pos_list : slot_map.columns[col].data] =
      true;
    void const* staged_buffer = pos_list != nullptr ? pos_list->raw_data() : table_column->data();
    DBCOMPILER_EXPECTS(
      reinterpret_cast<std::uintptr_t>(staged_buffer) % tma_bulk_alignment == 0,
      "Table::column_layout: preloaded buffer must be 16-byte aligned for cp.async.bulk");
  }

  // Every slot in use starts not preloaded; staged buffers take their offsets below.
  cols.num_slots = slot_map.num_slots;
  for (unsigned int slot = 0; slot < cols.num_slots; ++slot) {
    cols.shared_offset[slot] = column_layout_not_preloaded;
  }

  // Fill each column's slots: codec metadata + buffer bases (header stripped). A column only has
  // the slots its shape calls for, so an absent buffer contributes no slot rather than a null one.
  for (SizeType col = 0; col < num_cols; ++col) {
    Column const* table_column  = column(col);
    ColumnSlots const& slots    = slot_map.columns[col];
    std::size_t const elem_size = fixed_element_size(table_column->type().type_id());
    // The value stream, one slot per codec-tree node in the spec's pre-order, which is the order
    // generated code and the run-oriented kernels address them in. A payload is bytes only, so the
    // pointer already addresses it and the parameters come from the node's own metadata: the
    // staging and global FOR-bitpack decode paths read `min_val`/`bit_width`, and the RLE semi-join
    // probe reads `num_runs` from the interior node, whose buffer is null.
    EncodedSequence const& values = table_column->data_sequence();
    for (unsigned int offset = 0; offset < values.num_slots(); ++offset) {
      Buffer const& buffer                 = values.slot(offset).buffer;
      cols.buffer_ptr[slots.data + offset] = buffer.data();
      if (buffer.location().kind() == MemoryLocation::Kind::remote_device) {
        nvtx3::mark_in<DBCompilerDomain>(
          "Kernel layout uses VMM input",
          nvtx3::payload{reinterpret_cast<std::uintptr_t>(buffer.data())});
      }
      cols.comp_metadata[slots.data + offset] = values.slot(offset).metadata;
    }
    // Only an unencoded root needs a width synthesized for it; every other node's metadata is what
    // its own codec put there, which the loop above already copied.
    cols.comp_metadata[slots.data] =
      slot_metadata(values.spec(), values.slot(0).metadata, elem_size);
    // Varlen buffer
    if (slots.varlen != no_slot) {
      void const* pointer = table_column->varlen();
      cols.buffer_ptr[slots.varlen] = pointer;
      if (pointer != nullptr &&
          table_column->varlen_location().kind() == MemoryLocation::Kind::remote_device) {
        nvtx3::mark_in<DBCompilerDomain>(
          "Kernel layout uses VMM string characters", nvtx3::payload{reinterpret_cast<std::uintptr_t>(pointer)});
      }
    }
    // Position list
    std::shared_ptr<PositionList> const& pos_list = table_column->pos_list();
    if (pos_list) {
      cols.buffer_ptr[slots.pos_list] = pos_list->raw_data();
      if (pos_list->location().kind() == MemoryLocation::Kind::remote_device) {
        nvtx3::mark_in<DBCompilerDomain>(
          "Kernel layout uses VMM position list",
          nvtx3::payload{reinterpret_cast<std::uintptr_t>(pos_list->raw_data())});
      }
      cols.comp_metadata[slots.pos_list] =
        slot_metadata(pos_list->spec(), pos_list->metadata(), sizeof(SizeType));
    }
    // Validity mask. The slot follows schema nullability, so a mask on a non-nullable column would
    // have nowhere to go: fail loudly rather than silently dropping it.
    DBCOMPILER_EXPECTS(!table_column->has_validity_mask() || slots.validity != no_slot,
                       "Table::column_layout: a validity mask on a column whose type is not "
                       "nullable has no layout slot");
    if (slots.validity != no_slot) {
      void const* pointer = table_column->validity();
      cols.buffer_ptr[slots.validity] = pointer;
      if (pointer != nullptr &&
          table_column->validity_location().kind() == MemoryLocation::Kind::remote_device) {
        nvtx3::mark_in<DBCompilerDomain>(
          "Kernel layout uses VMM validity mask", nvtx3::payload{reinterpret_cast<std::uintptr_t>(pointer)});
      }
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
  for (unsigned int slot = 0; slot < slot_map.num_slots; ++slot) {
    if (!staged[slot]) { continue; }
    unsigned int const bit_width    = cols.comp_metadata[slot].packed.bit_width;
    auto const [slice_it, inserted] = slice_by_staged_buffer.try_emplace(
      cols.buffer_ptr[slot], StagedSlice{running_offset, bit_width});
    bool const is_alias = !inserted && cols.buffer_ptr[slot] != nullptr;
    DBCOMPILER_EXPECTS(!is_alias || (slice_it->second.bit_width == bit_width),
                       "Table::column_layout: aliased staged buffers must agree on their layout");
    cols.shared_offset[slot] =
      is_alias ? (slice_it->second.shared_offset | column_layout_alias_flag) : running_offset;
    if (is_alias) { continue; }
    std::size_t reservation = 0;

    std::size_t const packed_bits  = static_cast<std::size_t>(tile_rows) * bit_width;
    std::size_t const packed_bytes = divide_round_up(packed_bits, std::size_t{8});
    reservation                    = ((packed_bytes + 15) & ~std::size_t{15}) + 16;

    running_offset += static_cast<unsigned int>(reservation);
    result.tile_buffer_bytes += reservation;
  }

  return result;
}

std::unique_ptr<Table> Table::view() const
{
  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(columns_.size());
  PositionListViews pos_list_views;
  for (auto const& col : columns_) {
    view_columns.push_back(view_column(*col, pos_list_views));
  }
  return std::make_unique<Table>(num_rows_, std::move(view_columns));
}

std::unique_ptr<Table> Table::view(std::vector<SizeType> const& projection) const
{
  DBCOMPILER_EXPECTS(!projection.empty(), "Table::view: projection must be non-empty");

  std::vector<std::unique_ptr<Column>> view_columns;
  view_columns.reserve(projection.size());
  PositionListViews pos_list_views;
  for (SizeType const col_idx : projection) {
    DBCOMPILER_EXPECTS(col_idx < num_columns(), "Table::view: projection index out of range");
    view_columns.push_back(view_column(*columns_[col_idx], pos_list_views));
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
  PositionListViews pos_list_views;
  for (SizeType const col_idx : projection) {
    Column const* col = columns_[col_idx].get();

    // A compressed column's data buffer is a whole-column codec payload, not a dense array, so it
    // cannot be row-sliced; only whole-partition views are supported. The view carries the full
    // blob, its compression tag, and its host-side CompressionMetadata through unchanged.
    if (col->is_data_compressed()) {
      DBCOMPILER_EXPECTS(start_idx == 0 && end_idx == num_rows_,
                         "Table::view: row-slicing a compressed column is not yet supported",
                         NotImplementedError);
      view_columns.push_back(view_column(*col, pos_list_views));
      continue;
    }

    if (auto const& pos_list = col->pos_list()) {
      if (pos_list->is_compressed()) {
        // TODO: Support row-slicing a compressed position list. In principle, this should be
        // possible as long as the start index lands on a byte-aligned boundary.
        DBCOMPILER_EXPECTS(start_idx == 0 && end_idx == num_rows_,
                           "Table::view: row-slicing a compressed position list is not supported",
                           NotImplementedError);
        view_columns.push_back(view_column(*col, pos_list_views));
        continue;
      }
      SizeType const* pos_list_data = slice_rows > 0 ? pos_list->indices() + start_idx : nullptr;
      view_columns.push_back(std::make_unique<Column>(
        col->type(),
        slice_rows,
        Buffer{col->data(), col->data_size(), col->data_memory_resource(), col->data_location()},
        Buffer{col->validity(),
               col->validity_size(),
               col->validity_memory_resource(),
               col->validity_location()},
        Buffer{
          col->varlen(), col->varlen_size(), col->varlen_memory_resource(), col->varlen_location()},
        PositionList::borrow(
          pos_list_data, slice_rows, pos_list->memory_resource(), pos_list->location())));
      continue;
    }

    std::size_t const elem_size = fixed_element_size(col->type().type_id());

    // Slice the fixed-width data buffer to the requested row range.
    Buffer data_view;
    if (slice_rows > 0) {
      data_view =
        col->data_sequence().slot(0).buffer.slice(static_cast<std::size_t>(start_idx) * elem_size,
                                                  static_cast<std::size_t>(slice_rows) * elem_size);
    }

    // Slice the validity mask to the same row range when one is materialized.
    Buffer validity_view;
    if (col->has_validity_mask() && slice_rows > 0) {
      std::byte const* validity_base = static_cast<std::byte const*>(col->validity()) + start_idx;
      validity_view                  = Buffer{
        validity_base, slice_rows, col->validity_memory_resource(), col->validity_location()};
    }

    // STRING long-form offsets are absolute into the source varlen buffer, so the slice
    // shares the full buffer unchanged. Non-string columns carry an empty varlen.
    Buffer varlen_view{
      col->varlen(), col->varlen_size(), col->varlen_memory_resource(), col->varlen_location()};

    view_columns.push_back(std::make_unique<Column>(col->type(),
                                                    slice_rows,
                                                    std::move(data_view),
                                                    std::move(validity_view),
                                                    std::move(varlen_view)));
  }
  return std::make_unique<Table>(slice_rows, std::move(view_columns));
}

std::unique_ptr<Table> Table::copy(cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr,
                                   bool copy_only_referenced_chars) const
{
  std::vector<std::unique_ptr<Column>> copied_columns;
  copied_columns.reserve(columns_.size());
  std::unordered_map<PositionList const*, std::shared_ptr<PositionList>> copied_pos_lists;
  try {
    for (auto const& column : columns_) {
      Buffer validity{column->validity(),
                      column->validity_size(),
                      column->validity_memory_resource(),
                      column->validity_location()};
      Buffer varlen{column->varlen(),
                    column->varlen_size(),
                    column->varlen_memory_resource(),
                    column->varlen_location()};
      std::shared_ptr<PositionList> pos_list;
      EncodedSequence data;
      Buffer copied_validity;
      Buffer copied_varlen;
      std::unique_ptr<Column> copied_column;
      try {
        pos_list        = copy_pos_list(column->pos_list(), copied_pos_lists, stream, mr);
        data            = column->data_sequence().copy(stream, mr);
        copied_validity = validity.copy(stream, mr);
        bool const compact_chars =
          copy_only_referenced_chars && column->has_borrowed_dense_string_chars();
        copied_varlen = compact_chars ? std::move(varlen) : varlen.copy(stream, mr);
        copied_column = std::make_unique<Column>(column->type(),
                                                 column->num_rows(),
                                                 std::move(data),
                                                 std::move(copied_validity),
                                                 std::move(copied_varlen),
                                                 std::move(pos_list));
        if (compact_chars) { copied_column->gather_varlen(stream, mr); }
      } catch (...) {
        // Keep this column's completed destinations alive while the stream drains.
        try {
          stream.sync();
        } catch (...) {
        }
        throw;
      }
      copied_columns.push_back(std::move(copied_column));
    }
  } catch (...) {
    // Earlier columns may have copies in flight. Keep their destinations alive until the stream
    // drains, preserving the original allocation or submission failure.
    try {
      stream.sync();
    } catch (...) {
    }
    throw;
  }
  return std::make_unique<Table>(num_rows_, std::move(copied_columns));
}

void Table::own_remote_buffers(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  std::vector<BufferRelocationRequest> requests;
  for (SizeType column_idx = 0; column_idx < num_columns(); ++column_idx) {
    Column const& source = *column(column_idx);
    BufferMask mask{};
    auto const has_remote_storage = [](EncodedSequence const& sequence) {
      return std::any_of(
        sequence.slots().begin(), sequence.slots().end(), [](EncodedSlot const& slot) {
          return slot.buffer.location().kind() == MemoryLocation::Kind::remote_device;
        });
    };
    if (has_remote_storage(source.data_sequence())) { mask = mask | data_buffer; }
    if (source.varlen_location().kind() == MemoryLocation::Kind::remote_device) {
      mask = mask | varlen_buffer;
    }
    if (source.validity_location().kind() == MemoryLocation::Kind::remote_device) {
      mask = mask | validity_buffer;
    }
    if (source.pos_list() && has_remote_storage(source.pos_list()->sequence())) {
      mask = mask | pos_list_buffer;
    }
    if (mask != 0) { requests.push_back({column_idx, mask}); }
  }
  if (!requests.empty()) { relocate_to_gpu(requests, stream_device(stream), stream, mr); }
}

void Table::relocate_to_gpu(std::span<BufferRelocationRequest const> requests,
                            GPUDeviceId target,
                            cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  for (BufferRelocationRequest const& request : requests) {
    DBCOMPILER_EXPECTS(request.column_idx < num_columns(),
                       "Table::relocate_to_gpu: invalid column index");
    DBCOMPILER_EXPECTS(request.buffers != 0 && (request.buffers & ~all_buffers) == 0,
                       "Table::relocate_to_gpu: invalid buffer selection");
  }
  std::unordered_map<PositionList const*, std::shared_ptr<PositionList>> copied_positions;
  // Keep original list objects alive while the map uses their identities. This is local metadata
  // lifetime, not a replacement for caller-owned backing storage and provenance dependencies.
  std::vector<std::shared_ptr<PositionList>> original_positions;
  for (BufferRelocationRequest const& request : requests) {
    Column* selected = column(request.column_idx);
    BufferMask const without_positions =
      static_cast<BufferMask>(request.buffers & ~pos_list_buffer);
    selected->relocate_buffers_to_gpu(target, stream, mr, without_positions);
    std::shared_ptr<PositionList> positions = selected->pos_list();
    auto const on_target                    = [target](PositionList const& list) {
      auto const& slots = list.sequence().slots();
      return std::all_of(slots.begin(), slots.end(), [target](EncodedSlot const& slot) {
        return slot.buffer.empty() || slot.buffer.location() == MemoryLocation::device(target);
      });
    };
    if ((request.buffers & pos_list_buffer) == 0 || !positions || on_target(*positions)) {
      continue;
    }
    auto& copied = copied_positions[positions.get()];
    if (!copied) {
      copied = positions->copy(stream, mr);
      DBCOMPILER_EXPECTS(on_target(*copied),
                         "Table::relocate_to_gpu: destination resource is not on the target GPU");
      positions->order_release_after(stream);
      original_positions.push_back(positions);
    }
    selected->reindex(copied);
  }
}

}  // namespace dbcompiler
