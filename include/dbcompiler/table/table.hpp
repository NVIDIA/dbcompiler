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

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/table/column.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace dbcompiler {

/// Selects the constituent buffers of one column for relocation.
struct BufferRelocationRequest {
  SizeType column_idx;
  BufferMask buffers;
};

/// Host-side result of building a kernel `ColumnLayout` descriptor for a table.
struct ColumnLayoutResult {
  ColumnLayout cols{};
  /// Total shared-memory bytes reserved for preloaded per-column tile slices.
  std::size_t tile_buffer_bytes = 0;
};

/**
 * @brief A GPU table owning a collection of columns.
 */
class Table {
 public:
  /// Original row coordinates carried by aligned exchange fragments.
  struct SourceRowRange {
    std::size_t chunk_id;
    SizeType offset;
  };
  /// Identity within one exchange input. Replicas share the same chunk ID and row order.
  std::optional<std::size_t> exchange_chunk_id;
  std::optional<SourceRowRange> source_row_range;

  /**
   * @brief Construct a table from a row count and a vector of columns.
   *
   * Every column must be non-null and have `num_rows() == num_rows`.
   *
   * @param[in] num_rows Number of rows in the table
   * @param[in] columns  Columns to take ownership of
   */
  Table(SizeType num_rows, std::vector<std::unique_ptr<Column>> columns);

  /**
   * @brief Returns the number of rows.
   */
  [[nodiscard]] SizeType num_rows() const { return num_rows_; }

  /**
   * @brief Returns the number of columns.
   */
  [[nodiscard]] SizeType num_columns() const { return static_cast<SizeType>(columns_.size()); }

  /**
   * @brief Returns a mutable pointer to the column at the given index.
   */
  [[nodiscard]] Column* column(SizeType column_idx) { return columns_[column_idx].get(); }

  /**
   * @brief Returns a const pointer to the column at the given index.
   */
  [[nodiscard]] Column const* column(SizeType column_idx) const
  { return columns_[column_idx].get(); }

  /**
   * @brief Copies this output table's slot-indexed buffer pointers to the device.
   *
   * Slots are assigned by `slot_map()`, the same assignment reads go through, so a fragment writing
   * a column and a fragment reading it back derive the same slot index. An output table is plain by
   * construction, so there is no codec or staging state to carry: the descriptor is exactly this
   * array, which a fragment indexes at the slot.
   *
   * Every column must be writable as it stands: no position list (rows are written densely), and no
   * compressed buffer (nothing encodes on the way out).
   *
   * @throw LogicError if a column carries a position list.
   * @throw NotImplementedError if a column's data buffer is compressed.
   *
   * @param[in] stream CUDA stream for the async memcpy
   * @param[in] mr     Device memory resource used to allocate the returned uvector
   *
   * @return Device vector of `slot_map().num_slots` writable buffer pointers, indexed by slot.
   */
  [[nodiscard]] std::unique_ptr<rmm::device_uvector<void*>> mutable_column_layout(
    rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  /**
   * @brief Describes this table's columns as the code generators see them.
   *
   * The descriptors observe what the columns physically are -- element type, position-list
   * presence, and per-buffer codec. Code generation runs before any data exists and so states the
   * same shape by hand; the two must agree, because the slot assignment both sides derive from
   * them has to come out identical.
   *
   * @return One descriptor per column, in column order.
   */
  [[nodiscard]] std::vector<ColumnDescriptor> column_descriptors() const;

  /**
   * @brief Assigns `ColumnLayout` slots to this table's columns.
   *
   * @throw LogicError if the assignment does not fit `column_layout_max_slots`.
   *
   * @return The per-column slot assignment and the total slot count.
   */
  [[nodiscard]] SlotMap slot_map() const;

  /**
   * @brief Builds the kernel `ColumnLayout` descriptor for this table.
   *
   * Slots are assigned by `slot_map()`, so a buffer lands where every code generation backend
   * expects to find it. A preloaded column stages its fixed-width data buffer or, when
   * position-list-backed, its position list. Each preloaded column must be fixed-width (<= 8
   * bytes), non-STRING, and without a validity mask (throws `NotImplementedError` otherwise).
   *
   * The table's total slot count must not exceed `column_layout_max_slots`.
   *
   * @param[in] preload_columns Input-column indices to stage into shared memory.
   * @param[in] tile_rows       Rows per staged tile. Must be a positive multiple of 128.
   * @param[in] stream          Stream used to read codec headers.
   *
   * @return The descriptor and the total tile-buffer byte size.
   */
  [[nodiscard]] ColumnLayoutResult column_layout(std::vector<SizeType> const& preload_columns,
                                                 SizeType tile_rows,
                                                 rmm::cuda_stream_view stream) const;

  /**
   * @brief Creates a non-owning view of this table.
   *
   * Each column in the returned table holds raw device pointers to the same data,
   * varlen, and validity buffers as the original, without taking ownership. The
   * caller must ensure this table outlives the returned view.
   *
   * @return A new table with non-owning columns
   */
  [[nodiscard]] std::unique_ptr<Table> view() const;

  /**
   * @brief Creates a non-owning projected view of this table.
   *
   * `projection` must be non-empty and contain valid column indices. The returned table has the
   * same number of rows as this table and columns in projection order. Columns borrow buffers and
   * position lists from this table, so this table must outlive the returned view.
   *
   * @throw LogicError for empty projection or invalid projection indices.
   *
   * @param[in] projection Column indices to include, in output order.
   */
  [[nodiscard]] std::unique_ptr<Table> view(std::vector<SizeType> const& projection) const;

  /**
   * @brief Creates a non-owning row-slice view of this table with projected columns.
   *
   * `start_idx` is inclusive and `end_idx` is exclusive. `projection` must be non-empty and contain
   * valid column indices. The returned table has `end_idx - start_idx` rows and columns in
   * projection order. Columns borrow buffers from this table, so this table must outlive the
   * returned view.
   *
   * @throw LogicError for invalid ranges or projection indices.
   * @throw NotImplementedError when row-slicing a compressed data buffer or compressed position
   *        list; whole-partition views preserve those buffers unchanged.
   *
   * @param[in] start_idx  Inclusive row start. A multiple of 128 is recommended so the view can
   *                       be consumed by an operator that uses TMA preloading.
   * @param[in] end_idx    Exclusive row end.
   * @param[in] projection Column indices to include, in output order.
   */
  [[nodiscard]] std::unique_ptr<Table> view(SizeType start_idx,
                                            SizeType end_idx,
                                            std::vector<SizeType> const& projection) const;

  /**
   * @brief Creates an owning deep copy of this table's buffers in `mr`.
   *
   * Column data, varlen, validity, and position-list buffers are copied onto `stream`. Columns that
   * share a position list in this table share the corresponding copied position list in the result.
   *
   * @param[in] stream CUDA stream used for async copies.
   * @param[in] mr     Device memory resource used for copied buffers.
   */
  [[nodiscard]] std::unique_ptr<Table> copy(rmm::cuda_stream_view stream,
                                            rmm::device_async_resource_ref mr) const;

  /// Deep-copies through the selected transport. The caller retains sources through completion.
  [[nodiscard]] std::unique_ptr<Table> copy(rmm::cuda_stream_view stream,
                                            rmm::device_async_resource_ref mr,
                                            BufferTransport const& transport,
                                            TransferContext const& context) const;

  /**
   * @brief Releases all columns from this table.
   *
   * After this call the table is in a moved-from state.
   *
   * @return The vector of columns
   */
  std::vector<std::unique_ptr<Column>> release() { return std::move(columns_); }

  /// Makes selected buffers local to target, preserving encoding and shared position lists.
  /// Already-local buffers remain borrowed or owning as before. The caller keeps borrowed
  /// backing storage alive through copies and later readers. stream belongs to target, and mr
  /// must allocate there. Copies and consumers must be ordered through context.
  void relocate_to_gpu(std::span<BufferRelocationRequest const> requests,
                       GPUDeviceId target,
                       rmm::cuda_stream_view stream,
                       rmm::device_async_resource_ref mr,
                       BufferTransport const& transport,
                       TransferContext const& context);

 private:
  SizeType num_rows_;
  std::vector<std::unique_ptr<Column>> columns_;
};

}  // namespace dbcompiler
