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

#include <dbcompiler/compression/column_encoding.hpp>
#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <span>

namespace dbcompiler {

enum class CodecAccessAction;

/**
 * @brief Selects which of a column's buffers an operation applies to.
 *
 * `dictionary_buffers` covers exactly the dictionary-sized buffers of a dictionary-encoded
 * column (all buffers except the position list).
 */
enum BufferMask : std::uint8_t {
  data_buffer        = 1u << 0,
  varlen_buffer      = 1u << 1,
  pos_list_buffer    = 1u << 2,
  validity_buffer    = 1u << 3,
  all_buffers        = data_buffer | varlen_buffer | pos_list_buffer | validity_buffer,
  dictionary_buffers = all_buffers & ~pos_list_buffer,
};

/// Combines two buffer selections.
constexpr BufferMask operator|(BufferMask lhs, BufferMask rhs)
{ return static_cast<BufferMask>(static_cast<std::uint8_t>(lhs) | static_cast<std::uint8_t>(rhs)); }

/**
 * @brief Holds the constituent buffers of a Column.
 *
 * Any of the `Buffer` members may be owning or non-owning. `Column::release()`
 * preserves whatever state was held when the column was constructed.
 */
struct ColumnContents {
  DataType type;                           ///< Element data type.
  SizeType num_rows;                       ///< Number of rows.
  EncodedSequence data;                    ///< Fixed-width data, one slot per codec-tree node.
  Buffer varlen;                           ///< Variable-width data (strings).
  std::shared_ptr<PositionList> pos_list;  ///< Position list into `data`.
  Buffer validity;                         ///< Validity mask (1 byte per row).
};

/**
 * @brief A GPU column whose buffers are each independently owning or non-owning.
 *
 * A column is a bundle of parallel streams. The fixed-width values are an `EncodedSequence`, so
 * they carry their own encoding as a codec tree with one buffer per node; `varlen` and `validity`
 * are plain `Buffer`s, degenerate single-leaf streams that nothing encodes yet. Each buffer
 * encapsulates the owning-or-borrowed decision independently.
 *
 * A column may optionally carry a validity mask (1 byte per physical row, `1` = valid, `0` = NULL).
 * The validity mask applies to the physical data buffer. For columns indirected through a position
 * list, validity has the same number of entries as the underlying data, not the logical row count.
 */
class Column {
 public:
  /**
   * @brief Construct a column.
   *
   * Each `Buffer` parameter may independently be owning or non-owning. For non-owning
   * buffers, the caller must ensure the pointed-to memory outlives this Column.
   *
   * @param[in] type     Element data type.
   * @param[in] num_rows Number of rows.
   * @param[in] data     Fixed-width value stream (may be empty when `num_rows` is 0). A plain
   *                     `Buffer` converts to the unencoded single-node form.
   * @param[in] validity Validity mask buffer (empty when no mask is materialized).
   * @param[in] varlen   Variable-length data buffer (empty for non-string columns).
   * @param[in] pos_list Position list into `data` (nullptr if rows index `data` directly).
   */
  Column(DataType type,
         SizeType num_rows,
         EncodedSequence data,
         Buffer validity                        = {},
         Buffer varlen                          = {},
         std::shared_ptr<PositionList> pos_list = nullptr);

  /**
   * @brief Construct a column from its constituent parts.
   *
   * @param[in] contents The column contents to take.
   */
  explicit Column(ColumnContents contents);

  /**
   * @brief Creates an owning column with freshly allocated, uninitialized device buffers.
   *
   * The fixed-width data buffer is sized for `num_rows` entries. If `type` is nullable, the
   * validity buffer is also materialized with one byte per row. A STRING column gets its 8-byte
   * StringView words and no varlen buffer, so it is complete only while every value fits inline.
   *
   * @param[in] type     Element data type.
   * @param[in] num_rows Number of rows to allocate.
   * @param[in] stream   CUDA stream used for allocation.
   * @param[in] mr       Device memory resource used for allocation.
   *
   * @return A newly allocated owning column.
   */
  [[nodiscard]] static std::unique_ptr<Column> create_fixed_width_column(
    DataType type,
    SizeType num_rows,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref());

  /**
   * @brief Creates a non-owning view of this column.
   *
   * The returned column borrows this column's data, varlen, and validity buffers, and shares this
   * column's position list when present. The caller must ensure this column outlives the returned
   * view.
   *
   * @return A new non-owning column with the same logical rows.
   */
  [[nodiscard]] std::unique_ptr<Column> view() const;

  /**
   * @brief Returns the element data type.
   */
  [[nodiscard]] DataType type() const { return type_; }

  /**
   * @brief Returns the number of rows.
   */
  [[nodiscard]] SizeType num_rows() const { return num_rows_; }

  /**
   * @brief Returns the fixed-width value stream with its encoding.
   */
  [[nodiscard]] EncodedSequence const& data_sequence() const { return data_; }

  /**
   * @brief Returns a raw device pointer to the column data.
   *
   * This is the value tree's root payload. For an unencoded column that is the dense array; for an
   * encoded one it is the root node's bytes, which only a codec-aware reader can interpret.
   */
  [[nodiscard]] void const* data() const { return data_.slot(0).buffer.data(); }

  /**
   * @brief Returns a mutable raw device pointer to the column data.
   *
   * Only valid for owning columns.
   */
  [[nodiscard]] void* mutable_data();

  /**
   * @brief Returns the size in bytes of the fixed-width data buffer.
   */
  [[nodiscard]] std::size_t data_size() const { return data_.slot(0).buffer.size(); }

  /**
   * @brief Returns the shape of the value stream's encoding.
   */
  [[nodiscard]] CodecSpec const& data_spec() const { return data_.spec(); }

  /**
   * @brief Returns whether the value stream is encoded rather than a dense array of values.
   */
  [[nodiscard]] bool is_data_compressed() const { return !data_.spec().is_plain(); }

  /**
   * @brief Returns this column's physical layout, the same shape a plan-time descriptor carries.
   *
   * Comparing this against the descriptor a plan compiled against is how a chunk is checked to be
   * the shape its kernels were generated for.
   */
  [[nodiscard]] ColumnEncoding encoding() const;

  /**
   * @brief Returns the value stream root node's codec parameters.
   *
   * Meaningful for an encoded column, whose device bytes hold only the payload; zeroed otherwise.
   */
  [[nodiscard]] CompressionMetadata data_metadata() const { return data_.slot(0).metadata; }

  /**
   * @brief Returns the memory resource the fixed-width data buffer resides on.
   */
  [[nodiscard]] rmm::device_async_resource_ref data_memory_resource() const
  { return data_.slot(0).buffer.memory_resource(); }

  /// Returns the physical placement of the value stream root.
  [[nodiscard]] MemoryLocation data_location() const { return data_.slot(0).buffer.location(); }

  /**
   * @brief Returns a raw device pointer to the variable-length data buffer.
   *
   * @return Pointer to the varlen data on device, or nullptr if this is not a string column.
   */
  [[nodiscard]] void const* varlen() const { return varlen_.data(); }

  /**
   * @brief Returns a mutable raw device pointer to the variable-length data buffer.
   *
   * Returns nullptr if the varlen buffer is not owned.
   */
  [[nodiscard]] void* mutable_varlen() { return varlen_.mutable_data(); }

  /**
   * @brief Returns the size in bytes of the variable-length data buffer.
   *
   * @return Size in bytes of the varlen buffer, or 0 if not a string column.
   */
  [[nodiscard]] std::size_t varlen_size() const { return varlen_.size(); }

  /**
   * @brief Returns the memory resource the variable-length data buffer resides on.
   */
  [[nodiscard]] rmm::device_async_resource_ref varlen_memory_resource() const
  { return varlen_.memory_resource(); }

  /// Returns the physical placement of the variable-length string storage.
  [[nodiscard]] MemoryLocation varlen_location() const { return varlen_.location(); }

  /**
   * @brief Returns the position list mapping logical rows to entries in `data`.
   *
   * @return Shared pointer to the position list, or nullptr if rows index `data` directly.
   */
  [[nodiscard]] std::shared_ptr<PositionList> const& pos_list() const { return pos_list_; }

  /**
   * @brief Returns a raw device pointer to the validity mask.
   *
   * @return Pointer to the validity mask on device, or nullptr if no mask is materialized.
   */
  [[nodiscard]] void const* validity() const { return validity_.data(); }

  /**
   * @brief Returns a mutable raw device pointer to the validity mask.
   *
   * Returns nullptr if the validity buffer is not owned.
   */
  [[nodiscard]] void* mutable_validity() { return validity_.mutable_data(); }

  /**
   * @brief Returns the size in bytes of the validity mask.
   */
  [[nodiscard]] std::size_t validity_size() const { return validity_.size(); }

  /**
   * @brief Returns the memory resource the validity mask resides on.
   */
  [[nodiscard]] rmm::device_async_resource_ref validity_memory_resource() const
  { return validity_.memory_resource(); }

  /// Returns the physical placement of the validity mask.
  [[nodiscard]] MemoryLocation validity_location() const { return validity_.location(); }

  /**
   * @brief Returns whether this column currently has a validity mask.
   *
   * This reflects runtime mask presence (`validity() != nullptr`), not schema nullability.
   * A column may have `type().nullable() == true` and still return false here when all rows
   * are valid and no mask is materialized.
   */
  [[nodiscard]] bool has_validity_mask() const { return !validity_.empty(); }

  /**
   * @brief Returns whether this column owns its fixed-width data buffer.
   */
  [[nodiscard]] bool owns_data() const { return data_.slot(0).buffer.owns(); }

  /**
   * @brief Returns whether this column owns its variable-length data buffer.
   */
  [[nodiscard]] bool owns_varlen() const { return varlen_.owns(); }

  /**
   * @brief Returns whether this column owns its validity mask buffer.
   */
  [[nodiscard]] bool owns_validity() const { return validity_.owns(); }

  /**
   * @brief Updates row count and position list after row-index remapping.
   *
   * This does not modify data/varlen/validity buffers. The row count is inferred from
   * `pos_list->size()`. Since validity applies to physical entries, it remains unchanged.
   *
   * @param[in] pos_list New position list used to infer the new row count.
   */
  void reindex(std::shared_ptr<PositionList> pos_list);

  /// @brief Returns the most expensive access class among this column's encoded streams.
  [[nodiscard]] AccessClass codec_access_class() const;

  /**
   * @brief Rewrites the column in place until it meets both dimensions of `target`.
   *
   * `plan_materialization` decides which rewrites the target needs, and this runs them. A column
   * already that cheap is left untouched, so asking for the weakest class a consumer accepts never
   * costs more than that consumer needs. Generated code is compiled against the shape that same
   * plan predicts, which is what keeps a kernel and the chunk it reads in agreement.
   *
   * `target.row_layout` is exact: `positioned` finishes with a position list and `dense` finishes
   * without one. A STRING column keeps its variable-length buffer; use `gather_varlen` when it must
   * own that storage.
   *
   * @throw NotImplementedError if no rewrite reaches `target` for this column's shape, or if the
   *        rewrite it needs is one the decode and gather kernels do not cover.
   *
   * @param[in] stream CUDA stream used for allocation and the decode and gather kernels.
   * @param[in] mr     Device memory resource used to allocate the rewritten buffers.
   * @param[in] target Codec-access and row-layout requirements of the consumer.
   */
  void materialize(rmm::cuda_stream_view stream,
                   rmm::device_async_resource_ref mr,
                   MaterializationTarget target);

  /**
   * @brief Turns the STRING column into a directly indexed, self-contained one.
   *
   * After the call the column has plain owning StringView words, one per logical row, an owning
   * varlen buffer holding only the long-string bytes those rows reference, an owning per-row
   * validity mask when one exists. Null rows are filled with zero. A position list is resolved as
   * part of the call.
   *
   * @throw LogicError if the column is not STRING.
   * @throw NotImplementedError for a position list or value encoding `materialize()` cannot
   *        restore.
   *
   * @param[in] stream CUDA stream used for kernels and allocations.
   * @param[in] mr     Device memory resource used for the replacement buffers.
   */
  void gather_varlen(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  /**
   * @brief Copies the selected buffers of this column into `mr` in place, skipping buffers already
   *        there.
   *
   * Each selected buffer is copied only if it resides outside `mr`; already-resident buffers are
   * left untouched, so relocation is idempotent and a partially resident column copies only what
   * is missing. Copied buffers are owning; logical values, row count, and compression are
   * unchanged. Unlike `materialize`, which resolves the position list, this only moves storage
   * (for example, staging a host-resident input column onto the device).
   *
   * @param[in] stream  CUDA stream used for the async copies.
   * @param[in] mr      Device memory resource the buffers are copied into.
   * @param[in] buffers Buffers to relocate.
   */
  void relocate(rmm::cuda_stream_view stream,
                rmm::device_async_resource_ref mr,
                BufferMask buffers);

  /**
   * @brief Retargets the stream on which this column's owning storage will be deallocated.
   *
   * Use this to order the column's destruction after asynchronous work still reading it, such as
   * a kernel launched on `stream`, instead of synchronizing the host. Non-owning buffers have no
   * storage to release and are unaffected. The position list is shared, so retargeting it also
   * applies to every other column holding the same list.
   *
   * @param[in] stream CUDA stream on which the owning storage will be deallocated.
   */
  void set_stream(rmm::cuda_stream_view stream);

  /**
   * @brief Makes selected owning buffers deallocate on `stream`.
   *
   * Non-owning buffers are unaffected.
   *
   * @param[in] stream  CUDA stream on which selected owning storage will be deallocated.
   * @param[in] buffers Buffer groups to retarget.
   */
  void set_stream(rmm::cuda_stream_view stream, BufferMask buffers);

  /**
   * @brief Transfers the column's buffers out as `ColumnContents`.
   *
   * After this call the column is in a moved-from state. Each `Buffer` is forwarded as-is:
   * owning buffers transfer their storage, non-owning views carry their pointer and size
   * through unchanged.
   *
   * @return The column contents.
   */
  ColumnContents release();

 private:
  /**
   * @brief Ensures this RLE column's run boundaries are plain.
   *
   * Plain boundaries are unchanged. Delta-bitpacked boundaries are replaced with their decoded
   * values without changing the RLE root or run values.
   *
   * @throw LogicError if the column is not RLE or its delta payload is too small.
   * @throw NotImplementedError if the boundary codec is unsupported or run values form a
   *        multi-node subtree.
   */
  void decode_rle_run_ends(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  /**
   * @brief Restores this RLE column's run values in place, leaving the runs standing.
   *
   * This is the rewrite for run values a reader cannot take as they are, and it decodes only the
   * one value per run rather than turning the whole column into indirection. What "cannot take"
   * means is the reader's to say: a search that lands on one run wants them at `random`, while a
   * whole-column expand wants them `plain` so its single sweep does not also decode.
   *
   * @param[in] readable_at Weakest access class at which the caller can still read a run value.
   *
   * @throw LogicError if the column is not RLE or its payload is too small for the run count.
   * @throw NotImplementedError if the run-values codec has no whole-stream decode here.
   */
  void decode_rle_run_values(rmm::cuda_stream_view stream,
                             rmm::device_async_resource_ref mr,
                             AccessClass readable_at = AccessClass::random);

  /**
   * @brief Executes ordered codec-preparation steps from a materialization plan.
   *
   * Preparation may preserve the current layout or make a following dense gather possible.
   */
  void execute_codec_recipe(rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr,
                            MaterializationTarget target,
                            std::span<CodecAccessAction const> recipe);

  /**
   * @brief Applies the selected RLE strategy while preserving the current row layout.
   *
   * @throw LogicError if the column is not RLE.
   * @throw NotImplementedError if the column is not INT64 or a run stream cannot be restored.
   */
  void dispatch_rle_strategy(rmm::cuda_stream_view stream,
                             rmm::device_async_resource_ref mr,
                             MaterializationTarget target);

  /**
   * @brief Replaces an RLE column's row position list with a run-index position list.
   *
   * Binary-searches the run boundaries for every named row. The run values stay in place. Requires
   * an existing position list and an INT64 column.
   */
  void binary_search_rle(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  /**
   * @brief Expands every physical RLE row into a plain value stream.
   *
   * Any position list remains in place over the expanded values.
   */
  void direct_decode_rle(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  /**
   * @brief Restores the whole value stream, leaving any position list over it in place.
   *
   * This is the rewrite for a stream that cannot be read at a row at all, so it is restored before
   * anything indexes it. Its length comes from the encoding rather than from `num_rows()`, which a
   * position list may have narrowed to the rows it names.
   *
   * @throw NotImplementedError if the value stream's codec has no whole-stream decode here.
   * @throw LogicError if the encoding does not record a length its payload covers.
   */
  void decode_value_stream(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  /// Gathers prepared random-access value and position streams into dense plain values.
  void gather_to_dense(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  // Copies borrowed StringView and validity buffers when needed, compacts the referenced
  // long-string bytes into an owning varlen buffer, and rewrites their offsets in place.
  // Already-owning buffers are preserved where no rewrite is required. Requires plain, directly
  // indexed StringView data (without position list or compression).
  void gather_varlen_dense(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  DataType type_;
  SizeType num_rows_ = 0;
  EncodedSequence data_;
  Buffer varlen_;
  Buffer validity_;
  std::shared_ptr<PositionList> pos_list_;
};

}  // namespace dbcompiler
