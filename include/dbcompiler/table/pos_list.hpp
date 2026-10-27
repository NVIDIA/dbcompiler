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

#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <memory>

namespace dbcompiler {

class Table;

/**
 * @brief Class representing a position list.
 *
 * The indices are one of a column's parallel streams and are held as an `EncodedSequence`, so they
 * may be owning or non-owning and carry their own encoding. Logical indices are `SizeType`; their
 * backing bytes may be a dense array or a codec payload. The stream is a single node today, so
 * `spec()` and `metadata()` describe the whole of it.
 *
 * Position lists are shared across columns through `std::shared_ptr<PositionList>`. The inner
 * `Buffer` decides ownership of the bytes. For a non-owning position list the caller must ensure
 * the pointed-to memory outlives every column that references it.
 */
class PositionList {
 public:
  /**
   * @brief Creates a position list from an owning device vector, taking over its storage.
   *
   * @param[in] indices Index vector to consume.
   *
   * @return A shared owning position list over `indices`' storage.
   */
  [[nodiscard]] static std::shared_ptr<PositionList> from_device_uvector(
    rmm::device_uvector<SizeType> indices);

  /**
   * @brief Creates a non-owning position list over externally owned indices.
   *
   * The caller must ensure the pointed-to memory outlives every column that references the
   * returned position list.
   *
   * @param[in] data  Device pointer to the indices.
   * @param[in] count Number of indices.
   * @param[in] mr    Memory resource the borrowed indices reside on.
   *
   * @return A shared non-owning position list.
   */
  [[nodiscard]] static std::shared_ptr<PositionList> borrow(SizeType const* data,
                                                            SizeType count,
                                                            rmm::device_async_resource_ref mr);
  /// Borrows indices with their established placement. The caller keeps their storage alive.
  [[nodiscard]] static std::shared_ptr<PositionList> borrow(SizeType const* data,
                                                            SizeType count,
                                                            rmm::device_async_resource_ref mr,
                                                            MemoryLocation location);

  /**
   * @brief Creates a position list over an encoded index stream.
   *
   * @param[in] indices Encoded indices; the spec must not be a lone plain node, which
   *                    `from_device_uvector` and `borrow` already cover.
   * @param[in] count   Logical number of indices.
   *
   * @return A shared compressed position list.
   */
  [[nodiscard]] static std::shared_ptr<PositionList> from_encoded(EncodedSequence indices,
                                                                  SizeType count);

  /**
   * @brief Returns the dense `SizeType` index array.
   *
   * A compressed position list is a codec payload, not a random-access index array; use
   * `raw_data()` with `metadata()` and the matching codec helper for compressed indices.
   */
  [[nodiscard]] SizeType const* indices() const;

  /**
   * @brief Returns the raw buffer base as an untyped device pointer (the payload-only codec blob
   *        for a compressed position list).
   */
  [[nodiscard]] void const* raw_data() const { return data_.slot(0).buffer.data(); }

  /**
   * @brief Returns the index stream's codec parameters.
   *
   * Meaningful for a compressed position list, whose device bytes hold only the payload; zeroed
   * for a dense one.
   */
  [[nodiscard]] CompressionMetadata metadata() const { return data_.slot(0).metadata; }

  /**
   * @brief Returns the number of indices.
   */
  [[nodiscard]] SizeType size() const { return count_; }

  /**
   * @brief Returns the size in bytes of the underlying buffer.
   */
  [[nodiscard]] std::size_t byte_size() const { return data_.slot(0).buffer.size(); }

  /**
   * @brief Returns the index stream with its encoding.
   */
  [[nodiscard]] EncodedSequence const& sequence() const { return data_; }

  /**
   * @brief Returns the shape of the index stream's encoding.
   */
  [[nodiscard]] CodecSpec const& spec() const { return data_.spec(); }

  /**
   * @brief Returns whether the index bytes are codec-compressed (not a dense `SizeType` array).
   */
  [[nodiscard]] bool is_compressed() const { return !data_.spec().is_plain(); }

  /**
   * @brief Returns whether this position list owns its index bytes.
   */
  [[nodiscard]] bool owns() const { return data_.slot(0).buffer.owns(); }

  /**
   * @brief Returns the memory resource the index bytes reside on.
   */
  [[nodiscard]] rmm::device_async_resource_ref memory_resource() const
  { return data_.slot(0).buffer.memory_resource(); }

  /// Returns the physical placement of the encoded or plain index bytes.
  [[nodiscard]] MemoryLocation location() const { return data_.slot(0).buffer.location(); }

  /// Borrows the same bytes through independent encoding metadata. Decoding this view leaves the
  /// original descriptor unchanged. The caller keeps the original storage alive through readers.
  [[nodiscard]] std::shared_ptr<PositionList> view() const;

  /**
   * @brief Copies this position list's index bytes into `mr`.
   *
   * The encoding and logical count are carried through unchanged: a compressed blob is copied
   * byte-for-byte and stays compressed, a dense array stays dense. The result is always owning.
   *
   * @param[in] stream CUDA stream used for the async copy.
   * @param[in] mr     Device memory resource the copy is allocated from.
   *
   * @return A new owning position list holding a copy of the indices in `mr`.
   */
  [[nodiscard]] std::shared_ptr<PositionList> copy(cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr) const;

  /// Deep-copies through the selected transport. The caller retains sources through completion.
  [[nodiscard]] std::shared_ptr<PositionList> copy(cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr,
                                                   BufferTransport const& transport,
                                                   TransferContext const& context) const;

  /**
   * @brief Restores the indices to something that can be gathered through, if they are not already.
   *
   * Sequential codecs must be restored before indexing. Random-access codecs can stay compressed
   * for generated reads, but precompiled consumers may still request this normalization when they
   * do not decode that index format themselves. The logical indices are unchanged, so every column
   * sharing this list sees the restored form.
   *
   * Dense indices are left as they are.
   *
   * @throw NotImplementedError if the index stream's codec has no whole-stream decode here.
   *
   * @param[in] stream CUDA stream for the decode.
   * @param[in] mr     Device memory resource for the restored indices.
   */
  void decode_indices(cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  /**
   * @brief Retargets same-device deallocation to `stream`.
   *
   * Use `order_release_after()` when pending reads may execute on another GPU. No-op for a
   * non-owning position list.
   */
  void set_stream(cuda::stream_ref stream) { data_.set_stream(stream); }

  /**
   * @brief Overwrites owned storage without changing its address or allocation size.
   *
   * The source must have the same codec and fit in this buffer. Updates the logical count and
   * codec metadata after the copy completes. The caller must ensure exclusive access to the
   * destination bytes, including any borrowed views.
   */
  void overwrite(PositionList const& source, cuda::stream_ref stream);

  /// Orders the release of owned index storage after pending reads on stream.
  void order_release_after(cuda::stream_ref stream) { data_.order_release_after(stream); }

 private:
  /**
   * @brief Construct from an index stream and its element count.
   *
   * @param[in] data  Index stream (owning or non-owning). For an uncompressed list, its size must
   *                  be at least `count * sizeof(SizeType)`.
   * @param[in] count Number of indices.
   */
  PositionList(EncodedSequence data, SizeType count);

  EncodedSequence data_;
  SizeType count_ = 0;
};

/**
 * @brief Composes two position lists as `output[i] = existing[map[i]]`.
 *
 * `map` must be dense. `existing` may be dense, FOR-bitpacked, LINEAR, or delta-bitpacked. Only
 * delta-bitpacked indices require whole-stream decoding. The result is always dense.
 *
 * @throw NotImplementedError if `map` is compressed or `existing` uses an unsupported codec.
 *
 * @param[in] existing Previous position list (must not be nullptr)
 * @param[in] map      New index map (e.g. from a filter or join); must be dense
 * @param[in] stream   CUDA stream for the gather kernel
 * @param[in] mr       Device memory resource used to allocate the result
 *
 * @return Composed position list
 */
std::shared_ptr<PositionList> compose_pos_list(
  PositionList const* existing,
  PositionList const* map,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/**
 * @brief Composes the position list for all columns in a table using a new index map.
 *
 * The input table is consumed. For each column, if a position list already exists, it is composed
 * with `new_indices` via `compose_pos_list`; otherwise `new_indices` is attached directly.
 *
 * Columns that share the same position-list buffer are composed only once.
 *
 * Owning columns transfer their storage to the output. Non-owning columns produce non-owning
 * output columns referencing the same device memory.
 *
 * A replaced position list that only `input` held is released after the composing reads on
 * `stream`, even if it was allocated on another stream. A list still held elsewhere keeps its
 * release stream, so its other holders remain responsible for ordering their release.
 *
 * @param[in] input        Input table to consume
 * @param[in] new_indices  New index map to attach/compose with each column's position list
 * @param[in] stream       CUDA stream for gather kernels
 * @param[in] mr           Device memory resource used for newly composed position-list buffers
 *
 * @return A new table with composed position lists and row count equal to `new_indices->size()`
 */
std::unique_ptr<Table> compose_table_pos_list(
  std::unique_ptr<Table> input,
  std::shared_ptr<PositionList> const& new_indices,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref());

}  // namespace dbcompiler
