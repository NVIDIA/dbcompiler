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

#include <dbcompiler/runtime/memory_location.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>

namespace dbcompiler {

class BufferTransport;
class TransferContext;

/**
 * @brief A GPU-accessible buffer that is owning, non-owning, or empty.
 *
 * For non-owning buffers, the caller must ensure the pointed-to memory outlives this
 * Buffer.
 *
 * A buffer is bytes and nothing else: how those bytes are encoded is a property of the sequence
 * they belong to, held one node at a time in an `EncodedSequence`'s `EncodedSlot`s.
 *
 * This class is move-only. Use `copy()` for an explicit deep copy.
 */
class Buffer {
 public:
  /**
   * @brief Construct an empty buffer.
   *
   * Represents no buffer. For example, non-string columns have no varlen buffer. Or a column in a
   * moved-from state.
   */
  Buffer() = default;

  /**
   * @brief Construct an owning buffer from a device buffer.
   *
   * This constructor is intentionally implicit so callers can pass a
   * `std::unique_ptr<rmm::device_buffer>` directly to any function or constructor that takes a
   * `Buffer` parameter.
   *
   * Placement is identified once from the allocation, independently of the current device.
   * Node-bound engine host allocations preserve their NUMA home, including pool suballocations.
   * Other host storage has an unspecified home. Managed memory throws NotImplementedError.
   *
   * @param[in] storage     Owning device storage.
   */
  Buffer(std::unique_ptr<rmm::device_buffer> storage);  // NOLINT(google-explicit-constructor)

  /**
   * @brief Takes ownership of storage with placement supplied by its allocation context.
   *
   * The caller must supply the allocation's actual location. Null storage has no location.
   */
  Buffer(std::unique_ptr<rmm::device_buffer> storage, MemoryLocation location);

  /**
   * @brief Imports a non-owning buffer and identifies its placement from the pointer.
   *
   * The caller must ensure the pointed-to memory outlives this Buffer.
   *
   * @param[in] data        Raw device pointer to the buffer contents. May be nullptr, in which
   *                        case `size` must be 0 and the constructed Buffer is empty.
   * @param[in] size        Size in bytes of the buffer.
   * @param[in] mr          Memory resource `data` resides on.
   */
  Buffer(void const* data, std::size_t size, rmm::device_async_resource_ref mr);

  /**
   * @brief Borrows storage with an established location, without querying CUDA.
   *
   * The caller must supply the actual location and keep the storage alive. Use view() or slice()
   * when borrowing another Buffer so placement follows the source.
   */
  Buffer(void const* data,
         std::size_t size,
         rmm::device_async_resource_ref mr,
         MemoryLocation location);

  /**
   * @brief Move operations. The moved-from buffer is reset to the empty state.
   */
  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;

  /**
   * @brief Returns the device pointer.
   */
  [[nodiscard]] void const* data() const { return data_; }

  /**
   * @brief Returns a mutable pointer to the buffer if owning, else nullptr.
   */
  [[nodiscard]] void* mutable_data() { return storage_ ? storage_->data() : nullptr; }

  /**
   * @brief Returns the buffer size in bytes.
   */
  [[nodiscard]] std::size_t size() const { return size_; }

  /**
   * @brief Returns the memory resource the buffer's bytes reside on.
   */
  [[nodiscard]] rmm::device_async_resource_ref memory_resource() const { return mr_; }

  /// Returns physical placement, independently of the resource and which GPUs can read it.
  [[nodiscard]] MemoryLocation location() const { return location_; }

  /// Borrows this buffer's bytes, preserving placement. The source storage must remain alive.
  [[nodiscard]] Buffer view() const;

  /**
   * @brief Borrows a byte range, preserving placement. A zero-byte slice is empty.
   *
   * The source storage must remain alive. Throws LogicError for an out-of-bounds range.
   */
  [[nodiscard]] Buffer slice(std::size_t offset, std::size_t bytes) const;

  /**
   * @brief Returns whether this buffer owns its storage.
   */
  [[nodiscard]] bool owns() const { return storage_ != nullptr; }

  /**
   * @brief Returns whether the buffer is empty.
   */
  [[nodiscard]] bool empty() const { return data_ == nullptr; }

  /**
   * @brief Copies this buffer's bytes into `mr`.
   *
   * Empty buffers stay empty. Owning and non-owning buffers are both copied into a new owning
   * buffer. The caller orders producer writes before the copy and retains the source storage and
   * its resource until the stream has finished reading it.
   */
  [[nodiscard]] Buffer copy(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) const;

  /// Copies using the supplied transport. stream must match the context's allocation ordering.
  /// The caller retains this buffer and its resource until the context has finished reading it.
  [[nodiscard]] Buffer copy(rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr,
                            BufferTransport const& transport,
                            TransferContext const& context) const;

  /**
   * @brief Retargets the stream on which the owning storage will be deallocated.
   *
   * Use this to order the release of the storage after asynchronous work still reading it, such
   * as a pending `copy` on `stream`. No-op for non-owning and empty buffers, which have no
   * storage to release.
   */
  void set_stream(rmm::cuda_stream_view stream)
  {
    if (storage_) { storage_->set_stream(stream); }
  }

  /**
   * @brief Transfers owning storage out; the buffer becomes empty.
   *
   * @throw LogicError if the buffer is not owning.
   */
  std::unique_ptr<rmm::device_buffer> release();

  /// Orders imminent destruction of owned storage after reads submitted on stream.
  /// Keeps a remote GPU allocation's deallocation on its original GPU stream. Directly owned
  /// host storage is drained before release. Borrowed buffers are unaffected.
  void order_release_after(rmm::cuda_stream_view stream);

 private:
  std::unique_ptr<rmm::device_buffer> storage_;  ///< nullptr <-> non-owning.
  void const* data_ = nullptr;
  std::size_t size_ = 0;
  /// Resource `data_` resides on.
  rmm::device_async_resource_ref mr_ = rmm::mr::get_current_device_resource_ref();
  MemoryLocation location_;
};

}  // namespace dbcompiler
