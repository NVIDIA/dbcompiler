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

#include <dbcompiler/compression/compression.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <optional>

namespace dbcompiler {

/**
 * @brief A device-memory buffer that is owning, non-owning, or empty.
 *
 * For non-owning buffers, the caller must ensure the pointed-to memory outlives this
 * Buffer.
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
   * @param[in] storage     Owning device storage.
   * @param[in] compression Compression scheme of the bytes in `storage`.
   * @param[in] metadata    Host-side compression metadata for compressed buffers (empty for
   *                        `NONE`).
   */
  Buffer(std::unique_ptr<rmm::device_buffer> storage,
         Compression compression                     = Compression::NONE,
         std::optional<CompressionMetadata> metadata = std::nullopt);

  /**
   * @brief Construct a non-owning buffer from a raw device pointer.
   *
   * The caller must ensure the pointed-to memory outlives this Buffer.
   *
   * @param[in] data        Raw device pointer to the buffer contents. May be nullptr, in which
   *                        case `size` must be 0 and the constructed Buffer is empty.
   * @param[in] size        Size in bytes of the buffer.
   * @param[in] mr          Memory resource `data` resides on.
   * @param[in] compression Compression scheme of the pointed-to bytes.
   * @param[in] metadata    Host-side compression metadata for compressed buffers (empty for
   *                        `NONE`).
   */
  Buffer(void const* data,
         std::size_t size,
         rmm::device_async_resource_ref mr,
         Compression compression                     = Compression::NONE,
         std::optional<CompressionMetadata> metadata = std::nullopt);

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
   * @brief Returns the compression scheme of the buffer contents.
   */
  [[nodiscard]] Compression compression() const { return compression_; }

  /**
   * @brief Returns the host-side compression metadata, if any.
   *
   * Present for compressed buffers (their device bytes hold only the payload); empty for
   * uncompressed buffers.
   */
  [[nodiscard]] std::optional<CompressionMetadata> const& compression_metadata() const
  { return metadata_; }

  /**
   * @brief Returns the memory resource the buffer's bytes reside on.
   */
  [[nodiscard]] rmm::device_async_resource_ref memory_resource() const { return mr_; }

  /**
   * @brief Returns whether this buffer owns its storage.
   */
  [[nodiscard]] bool owns() const { return storage_ != nullptr; }

  /**
   * @brief Returns whether the buffer is empty.
   */
  [[nodiscard]] bool empty() const { return data_ == nullptr; }

  /**
   * @brief Copies this buffer's bytes into `mr`, preserving the compression scheme.
   *
   * Empty buffers stay empty. Owning and non-owning buffers are both copied into a new owning
   * buffer.
   */
  [[nodiscard]] Buffer copy(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) const;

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

 private:
  std::unique_ptr<rmm::device_buffer> storage_;  ///< nullptr <-> non-owning.
  void const* data_        = nullptr;
  std::size_t size_        = 0;
  Compression compression_ = Compression::NONE;
  /// Host-side compression metadata for compressed buffers.
  std::optional<CompressionMetadata> metadata_;
  /// Resource `data_` resides on.
  rmm::device_async_resource_ref mr_ = rmm::mr::get_current_device_resource_ref();
};

}  // namespace dbcompiler
