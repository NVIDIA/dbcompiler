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

#include <dbcompiler/error.hpp>
#include <dbcompiler/table/buffer.hpp>

#include <utility>

namespace dbcompiler {

Buffer::Buffer(std::unique_ptr<rmm::device_buffer> storage,
               Compression compression,
               std::optional<CompressionMetadata> metadata)
  : storage_(std::move(storage)),
    data_(storage_ ? storage_->data() : nullptr),
    size_(storage_ ? storage_->size() : 0),
    compression_(compression),
    metadata_(metadata),
    mr_(storage_ ? storage_->memory_resource() : rmm::mr::get_current_device_resource_ref())
{
}

Buffer::Buffer(void const* data,
               std::size_t size,
               rmm::device_async_resource_ref mr,
               Compression compression,
               std::optional<CompressionMetadata> metadata)
  : data_(data), size_(size), compression_(compression), metadata_(metadata), mr_(mr)
{
  DBCOMPILER_EXPECTS(data != nullptr || size == 0,
                     "Buffer: size must be 0 when the data pointer is null");
}

// The following explicit definitions are needed because the compiler-generated moves would leave
// the source's raw `data_`/`size_` fields behind, so an owning source would degrade into a
// seemingly valid non-owning view of storage it no longer owns. Resetting the source keeps the
// invariant that a moved-from buffer is empty.

Buffer::Buffer(Buffer&& other) noexcept
  : storage_(std::move(other.storage_)),
    data_(std::exchange(other.data_, nullptr)),
    size_(std::exchange(other.size_, 0)),
    compression_(std::exchange(other.compression_, Compression::NONE)),
    metadata_(std::exchange(other.metadata_, std::nullopt)),
    mr_(other.mr_)
{
}

Buffer& Buffer::operator=(Buffer&& other) noexcept
{
  if (this != &other) {
    storage_     = std::move(other.storage_);
    data_        = std::exchange(other.data_, nullptr);
    size_        = std::exchange(other.size_, 0);
    compression_ = std::exchange(other.compression_, Compression::NONE);
    metadata_    = std::exchange(other.metadata_, std::nullopt);
    mr_          = other.mr_;
  }
  return *this;
}

Buffer Buffer::copy(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) const
{
  if (empty()) { return Buffer{}; }
  std::unique_ptr<rmm::device_buffer> storage =
    std::make_unique<rmm::device_buffer>(data_, size_, stream, mr);
  return Buffer{std::move(storage), compression_, metadata_};
}

std::unique_ptr<rmm::device_buffer> Buffer::release()
{
  DBCOMPILER_EXPECTS(storage_ != nullptr, "Buffer::release() requires an owning buffer");
  data_        = nullptr;
  size_        = 0;
  compression_ = Compression::NONE;
  metadata_.reset();
  return std::move(storage_);
}

}  // namespace dbcompiler
