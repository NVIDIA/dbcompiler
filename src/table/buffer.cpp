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

Buffer::Buffer(std::unique_ptr<rmm::device_buffer> storage)
  : storage_(std::move(storage)),
    data_(storage_ ? storage_->data() : nullptr),
    size_(storage_ ? storage_->size() : 0),
    mr_(storage_ ? storage_->memory_resource() : rmm::mr::get_current_device_resource_ref()),
    location_(pointer_memory_location(data_))
{
}

Buffer::Buffer(std::unique_ptr<rmm::device_buffer> storage, MemoryLocation location)
  : storage_(std::move(storage)),
    data_(storage_ ? storage_->data() : nullptr),
    size_(storage_ ? storage_->size() : 0),
    mr_(storage_ ? storage_->memory_resource() : rmm::mr::get_current_device_resource_ref()),
    location_(data_ ? location : MemoryLocation{})
{
  DBCOMPILER_EXPECTS(data_ == nullptr || location_.kind() != MemoryLocation::Kind::empty,
                     "Buffer: nonempty storage requires a location");
}

Buffer::Buffer(void const* data, std::size_t size, rmm::device_async_resource_ref mr)
  : Buffer(data, size, mr, pointer_memory_location(data))
{
}

Buffer::Buffer(void const* data,
               std::size_t size,
               rmm::device_async_resource_ref mr,
               MemoryLocation location)
  : data_(data), size_(size), mr_(mr), location_(data ? location : MemoryLocation{})
{
  DBCOMPILER_EXPECTS(data != nullptr || size == 0,
                     "Buffer: size must be 0 when the data pointer is null");
  DBCOMPILER_EXPECTS(data == nullptr || location_.kind() != MemoryLocation::Kind::empty,
                     "Buffer: nonempty storage requires a location");
}

// Moving ownership also clears the source's view and placement.
Buffer::Buffer(Buffer&& other) noexcept
  : storage_(std::move(other.storage_)),
    data_(std::exchange(other.data_, nullptr)),
    size_(std::exchange(other.size_, 0)),
    mr_(other.mr_),
    location_(std::exchange(other.location_, MemoryLocation{}))
{
}

Buffer& Buffer::operator=(Buffer&& other) noexcept
{
  if (this != &other) {
    storage_  = std::move(other.storage_);
    data_     = std::exchange(other.data_, nullptr);
    size_     = std::exchange(other.size_, 0);
    mr_       = other.mr_;
    location_ = std::exchange(other.location_, MemoryLocation{});
  }
  return *this;
}

Buffer Buffer::view() const { return Buffer{data_, size_, mr_, location_}; }

Buffer Buffer::slice(std::size_t offset, std::size_t bytes) const
{
  DBCOMPILER_EXPECTS(offset <= size_ && bytes <= size_ - offset,
                     "Buffer::slice: range exceeds buffer size");
  if (bytes == 0) { return {}; }
  return Buffer{static_cast<std::byte const*>(data_) + offset, bytes, mr_, location_};
}

Buffer Buffer::copy(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) const
{
  if (empty()) { return Buffer{}; }
  std::unique_ptr<rmm::device_buffer> storage =
    std::make_unique<rmm::device_buffer>(data_, size_, stream, mr);
  return Buffer{std::move(storage)};
}

std::unique_ptr<rmm::device_buffer> Buffer::release()
{
  DBCOMPILER_EXPECTS(storage_ != nullptr, "Buffer::release() requires an owning buffer");
  data_     = nullptr;
  size_     = 0;
  location_ = {};
  return std::move(storage_);
}

}  // namespace dbcompiler
