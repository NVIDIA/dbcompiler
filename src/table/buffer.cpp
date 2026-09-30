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
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/utilities/device.hpp>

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
  if (empty()) { return {}; }
  CUDATransport const transport;
  CUDATransferContext const context{stream};
  return copy(stream, mr, transport, context);
}

Buffer Buffer::copy(rmm::cuda_stream_view stream,
                    rmm::device_async_resource_ref mr,
                    BufferTransport const& transport,
                    TransferContext const& context) const
{
  if (empty()) { return {}; }
  Buffer destination{std::make_unique<rmm::device_buffer>(size_, stream, mr)};
  BufferCopy const request{
    {{data_, size_, location_}, 0, size_},
    {{destination.data(), destination.size(), destination.location()}, 0, size_}};
  try {
    transport.copy_async(std::span{&request, 1}, context);
  } catch (...) {
    // This frame owns the destination. Drain a partially submitted copy before releasing it.
    try {
      context.synchronize();
    } catch (...) {
    }
    throw;
  }
  return destination;
}

void Buffer::order_release_after(rmm::cuda_stream_view stream)
{
  if (!storage_ || empty()) { return; }
  CUDATransferContext const reader{stream};
  if (location_.kind() == MemoryLocation::Kind::host) {
    // Host resources may deallocate synchronously or bind free-list events to the allocating GPU.
    // Catalog and cache input views take the borrowed path and do not synchronize here.
    reader.synchronize();
  } else if (location_.device_id() == reader.device()) {
    storage_->set_stream(stream);
  } else {
    auto completed = reader.completion();
    CUDATransferContext const owner{*location_.device_id(), storage_->stream()};
    owner.wait_on(*completed);
  }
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
