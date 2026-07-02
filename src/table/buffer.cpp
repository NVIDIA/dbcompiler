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
               std::optional<CodecHeader> header)
  : storage_(std::move(storage)),
    data_(storage_ ? storage_->data() : nullptr),
    size_(storage_ ? storage_->size() : 0),
    compression_(compression),
    header_(header)
{
}

Buffer::Buffer(void const* data,
               std::size_t size,
               Compression compression,
               std::optional<CodecHeader> header)
  : data_(data), size_(size), compression_(compression), header_(header)
{
  DBCOMPILER_EXPECTS(data != nullptr || size == 0,
                     "Buffer: size must be 0 when the data pointer is null");
}

Buffer Buffer::copy(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) const
{
  if (empty()) { return Buffer{}; }
  std::unique_ptr<rmm::device_buffer> storage =
    std::make_unique<rmm::device_buffer>(data_, size_, stream, mr);
  return Buffer{std::move(storage), compression_, header_};
}

std::unique_ptr<rmm::device_buffer> Buffer::release()
{
  DBCOMPILER_EXPECTS(storage_ != nullptr, "Buffer::release() requires an owning buffer");
  data_ = nullptr;
  size_ = 0;
  return std::move(storage_);
}

}  // namespace dbcompiler
