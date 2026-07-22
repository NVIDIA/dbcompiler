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

#include <dbcompiler/error.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace dbcompiler {

/// One device-to-device byte copy performed by `batched_memcpy`.
struct DeviceByteCopy {
  void const* src;    ///< Device source pointer (any alignment).
  void* dst;          ///< Device destination pointer (any alignment).
  std::size_t bytes;  ///< Bytes to copy.
};

/**
 * @brief Copies many independent device byte ranges with one `cub::DeviceMemcpy::Batched` call.
 *
 * Sources and destinations may have arbitrary alignment and must not overlap. Zero-byte spans are
 * allowed and skipped.
 *
 * @param[in] copies Copies to perform.
 * @param[in] stream CUDA stream for the uploads and the copy.
 * @param[in] mr     Device memory resource for temporary storage.
 */
void batched_memcpy(std::vector<DeviceByteCopy> const& copies,
                    rmm::cuda_stream_view stream,
                    rmm::device_async_resource_ref mr);

/**
 * @brief Copies host vector data into a newly allocated device uvector.
 *
 * @param[in] host_data Host vector to copy from
 * @param[in] stream CUDA stream used for allocation and async copy
 * @param[in] mr Device memory resource used for allocation.
 *
 * @return Newly allocated device vector containing a copy of `host_data`
 */
template <typename T>
std::unique_ptr<rmm::device_uvector<T>> copy_to_device(std::vector<T> const& host_data,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  auto device_data = std::make_unique<rmm::device_uvector<T>>(host_data.size(), stream, mr);
  if (!host_data.empty()) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(device_data->data(),
                                        host_data.data(),
                                        host_data.size() * sizeof(T),
                                        cudaMemcpyHostToDevice,
                                        stream.value()));
  }
  return device_data;
}

}  // namespace dbcompiler
