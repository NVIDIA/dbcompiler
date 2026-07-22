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
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_buffer.hpp>

#include <cub/device/device_memcpy.cuh>

#include <cstdint>

namespace dbcompiler {

void batched_memcpy(std::vector<DeviceByteCopy> const& copies,
                    rmm::cuda_stream_view stream,
                    rmm::device_async_resource_ref mr)
{
  std::vector<void const*> src_ptrs;
  std::vector<void*> dst_ptrs;
  std::vector<std::size_t> copy_bytes;
  src_ptrs.reserve(copies.size());
  dst_ptrs.reserve(copies.size());
  copy_bytes.reserve(copies.size());
  for (DeviceByteCopy const& copy : copies) {
    // Zero-byte copies are dropped here to keep the interface contract independent of how CUB
    // treats empty buffers.
    if (copy.bytes == 0) { continue; }
    src_ptrs.push_back(copy.src);
    dst_ptrs.push_back(copy.dst);
    copy_bytes.push_back(copy.bytes);
  }
  if (src_ptrs.empty()) { return; }

  auto device_src_ptrs   = copy_to_device(src_ptrs, stream, mr);
  auto device_dst_ptrs   = copy_to_device(dst_ptrs, stream, mr);
  auto device_copy_bytes = copy_to_device(copy_bytes, stream, mr);
  auto const num_copies  = static_cast<std::uint32_t>(src_ptrs.size());

  std::size_t temp_bytes = 0;
  DBCOMPILER_CUDA_TRY(cub::DeviceMemcpy::Batched(nullptr,
                                                 temp_bytes,
                                                 device_src_ptrs->data(),
                                                 device_dst_ptrs->data(),
                                                 device_copy_bytes->data(),
                                                 num_copies,
                                                 stream.value()));
  rmm::device_buffer temp(temp_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cub::DeviceMemcpy::Batched(temp.data(),
                                                 temp_bytes,
                                                 device_src_ptrs->data(),
                                                 device_dst_ptrs->data(),
                                                 device_copy_bytes->data(),
                                                 num_copies,
                                                 stream.value()));
}

}  // namespace dbcompiler
