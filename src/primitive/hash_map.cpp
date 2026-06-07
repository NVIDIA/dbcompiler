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
#include <dbcompiler/primitive/hash_map.hpp>

#include <cuda_runtime.h>

#include <cstddef>

namespace dbcompiler::hash_map {

std::unique_ptr<rmm::device_uvector<Slot>> alloc_init_hash_map(SizeType capacity,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr)
{
  static_assert(empty_slot.hash_value == 0xFFFFu && empty_slot.chunk_idx == 0xFFFFu &&
                  empty_slot.row_idx == 0xFFFFFFFFu,
                "hash_map::empty_slot must remain all-ones for memset initialization");
  auto slots = std::make_unique<rmm::device_uvector<Slot>>(capacity, stream, mr);
  DBCOMPILER_CUDA_TRY(
    cudaMemsetAsync(slots->data(), 0xFF, capacity * sizeof(Slot), stream.value()));
  return slots;
}

}  // namespace dbcompiler::hash_map
