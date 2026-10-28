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

#include <cuda/stream_ref>

#include <cstddef>

namespace dbcompiler {

/// A borrowed allocation. `bytes` and `location` describe the whole allocation.
struct TransferBuffer {
  void const* address;
  std::size_t bytes;
  MemoryLocation location;
};

/**
 * @brief Enqueues a copy of `bytes` bytes between two borrowed allocations on a CUDA stream.
 *
 * The copy reads `source` from `source_offset` and writes `destination` from
 * `destination_offset`. It runs on the stream's GPU. A device destination must be on that GPU, and
 * a copy from GPU memory into host memory runs on a stream of the source GPU. A source on another
 * GPU must be readable from the stream's GPU: the two GPUs must be peer-capable, and a source
 * allocated from a CUDA memory pool must come from a pool that grants the stream's GPU access.
 * GPURuntime::create_group grants that access between all GPUs of a group.
 *
 * Stream order is the only synchronization. The caller enqueues the work that writes the source
 * and allocates the destination before the copy, and keeps both alive until the stream has
 * finished the copy. A call that throws has enqueued nothing.
 *
 * @param[in] source             Allocation to read.
 * @param[in] source_offset      Offset of the first byte to read.
 * @param[in] destination        Allocation to write.
 * @param[in] destination_offset Offset of the first byte to write.
 * @param[in] bytes              Number of bytes to copy. Zero copies nothing.
 * @param[in] stream             Stream that orders the copy.
 *
 * @throw LogicError if a range exceeds its allocation, a nonempty copy lacks storage or placement,
 *        the two ranges overlap, the destination is not on the stream's GPU, or the source's memory
 *        pool does not grant the stream's GPU access.
 * @throw NotImplementedError if the copy crosses GPUs that are not peer-capable.
 * @throw CUDAError if CUDA rejects the copy.
 */
void copy_buffers_async(TransferBuffer const& source,
                        std::size_t source_offset,
                        TransferBuffer const& destination,
                        std::size_t destination_offset,
                        std::size_t bytes,
                        cuda::stream_ref stream);

}  // namespace dbcompiler
