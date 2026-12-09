/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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
 * `destination_offset`. A GPU destination must be on the stream's GPU. A copy from a local GPU
 * to host memory uses a stream on the source GPU. Copies between local GPUs require peer access.
 * If the source belongs to a CUDA memory pool, the pool must also grant the stream's GPU access.
 * GPURuntime::create_group grants that access between all GPUs of a group.
 *
 * An imported FABRIC mapping is a read-only source. Copies from it to host memory or local GPU
 * memory use a stream on a local GPU that has read access to the mapping.
 *
 * The caller must ensure that source writes and destination allocation complete before the copy
 * begins. For an imported FABRIC mapping, the publishing rank must make its writes visible to the
 * receiver before the copy begins. The receiver's stream orders the copy with local work on that
 * stream. Both allocations must remain valid until the copy completes. A call that throws has
 * enqueued nothing.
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
 * @throw LogicError if a nonempty copy targets an imported FABRIC mapping.
 * @throw NotImplementedError if a copy between local GPUs requires unsupported peer access.
 * @throw CUDAError if CUDA rejects the copy.
 */
void copy_buffers_async(TransferBuffer const& source,
                        std::size_t source_offset,
                        TransferBuffer const& destination,
                        std::size_t destination_offset,
                        std::size_t bytes,
                        cuda::stream_ref stream);

}  // namespace dbcompiler
