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

#include <cstddef>
#include <memory>
#include <span>
#include <variant>

namespace dbcompiler {

/// Backend-specific remote address metadata. It does not own the described storage.
class RemoteBufferDescriptor {
 public:
  virtual ~RemoteBufferDescriptor() = default;
};

/// A borrowed allocation descriptor. Local placement must describe the actual allocation.
struct TransferBuffer {
  std::variant<void const*, std::shared_ptr<RemoteBufferDescriptor const>> address;
  std::size_t bytes;
  MemoryLocation location;
};

/// A byte range within a borrowed allocation.
struct BufferRange {
  TransferBuffer buffer;
  std::size_t offset;
  std::size_t bytes;
};

/// Source and writable destination ranges of equal size. Copies must not overlap.
struct BufferCopy {
  BufferRange source;
  BufferRange destination;
};

enum class TransferStatus { pending, succeeded, failed };

/// Completion of an execution-context prefix. Never owns the transferred buffers.
class TransferCompletion {
 public:
  virtual ~TransferCompletion()                       = default;
  [[nodiscard]] virtual TransferStatus status() const = 0;
  /// Waits on the host and reports asynchronous failures by throwing.
  virtual void wait() const = 0;
};

/**
 * @brief Orders transfer work and provides completion at caller-chosen boundaries.
 *
 * The caller keeps buffers and execution resources alive until work completes, including after
 * submission failures. A completion can cover several copy submissions. Ordinary same-queue
 * copies need no completion object or host wait per buffer. Destroying a context or completion
 * does not cancel work or make its buffers safe to release.
 */
class TransferContext {
 public:
  virtual ~TransferContext()                                                   = default;
  [[nodiscard]] virtual std::unique_ptr<TransferCompletion> completion() const = 0;
  /// Orders future work after another completion. Does not transfer buffer ownership.
  virtual void wait_on(TransferCompletion const& dependency) const = 0;
  /// Drains this context before its caller releases storage or execution resources.
  virtual void synchronize() const = 0;
};

/**
 * @brief Asynchronously copies borrowed byte ranges without interpreting table representation.
 *
 * Callers allocate destinations and establish producer readiness and destination allocation
 * ordering through the context. They retain source and destination storage through completion.
 * Endpoint dependencies and cache pins provide these lifetimes during query execution.
 * Implementations may submit part of a batch before a backend error. The caller must drain the
 * context on failure as well as success before releasing any ranges that may have been submitted.
 */
class BufferTransport {
 public:
  virtual ~BufferTransport()                                    = default;
  virtual void copy_async(std::span<BufferCopy const> copies,
                          TransferContext const& context) const = 0;
};

}  // namespace dbcompiler
