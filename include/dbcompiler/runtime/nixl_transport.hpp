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
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Describes a buffer that a NIXL agent in another process has registered.
 *
 * A process that owns a buffer publishes its descriptor so that a reader in another process can
 * copy the buffer with NIXLAgent::read_async without holding a pointer to it. The address is
 * meaningful only in the owning process. A descriptor does not keep the storage alive: the owner
 * retains the buffer until every reader has finished with it.
 */
class NIXLBufferDescriptor final {
 public:
  enum class MemoryKind : std::uint8_t { host, device };

  /**
   * @param agent_name     Name of the agent that registered the buffer.
   * @param address        Address of the buffer in the owning process.
   * @param bytes          Size of the buffer.
   * @param memory_kind    Whether the buffer is host or device memory.
   * @param device_ordinal CUDA ordinal of the buffer's GPU in the owning process. Zero for host
   *                       memory.
   */
  NIXLBufferDescriptor(std::string agent_name,
                       std::uint64_t address,
                       std::size_t bytes,
                       MemoryKind memory_kind,
                       int device_ordinal);

  [[nodiscard]] std::string const& agent_name() const { return agent_name_; }
  [[nodiscard]] std::uint64_t address() const { return address_; }
  [[nodiscard]] std::size_t bytes() const { return bytes_; }
  [[nodiscard]] MemoryKind memory_kind() const { return memory_kind_; }
  [[nodiscard]] int device_ordinal() const { return device_ordinal_; }

  /**
   * @brief Appends this descriptor's encoding to `output`.
   *
   * The encoding uses the host's byte order, which every process of one cluster shares.
   */
  void serialize(std::vector<std::byte>& output) const;

  /**
   * @brief Decodes the descriptor at the front of `input` and advances `input` past it.
   *
   * @throw LogicError if `input` ends early or holds an invalid memory kind.
   */
  [[nodiscard]] static NIXLBufferDescriptor deserialize(std::span<std::byte const>& input);

  bool operator==(NIXLBufferDescriptor const& other) const;

 private:
  std::string agent_name_;
  std::uint64_t address_;
  std::size_t bytes_;
  MemoryKind memory_kind_;
  int device_ordinal_;
};

/**
 * @brief One read of `bytes` bytes, starting `source_offset` bytes into a peer's buffer.
 *
 * The destination lies inside memory registered with the reading agent.
 */
struct NIXLRead {
  /// Buffer in the peer's process. Read only during NIXLAgent::read_async.
  NIXLBufferDescriptor const& source;
  std::size_t source_offset;
  void* destination;
  MemoryLocation destination_location;
  std::size_t bytes;
};

enum class NIXLReadStatus { pending, succeeded, failed };

/**
 * @brief Completion of the reads that one NIXLAgent::read_async call posted.
 *
 * It is observed on the host and is not ordered with CUDA streams. A caller that hands a read's
 * destination to GPU work first waits for the completion on the host. It owns neither the buffers
 * that the reads touch nor the agent that posted them.
 *
 * Copies of a completion share its reads. Destroying the last copy waits for every read that is
 * still in flight, because NIXL cancels a request that is released while it is still active.
 */
class NIXLCompletion {
 public:
  [[nodiscard]] NIXLReadStatus status() const;

  /**
   * @brief Waits on the host until every read has finished.
   *
   * @throw NIXLError if a read failed.
   */
  void wait() const;

 private:
  friend class NIXLAgent;
  struct Reads;
  explicit NIXLCompletion(std::shared_ptr<Reads const> reads) : reads_{std::move(reads)} {}
  std::shared_ptr<Reads const> reads_;
};

/**
 * @brief The NIXL endpoint of one process, which registers memory and reads from peer processes.
 *
 * Memory must be registered before a transfer touches it. Registration pins pages and costs
 * milliseconds, so callers register whole pools once and every buffer allocated from them is then
 * usable by transfers.
 *
 * Processes find each other by exchanging metadata blobs outside NIXL. Each process registers its
 * memory, publishes local_metadata(), and loads every peer's blob with load_remote_metadata()
 * before reading from that peer.
 *
 * The agent runs NIXL's progress thread and allows several threads to read at once. Destroying it
 * deregisters its memory and forgets peer metadata, so every read it posted must have finished
 * first: wait for or destroy each completion before destroying the agent.
 */
class NIXLAgent {
 public:
  /**
   * @brief Creates the agent and initializes NIXL backends in the given order.
   *
   * @param name     Name that identifies this agent to its peers. It must be unique among the
   *                 processes that exchange metadata.
   * @param backends NIXL backend names, such as "UCX" or "LIBFABRIC". NIXL chooses among the
   *                 initialized backends for each transfer.
   * @param num_ucx_workers Communication workers that the UCX backend creates. Concurrent read
   *                        batches use different workers until there are more batches than
   *                        workers, and then share them, so pass the number of batches that may be
   *                        in progress at once. Other backends ignore it. Must be positive.
   * @throw NIXLError if a backend is unavailable or fails to initialize.
   */
  NIXLAgent(std::string name,
            std::span<std::string const> backends,
            std::size_t num_ucx_workers = 1);
  ~NIXLAgent();
  NIXLAgent(NIXLAgent const&)            = delete;
  NIXLAgent& operator=(NIXLAgent const&) = delete;

  [[nodiscard]] std::string const& name() const;

  /**
   * @brief Registers `[base, base + bytes)` with every backend that supports its memory kind.
   *
   * Peers see the registration only in metadata published afterwards.
   *
   * @throw LogicError if the range is empty, has no placement, or overlaps a registered range.
   * @throw NIXLError if no backend can register the memory.
   */
  void register_memory(void const* base, std::size_t bytes, MemoryLocation location);

  /**
   * @brief Describes a nonempty range of registered memory so that a peer can read it.
   *
   * @throw LogicError if the range is empty or not inside one registered range.
   */
  [[nodiscard]] NIXLBufferDescriptor describe(void const* address, std::size_t bytes) const;

  /**
   * @brief Returns the opaque metadata blob that lets a peer read this agent's registered memory.
   */
  [[nodiscard]] std::string local_metadata() const;

  /**
   * @brief Loads a peer's metadata blob and returns the peer's agent name.
   *
   * @throw NIXLError if the blob cannot be loaded.
   */
  std::string load_remote_metadata(std::string const& metadata);

  /**
   * @brief Forgets a peer's metadata. Every read from that peer must have completed.
   */
  void invalidate_remote_metadata(std::string const& agent_name);

  /**
   * @brief Posts reads from peers' registered buffers into memory registered with this agent.
   *
   * Every source comes from a peer whose metadata this agent has loaded. Copies between buffers of
   * this process use copy_buffers_async instead.
   *
   * The call validates the whole batch and creates its transfer requests before it posts any of
   * them, so an invalid read throws before data moves. It posts one read request per combination
   * of peer, source memory kind, and destination memory kind. If NIXL fails to post a request,
   * the call prints the error and aborts the process. NIXL may already have started some of that
   * request's reads and gives no way to wait for them, so no cleanup could safely free their
   * destinations.
   *
   * NIXL posts reads from the host, so stream order does not protect a destination. A destination
   * allocated on a stream must be ready, for example by synchronizing that stream, before the read
   * that fills it is posted.
   *
   * @return The completion of the batch. Wait for it or destroy it before destroying the agent.
   * @throw LogicError if a read extends past its source buffer, a nonempty read has no
   *        destination or placement, or an address range overflows.
   * @throw NIXLError if NIXL rejects a request, for example because a range is not registered.
   */
  [[nodiscard]] NIXLCompletion read_async(std::span<NIXLRead const> reads) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dbcompiler
