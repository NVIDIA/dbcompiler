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

#include <dbcompiler/io/nvcomp_parquet.hpp>

#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace dbcompiler::io {

class IOCache;

namespace detail {
struct IOCacheColumnChunkEntry;
/// One file's cached column chunks, keyed by their offset in that file.
using IOCacheFileChunks =
  std::unordered_map<std::int64_t, std::unique_ptr<IOCacheColumnChunkEntry>>;
}  // namespace detail

/**
 * @brief RAII pin on one cached column chunk's pinned host bytes.
 *
 * While a handle is alive its entry cannot be evicted, so the pinned bytes stay valid for host
 * reads and as the source of H2D copies. Release the handle only after every device access of the
 * bytes is covered by a stream synchronization.
 */
class CachedColumnChunkHandle {
 public:
  CachedColumnChunkHandle() = default;
  CachedColumnChunkHandle(CachedColumnChunkHandle&& other) noexcept;
  CachedColumnChunkHandle& operator=(CachedColumnChunkHandle&& other) noexcept;
  CachedColumnChunkHandle(CachedColumnChunkHandle const&)            = delete;
  CachedColumnChunkHandle& operator=(CachedColumnChunkHandle const&) = delete;
  ~CachedColumnChunkHandle();

  /// Releases the pin and empties the handle. Safe on an empty handle.
  void reset() noexcept;

  /// First byte of the cached column chunk. The handle must not be empty.
  [[nodiscard]] std::uint8_t const* data() const;

  /// Byte size of the cached column chunk. The handle must not be empty.
  [[nodiscard]] std::size_t size() const;

  [[nodiscard]] explicit operator bool() const noexcept { return entry_ != nullptr; }

 private:
  friend class IOCache;
  CachedColumnChunkHandle(IOCache* cache, detail::IOCacheColumnChunkEntry* entry) noexcept
    : cache_(cache), entry_(entry)
  {
  }

  IOCache* cache_                         = nullptr;
  detail::IOCacheColumnChunkEntry* entry_ = nullptr;
};

/// Configuration of an `IOCache`.
struct IOCacheConfig {
  /// Eviction threshold in bytes of retained chunk allocations. 0 means unlimited. The budget is
  /// soft: entries pinned by live handles are never evicted, so concurrent scans may overshoot it
  /// by their working set.
  std::size_t budget_bytes = std::size_t{48} << 30;
  /// Initial size of the pinned pool backing the entries; the pool grows on demand past it.
  std::size_t initial_pool_bytes = std::size_t{8} << 30;
  /// Load cache misses with O_DIRECT instead of buffered pread. Bypasses the OS page cache
  /// entirely, avoiding double-buffering of the dataset in host memory, but every fresh process
  /// then reads from the physical device even when the page cache is warm. Requires files whose
  /// column chunks are `column_chunk_file_alignment`-aligned (the current parquet_writer
  /// guarantees this). Chunks at unaligned offsets are rejected with LogicError.
  bool direct_io = false;
};

/**
 * @brief Thread-safe I/O cache of NVCOMP-parquet column chunks.
 *
 * Retains whole compressed column chunks, byte-identical to their on-disk form, in pinned host
 * memory keyed by (file path, chunk offset). A hit skips the disk read and feeds the H2D copy
 * straight from the retained bytes. Entries can also memoize the chunk's parsed page/framing layout
 * so repeated scans skip host-side parsing.
 *
 * Backing files are assumed immutable for the cache's lifetime; there is no invalidation. Chunks
 * are evicted least-recently-used once the byte budget is exceeded, skipping entries pinned by
 * live handles. Concurrent requests for the same chunk are deduplicated: one caller loads while
 * the others wait for the entry to become ready. All methods are thread-safe.
 */
class IOCache {
 public:
  explicit IOCache(IOCacheConfig config);
  /// Uses externally owned staging storage, which must outlive this cache and its handles.
  IOCache(IOCacheConfig config, rmm::host_device_async_resource_ref staging_mr);
  ~IOCache();
  IOCache(IOCache const&)            = delete;
  IOCache& operator=(IOCache const&) = delete;

  /**
   * @brief Returns a handle pinning the column chunk at `offset` in `path`, loading it on miss.
   *
   * The first request for a chunk opens the file and reads the chunk into a retained pinned buffer;
   * later requests return the same bytes without touching the disk. Concurrent requests for a chunk
   * being loaded block until it is ready.
   *
   * @param[in] path   Backing file. Assumed not to change for the cache's lifetime.
   * @param[in] offset Absolute file offset of the chunk's first page.
   * @param[in] bytes  Chunk size (`total_compressed_size`); must be nonzero and match the size
   *                   of any cached entry for the same chunk.
   *
   * @return Handle pinning the chunk's bytes.
   *
   * @throw SystemError if the file cannot be opened or the read fails.
   * @throw LogicError if `bytes` disagrees with an existing entry for the chunk.
   */
  [[nodiscard]] CachedColumnChunkHandle get_chunk(std::string const& path,
                                                  std::int64_t offset,
                                                  std::size_t bytes);

  /**
   * @brief Returns the column chunk's memoized parsed layout.
   *
   * Parsing runs without the cache lock and may run concurrently in racing callers. The first
   * completed result is kept, the rest discarded.
   *
   * @param[in] chunk Handle from `get_chunk` on this cache; must not be empty.
   *
   * @return The memoized layout.
   *
   * @throw NotImplementedError when built without NVCOMP-Parquet support.
   */
  [[nodiscard]] std::shared_ptr<ParquetColumnChunkLayout const> chunk_layout(
    CachedColumnChunkHandle const& chunk);

  /// Bytes of retained chunk allocations currently counted against the budget.
  [[nodiscard]] std::size_t cached_bytes() const;

  /// The pinned pool backing the cache entries.
  [[nodiscard]] rmm::host_device_async_resource_ref pinned_resource() { return staging_mr_; }

 private:
  friend class CachedColumnChunkHandle;

  /// Drops the pin a handle holds on `entry`.
  void release_pin(detail::IOCacheColumnChunkEntry* entry) noexcept;

  /// Evicts unpinned entries, least recently used first, until `incoming_bytes` more fit in the
  /// budget or nothing evictable remains. Must be called with `mutex_` held.
  void evict_unpinned(std::size_t incoming_bytes);

  IOCacheConfig const config_;

  // Entries return their buffers through `staging_mr_`. `files_` is declared later and is therefore
  // destroyed before the owned pool, while an external staging resource must outlive this cache.
  std::unique_ptr<rmm::mr::pinned_host_memory_resource> pinned_mr_;
  std::unique_ptr<rmm::mr::pool_memory_resource<rmm::mr::pinned_host_memory_resource>> pool_;
  rmm::host_device_async_resource_ref staging_mr_;

  mutable std::mutex mutex_;
  std::condition_variable ready_cv_;  ///< Signaled when a loading entry becomes ready or fails.
  std::unordered_map<std::string, detail::IOCacheFileChunks> files_;
  std::list<detail::IOCacheColumnChunkEntry*> lru_;  ///< Ready entries, least recently used first.
  std::size_t total_bytes_ = 0;                      ///< Sum of retained entry allocations.
};

/// Reads cache settings without allocating storage. An empty value means caching is disabled.
[[nodiscard]] std::optional<IOCacheConfig> io_cache_config_from_environment();

/**
 * @brief Process-wide cache instance configured from the environment, or nullptr when disabled.
 *
 * `DBCOMPILER_IO_CACHE=0` disables the cache and this returns nullptr. The default is enabled.
 * `DBCOMPILER_IO_CACHE_BYTES` sets the eviction budget as a byte count with an optional binary
 * K/M/G suffix (e.g. `24g`). 0 means unlimited, which makes a long-running process retain every
 * chunk it reads in pinned host memory.
 * `DBCOMPILER_IO_CACHE_DIRECT=1` loads misses with O_DIRECT.
 *
 * The instance is created on first use and deliberately leaked so retained buffers never deallocate
 * during static teardown.
 */
[[nodiscard]] IOCache* io_cache();

}  // namespace dbcompiler::io
