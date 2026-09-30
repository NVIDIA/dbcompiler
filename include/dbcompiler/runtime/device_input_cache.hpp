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

#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <condition_variable>
#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace dbcompiler {

class CachedColumnPinSet;
class DeviceInputCache;

namespace detail {

struct DeviceInputCacheEntry;

/// Identifies one cached entry: a catalog partition, one of its columns, and one buffer kind.
/// Buffer kinds of the same column are independent entries so one can become evictable while a
/// sibling remains pinned.
struct DeviceInputCacheKey {
  Table const* partition;
  SizeType column_idx;
  BufferMask buffer;  // one-hot bit mask of one buffer kind

  bool operator==(DeviceInputCacheKey const& other) const = default;
};

struct DeviceInputCacheKeyHash {
  [[nodiscard]] std::size_t operator()(DeviceInputCacheKey const& key) const noexcept;
};

}  // namespace detail

/**
 * @brief RAII pin on one cached device buffer.
 *
 * While a handle is alive its entry cannot be evicted, so `column()` and every buffer reachable
 * from its shadow stay valid. A pin forbids eviction. Reset records the acquiring reader stream so
 * a later eviction can order deallocation behind its work. Hold the handle until nothing can still
 * read the selected buffer.
 *
 * The `DeviceInputCache` that created a non-empty handle must outlive the handle.
 */
class CachedDeviceColumnHandle {
 public:
  CachedDeviceColumnHandle() = default;
  CachedDeviceColumnHandle(CachedDeviceColumnHandle&& other) noexcept;
  CachedDeviceColumnHandle& operator=(CachedDeviceColumnHandle&& other) noexcept;
  CachedDeviceColumnHandle(CachedDeviceColumnHandle const&)            = delete;
  CachedDeviceColumnHandle& operator=(CachedDeviceColumnHandle const&) = delete;
  ~CachedDeviceColumnHandle();

  /// Releases the pin and empties the handle. Safe on an empty handle.
  void reset() noexcept;

  /**
   * @brief The cached shadow of the input column.
   *
   * The selected buffer is a device-resident copy owned by the cache. The rest are the original
   * borrows of the partition's storage, even if they are cached by a different handle. The final
   * column consumed downstream contains all cached buffers.
   *
   * For example, when data and validity are cached:
   * 1. The data entry returns a shadow with cached data.
   * 2. The validity entry returns a shadow with cached validity.
   * 3. The table scan stitches those components into one column containing both cached buffers.
   *
   * @throw LogicError if the handle is empty.
   */
  [[nodiscard]] Column const* column() const;

  /// Device bytes this entry holds, as charged against the cache budget. 0 for an empty handle.
  [[nodiscard]] std::size_t cached_bytes() const noexcept;

  [[nodiscard]] explicit operator bool() const noexcept { return entry_ != nullptr; }

 private:
  friend class CachedColumnPinSet;
  friend class DeviceInputCache;
  CachedDeviceColumnHandle(DeviceInputCache* cache,
                           detail::DeviceInputCacheEntry* entry,
                           rmm::cuda_stream_view stream) noexcept
    : cache_(cache), entry_(entry), stream_(stream)
  {
  }

  DeviceInputCache* cache_              = nullptr;
  detail::DeviceInputCacheEntry* entry_ = nullptr;
  rmm::cuda_stream_view stream_{};
};

/// Configuration of a `DeviceInputCache`.
struct DeviceInputCacheConfig {
  /**
   * @brief Hard limit on resident cache bytes. 0 means unlimited.
   *
   * Before admitting an entry, the cache evicts unpinned entries in LRU order. If the entry still
   * would not fit, `get_or_copy` returns an empty handle (zero-copy). Existing entries and cache
   * hits remain valid even when pinned bytes leave no room for another entry.
   *
   * Keeping the budget below the device-pool size reserves capacity for query scratch. An unlimited
   * cache relies on the allocation-failure callback alone to reclaim that capacity.
   */
  std::size_t budget_bytes = 0;

  /**
   * @brief Minimum bytes reclaimed after an allocation failure. 0 uses the failed request size.
   *
   * The cache evicts at least the larger of this value and the failed allocation size before the
   * allocator retries. A larger floor amortizes expensive out-of-memory probes when scratch grows
   * through several large allocations.
   */
  std::size_t minimum_failure_eviction_bytes = 0;
};

/// Cumulative cache activity and current occupancy.
struct DeviceInputCacheStats {
  std::size_t hits           = 0;  ///< Buffer requests served by an existing entry.
  std::size_t misses         = 0;  ///< Buffer requests that created a cache entry.
  std::size_t evictions      = 0;  ///< Entries removed from the cache.
  std::size_t fallbacks      = 0;  ///< Copies rejected by the budget or allocator.
  std::size_t resident_bytes = 0;  ///< Device bytes currently held by entries.
  std::size_t num_entries    = 0;  ///< Entries currently held.
};

/**
 * @brief Thread-safe cache of selected input-column buffers in device memory.
 *
 * Each entry is keyed by partition, column, and buffer kind. Its shadow column owns the selected
 * device copy and borrows its other buffers from the immutable catalog partition. Bind one memory
 * resource before using the cache. The memory resource must outlive the cache.
 *
 * Pins prevent eviction. The byte budget and allocation-failure callback evict unpinned entries in
 * LRU order. If the cache budget rejects a copy or its device-memory allocation fails,
 * `get_or_copy` returns an empty handle so the caller can use the original buffer, usually
 * host-resident through zero-copy.
 *
 * Concurrent requests share one copy. CUDA events order readers that use a different stream. A
 * partition must remain alive until its entries have been removed with `invalidate_partitions` or
 * the cache itself is destroyed.
 */
class DeviceInputCache {
 public:
  explicit DeviceInputCache(DeviceInputCacheConfig config = {});
  ~DeviceInputCache();
  DeviceInputCache(DeviceInputCache const&)            = delete;
  DeviceInputCache& operator=(DeviceInputCache const&) = delete;

  /**
   * @brief Binds the device memory resource used by every cache entry.
   *
   * Call this exactly once before requesting entries or using the cache in query execution. The
   * cache does not own `mr`, which must outlive it.
   *
   * @throw LogicError if a memory resource is already bound.
   */
  void bind_memory_resource(rmm::device_async_resource_ref mr);

  /// Returns whether this cache is bound to a resource equivalent to `mr`. False before binding.
  [[nodiscard]] bool is_bound_to(rmm::device_async_resource_ref mr) const;

  /**
   * @brief Pins a device-resident copy of one partition-column buffer.
   *
   * `buffer` must be exactly one of `data_buffer`, `varlen_buffer`, `pos_list_buffer`, or
   * `validity_buffer`. A miss copies that buffer into the bound memory resource on `stream`. The
   * result is empty if the buffer is already on `stream`'s GPU, would exceed the cache budget,
   * cannot be allocated, or no storage exists for the selected buffer kind.
   *
   * @param[in] partition  Catalog partition holding the column. Must outlive its cache entries.
   * @param[in] column_idx Index of the column within `partition`.
   * @param[in] buffer     One buffer kind to make device-resident.
   * @param[in] stream     CUDA stream used for the copies.
   *
   * @return A handle pinning the shadow column, or an empty handle when no copy was made.
   *
   * @throw LogicError if no memory resource is bound or the partition, column, or buffer is
   * invalid.
   */
  [[nodiscard]] CachedDeviceColumnHandle get_or_copy(Table const* partition,
                                                     SizeType column_idx,
                                                     BufferMask buffer,
                                                     rmm::cuda_stream_view stream);

  /**
   * @brief Reclaims cache entries after a device allocation failure.
   *
   * Evicts least-recently-used unpinned entries until their charged bytes reach
   * `max(bytes, config.minimum_failure_eviction_bytes)`, or until nothing evictable remains.
   *
   * @param[in] bytes Size of the failed allocation.
   *
   * @return `true` if at least one entry was destroyed and the allocation should be retried.
   */
  [[nodiscard]] bool handle_allocation_failure(std::size_t bytes);

  /**
   * @brief Destroys cache entries that refer to any of the given catalog partitions.
   *
   * Entries for other partitions are left unchanged. If a matching entry is pinned or still being
   * populated, this returns false without destroying any matching entry. The caller must keep every
   * partition alive until this returns true.
   *
   * @param[in] partitions Catalog partitions whose entries must be invalidated.
   *
   * @return `true` if every matching entry was destroyed, or `false` if one could not be destroyed.
   *
   * @throw LogicError if `partitions` contains a null pointer.
   */
  [[nodiscard]] bool invalidate_partitions(std::span<Table const* const> partitions);

  /// Destroys every unpinned entry. Pinned entries are left alone.
  void clear();

  /// Returns a snapshot of the cache counters.
  [[nodiscard]] DeviceInputCacheStats stats() const;

 private:
  friend class CachedDeviceColumnHandle;
  friend class CompiledQuery;

  // The compatibility driver retires its workers after a run. Keep cached allocations on the
  // caller's longer-lived stream. Reader events remain available for eviction ordering.
  void retarget_unpinned_entries(rmm::cuda_stream_view stream) noexcept;

  /// Drops the pin a handle holds on `entry` after ordering release behind work on `stream`.
  void release_pin(detail::DeviceInputCacheEntry* entry, rmm::cuda_stream_view stream) noexcept;

  /// Destroys `entry`, which must be ready and unpinned. Must be called with `mutex_` held.
  void destroy_entry(detail::DeviceInputCacheEntry* entry);

  /// Evicts at least `bytes` of unpinned entries. Must be called with `mutex_` held.
  [[nodiscard]] bool evict_at_least(std::size_t bytes);

  /// Makes room for `incoming_bytes` without exceeding the budget. Returns false without evicting
  /// anything when admission is impossible. Must be called with `mutex_` held.
  [[nodiscard]] bool evict_for_budget(std::size_t incoming_bytes);

  DeviceInputCacheConfig const config_;

  mutable std::mutex mutex_;
  std::optional<rmm::device_async_resource_ref> mr_;
  // `ready_cv_` is signaled when a loading entry becomes ready or fails.
  // We use a single condition variable here, so a notification for entry B can wake a thread
  // waiting for entry A. A per-entry condition variable could reduce unnecessary wakeups, but
  // safely managing its lifetime is more complex. Going with the simpler solution for now.
  std::condition_variable ready_cv_;
  std::unordered_map<detail::DeviceInputCacheKey,
                     std::unique_ptr<detail::DeviceInputCacheEntry>,
                     detail::DeviceInputCacheKeyHash>
    entries_;
  std::list<detail::DeviceInputCacheEntry*> lru_;  ///< Ready entries, least recently used first.
  std::size_t resident_bytes_ = 0;
  std::size_t hits_           = 0;
  std::size_t misses_         = 0;
  std::size_t evictions_      = 0;
  std::size_t fallbacks_      = 0;
};

/**
 * @brief Allocator callback that evicts unpinned cache entries.
 *
 * `cache` must point to a `DeviceInputCache`. Returns whether the allocator should retry.
 */
[[nodiscard]] bool evict_on_allocation_failure(std::size_t bytes, void* cache);

/**
 * @brief Thread-safe owner of cache pins grouped by reader stream.
 */
class CachedColumnPinSet {
 public:
  CachedColumnPinSet()                                     = default;
  CachedColumnPinSet(CachedColumnPinSet const&)            = delete;
  CachedColumnPinSet& operator=(CachedColumnPinSet const&) = delete;

  /// Takes ownership of a pin. Empty handles are ignored.
  void add(CachedDeviceColumnHandle handle);

  /// Takes ownership of multiple pins. Empty handles are ignored.
  void add(std::vector<CachedDeviceColumnHandle> handles);

  /// Releases pins acquired on `stream`.
  void release_for_stream(rmm::cuda_stream_view stream) noexcept;

  /// Releases all pins.
  void clear() noexcept;

 private:
  mutable std::mutex mutex_;
  std::unordered_map<cudaStream_t, std::vector<CachedDeviceColumnHandle>> handles_by_stream_;
};

}  // namespace dbcompiler
