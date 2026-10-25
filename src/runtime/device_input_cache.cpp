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
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/utilities/cuda_event.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <unordered_set>
#include <utility>

namespace dbcompiler {
namespace detail {

/**
 * @brief Release bookkeeping shared by every handle that reads an entry on one CUDA stream.
 *
 * An entry stores one state per unique reader stream, not per handle. Handles on the same stream
 * reuse `release_event`.
 */
struct ReaderStreamState {
  cudaStream_t stream = nullptr;
  CudaEvent release_event;
};

/**
 * @brief Cached copy of one column buffer.
 *
 * After `ready` is set, `shadow` and `ready_event` are immutable. The cache mutex protects
 * release bookkeeping and the owning buffer's deallocation stream.
 */
struct DeviceInputCacheEntry {
  DeviceInputCacheKey key{};
  std::unique_ptr<Column> shadow;  ///< View with the selected buffer copied.
  std::size_t charged_bytes = 0;
  BufferMask copied_buffer  = static_cast<BufferMask>(0);
  bool ready                = false;
  int pin_count             = 0;  ///< Positive entries cannot be evicted.
  cudaStream_t copy_stream  = nullptr;
  CudaEvent ready_event;  ///< Signals completion of the copy.
  /// Stream selected for deallocation by the last released handle.
  cudaStream_t deallocation_stream = nullptr;
  /// One release event per reader stream.
  std::vector<ReaderStreamState> reader_streams;
  std::list<DeviceInputCacheEntry*>::iterator lru_pos;  ///< Valid after `ready`.
};

std::size_t DeviceInputCacheKeyHash::operator()(DeviceInputCacheKey const& key) const noexcept
{
  std::size_t const partition_hash = std::hash<void const*>{}(key.partition);
  std::size_t const column_hash    = std::hash<SizeType>{}(key.column_idx);
  std::size_t const buffer_hash    = static_cast<std::size_t>(key.buffer);
  // Mix the correlated fields instead of XORing them directly.
  std::size_t hash = partition_hash;
  hash ^= column_hash + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  hash ^= buffer_hash + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  return hash;
}

}  // namespace detail

namespace {

struct RelocationFootprint {
  std::size_t bytes        = 0;
  BufferMask copied_buffer = static_cast<BufferMask>(0);
};

[[nodiscard]] bool is_supported_buffer(BufferMask buffer)
{
  std::uint8_t const buffer_bits = static_cast<std::uint8_t>(buffer);
  std::uint8_t const valid_bits  = static_cast<std::uint8_t>(all_buffers);
  // buffer_bits != 0: rejects an empty mask.
  // (buffer_bits & (buffer_bits - 1)) == 0: requires exactly one bit to be set.
  // (buffer_bits & ~valid_bits) == 0: rejects bits outside all_buffers.
  // Therefore it accepts only data_buffer, varlen_buffer, pos_list_buffer, or validity_buffer; it
  // rejects combined and unknown masks.
  return buffer_bits != 0 && (buffer_bits & (buffer_bits - 1)) == 0 &&
         (buffer_bits & static_cast<std::uint8_t>(~valid_bits)) == 0;
}

/// Returns the bytes and buffer kind that relocation would copy onto `target`.
[[nodiscard]] RelocationFootprint relocation_footprint(Column const& column,
                                                       BufferMask buffer,
                                                       GPUDeviceId target)
{
  MemoryLocation const target_location = MemoryLocation::device(target);
  switch (buffer) {
    case data_buffer: {
      RelocationFootprint footprint;
      // Encoded data may span allocations with different residency.
      EncodedSequence const& data = column.data_sequence();
      bool copies_data            = false;
      for (unsigned int slot_idx = 0; slot_idx < data.num_slots(); ++slot_idx) {
        Buffer const& slot_buffer = data.slot(slot_idx).buffer;
        if (!slot_buffer.empty() && slot_buffer.location() != target_location) {
          footprint.bytes += slot_buffer.size();
          copies_data = true;
        }
      }
      if (copies_data) { footprint.copied_buffer = data_buffer; }
      return footprint;
    }
    case validity_buffer:
      if (column.validity() != nullptr && column.validity_location() != target_location) {
        return {column.validity_size(), validity_buffer};
      }
      return {};
    case varlen_buffer:
      if (column.varlen() != nullptr && column.varlen_location() != target_location) {
        return {column.varlen_size(), varlen_buffer};
      }
      return {};
    case pos_list_buffer:
      if (column.pos_list() != nullptr && column.pos_list()->location() != target_location) {
        return {column.pos_list()->byte_size(), pos_list_buffer};
      }
      return {};
    default: throw LogicError{"relocation_footprint: unsupported buffer"};
  }
}

/// Ensures `entry` has a reusable event for releases from `stream`.
void register_reader_stream(detail::DeviceInputCacheEntry& entry, cudaStream_t stream)
{
  // If there is already an event for this stream, return early.
  auto const reader_stream =
    std::find_if(entry.reader_streams.begin(),
                 entry.reader_streams.end(),
                 [stream](detail::ReaderStreamState const& item) { return item.stream == stream; });
  if (reader_stream != entry.reader_streams.end()) { return; }

  // No state for this stream yet. Create a new event for this stream.
  entry.reader_streams.push_back(detail::ReaderStreamState{stream, CudaEvent{}});
}

}  // namespace

CachedDeviceColumnHandle::CachedDeviceColumnHandle(CachedDeviceColumnHandle&& other) noexcept
  : cache_(other.cache_), entry_(other.entry_), stream_(other.stream_)
{
  other.cache_  = nullptr;
  other.entry_  = nullptr;
  other.stream_ = cuda::stream_ref{cudaStream_t{nullptr}};
}

CachedDeviceColumnHandle& CachedDeviceColumnHandle::operator=(
  CachedDeviceColumnHandle&& other) noexcept
{
  if (this != &other) {
    reset();
    cache_        = other.cache_;
    entry_        = other.entry_;
    stream_       = other.stream_;
    other.cache_  = nullptr;
    other.entry_  = nullptr;
    other.stream_ = cuda::stream_ref{cudaStream_t{nullptr}};
  }
  return *this;
}

CachedDeviceColumnHandle::~CachedDeviceColumnHandle() { reset(); }

void CachedDeviceColumnHandle::reset() noexcept
{
  if (entry_ != nullptr) { cache_->release_pin(entry_, stream_); }
  cache_  = nullptr;
  entry_  = nullptr;
  stream_ = cuda::stream_ref{cudaStream_t{nullptr}};
}

Column const* CachedDeviceColumnHandle::column() const
{
  DBCOMPILER_EXPECTS(entry_ != nullptr, "CachedDeviceColumnHandle: handle is empty");
  return entry_->shadow.get();
}

std::size_t CachedDeviceColumnHandle::cached_bytes() const noexcept
{ return entry_ != nullptr ? entry_->charged_bytes : 0; }

DeviceInputCache::DeviceInputCache(DeviceInputCacheConfig config) : config_(config) {}

DeviceInputCache::~DeviceInputCache()
{
  // Destroying `entries_` frees each cached buffer on the stream its last released handle selected,
  // without the cross-stream ordering that `destroy_entry` enqueues. Wait on the host instead.
  // Errors are ignored because a destructor must not throw.
  for (auto const& key_and_entry : entries_) {
    detail::DeviceInputCacheEntry const& entry = *key_and_entry.second;
    for (detail::ReaderStreamState const& reader_stream : entry.reader_streams) {
      static_cast<void>(cudaEventSynchronize(reader_stream.release_event.get()));
    }
  }
}

void DeviceInputCache::bind_memory_resource(rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> const lock(mutex_);
  DBCOMPILER_EXPECTS(!mr_.has_value(), "DeviceInputCache: memory resource is already bound");
  mr_.emplace(mr);
}

bool DeviceInputCache::is_bound_to(rmm::device_async_resource_ref mr) const
{
  std::lock_guard<std::mutex> const lock(mutex_);
  return mr_.has_value() && *mr_ == mr;
}

CachedDeviceColumnHandle DeviceInputCache::get_or_copy(Table const* partition,
                                                       SizeType column_idx,
                                                       BufferMask buffer,
                                                       cuda::stream_ref stream)
{
  DBCOMPILER_EXPECTS(partition != nullptr, "DeviceInputCache: partition must not be null");
  DBCOMPILER_EXPECTS(column_idx < partition->num_columns(),
                     "DeviceInputCache: column index is out of range for the partition");
  DBCOMPILER_EXPECTS(is_supported_buffer(buffer),
                     "DeviceInputCache: must select exactly one supported buffer to cache");
  Column const* const source            = partition->column(column_idx);
  detail::DeviceInputCacheKey const key = {partition, column_idx, buffer};
  CUDATransferContext const context{stream};

  std::unique_lock<std::mutex> lock(mutex_);
  DBCOMPILER_EXPECTS(mr_.has_value(),
                     "DeviceInputCache: bind a memory resource before requesting entries");
  rmm::device_async_resource_ref const mr = *mr_;
  while (true) {
    auto const entry_it = entries_.find(key);
    if (entry_it == entries_.end()) { break; }
    detail::DeviceInputCacheEntry& entry = *entry_it->second;
    if (entry.ready) {
      register_reader_stream(entry, stream.get());
      ++entry.pin_count;
      ++hits_;
      lru_.splice(lru_.end(), lru_, entry.lru_pos);
      bool const copied_elsewhere   = entry.copy_stream != stream.get();
      cudaEvent_t const ready_event = entry.ready_event.get();
      // Acquire the handle before waiting so an exception still releases the pin.
      // For example, if cudaStreamWaitEvent() returns an error, DBCOMPILER_CUDA_TRY throws. Stack
      // unwinding then destroys the local handle, which decrements the pin_count. Without
      // constructing the handle first, the exception would leave the incremented pin permanently
      // held, making the entry unevictable.
      CachedDeviceColumnHandle handle{this, &entry, stream};
      lock.unlock();
      // Other streams must wait for the asynchronous copy.
      if (copied_elsewhere) {
        DBCOMPILER_CUDA_TRY(cudaStreamWaitEvent(stream.get(), ready_event, 0));
      }
      return handle;
    }
    ready_cv_.wait(lock);
  }

  RelocationFootprint const footprint = relocation_footprint(*source, buffer, context.device());
  // An empty handle tells the scan to keep borrowing the catalog buffer.
  if (footprint.copied_buffer == 0) { return CachedDeviceColumnHandle{}; }

  // The hard budget rejects entries that cannot fit after evicting all available unpinned entries.
  // Borrowing the catalog buffer in this case.
  if (!evict_for_budget(footprint.bytes)) {
    ++fallbacks_;
    return CachedDeviceColumnHandle{};
  }

  // Publish a loading entry so other callers wait. It joins the LRU only after the copy is ready.
  auto entry_owner                           = std::make_unique<detail::DeviceInputCacheEntry>();
  detail::DeviceInputCacheEntry* const entry = entry_owner.get();
  entry->key                                 = key;
  entry->charged_bytes                       = footprint.bytes;
  entry->copied_buffer                       = footprint.copied_buffer;
  entry->pin_count                           = 1;
  entry->copy_stream                         = stream.get();
  entries_.emplace(key, std::move(entry_owner));
  resident_bytes_ += footprint.bytes;
  ++misses_;
  lock.unlock();

  CUDATransport const transport;
  std::unique_ptr<Table> shadow;
  bool relocation_started = false;
  auto drain_relocation   = [&]() noexcept -> std::exception_ptr {
    if (!relocation_started) { return {}; }
    try {
      context.synchronize();
    } catch (...) {
      return std::current_exception();
    }
    return {};
  };
  try {
    shadow = partition->view(std::vector<SizeType>{column_idx});
    BufferRelocationRequest const request{0u, buffer};
    relocation_started = true;
    shadow->relocate_to_gpu(
      std::span{&request, 1}, context.device(), stream, mr, transport, context);
    // Record after relocation so other streams wait for the completed copy.
    entry->ready_event.record(stream);
    std::vector<std::unique_ptr<Column>> shadow_columns = shadow->release();
    entry->shadow                                       = std::move(shadow_columns.front());
    register_reader_stream(*entry, stream.get());

    lock.lock();
    entry->ready   = true;
    entry->lru_pos = lru_.insert(lru_.end(), entry);
    ready_cv_.notify_all();
    return CachedDeviceColumnHandle{this, entry, stream};
  } catch (std::bad_alloc const&) {
    // Caching is best-effort. Let the scan use the source buffer using zero-copy after allocation
    // failure, unless draining the submitted work reports an asynchronous CUDA error.
    std::exception_ptr const synchronization_error = drain_relocation();
    if (!lock.owns_lock()) { lock.lock(); }
    resident_bytes_ -= entry->charged_bytes;
    entries_.erase(key);
    ready_cv_.notify_all();
    if (synchronization_error) { std::rethrow_exception(synchronization_error); }
    ++fallbacks_;
    return CachedDeviceColumnHandle{};
  } catch (...) {
    // Preserve the original exception after draining; this path already fails the query.
    static_cast<void>(drain_relocation());
    if (!lock.owns_lock()) { lock.lock(); }
    resident_bytes_ -= entry->charged_bytes;
    entries_.erase(key);
    ready_cv_.notify_all();
    throw;
  }
}

bool DeviceInputCache::handle_allocation_failure(std::size_t bytes)
{
  std::lock_guard<std::mutex> const lock(mutex_);
  return evict_at_least(std::max(bytes, config_.minimum_failure_eviction_bytes));
}

bool DeviceInputCache::invalidate_partitions(std::span<Table const* const> partitions)
{
  DBCOMPILER_EXPECTS(
    std::all_of(partitions.begin(),
                partitions.end(),
                [](Table const* partition) { return partition != nullptr; }),
    "DeviceInputCache::invalidate_partitions: partitions must not contain null pointers");
  if (partitions.empty()) { return true; }

  std::unordered_set<Table const*> const partitions_to_invalidate{partitions.begin(),
                                                                  partitions.end()};
  std::lock_guard<std::mutex> const lock(mutex_);
  std::vector<detail::DeviceInputCacheEntry*> matching_entries;
  for (auto const& key_and_entry : entries_) {
    detail::DeviceInputCacheEntry* const entry = key_and_entry.second.get();
    if (!partitions_to_invalidate.contains(entry->key.partition)) { continue; }
    if (!entry->ready || entry->pin_count > 0) { return false; }
    matching_entries.push_back(entry);
  }

  for (detail::DeviceInputCacheEntry* const entry : matching_entries) {
    destroy_entry(entry);
  }
  return true;
}

void DeviceInputCache::clear()
{
  std::lock_guard<std::mutex> const lock(mutex_);
  for (auto lru_it = lru_.begin(); lru_it != lru_.end();) {
    detail::DeviceInputCacheEntry* const victim = *lru_it;
    ++lru_it;
    if (victim->pin_count == 0) { destroy_entry(victim); }
  }
}

void DeviceInputCache::retarget_unpinned_entries(cuda::stream_ref stream) noexcept
{
  std::lock_guard<std::mutex> const lock(mutex_);
  for (auto const& key_and_entry : entries_) {
    auto const& entry = key_and_entry.second;
    if (entry->ready && entry->pin_count == 0) {
      entry->shadow->set_stream(stream, entry->copied_buffer);
      entry->deallocation_stream = stream.get();
    }
  }
}

DeviceInputCacheStats DeviceInputCache::stats() const
{
  std::lock_guard<std::mutex> const lock(mutex_);
  return DeviceInputCacheStats{
    hits_, misses_, evictions_, fallbacks_, resident_bytes_, entries_.size()};
}

void DeviceInputCache::release_pin(detail::DeviceInputCacheEntry* entry,
                                   cuda::stream_ref stream) noexcept
{
  std::lock_guard<std::mutex> const lock(mutex_);
  auto const reader_stream = std::find_if(
    entry->reader_streams.begin(),
    entry->reader_streams.end(),
    [stream](detail::ReaderStreamState const& item) { return item.stream == stream.get(); });
  // reset() cannot throw, so synchronize if the release event cannot be recorded.
  if (reader_stream == entry->reader_streams.end() ||
      cudaEventRecord(reader_stream->release_event.get(), stream.get()) != cudaSuccess) {
    static_cast<void>(cudaStreamSynchronize(stream.get()));
  }
  --entry->pin_count;
  if (entry->pin_count == 0) {
    // Retarget the copied buffer after the last reader releases it.
    entry->shadow->set_stream(stream, entry->copied_buffer);
    entry->deallocation_stream = stream.get();
  }
}

void DeviceInputCache::destroy_entry(detail::DeviceInputCacheEntry* entry)
{
  // Order deallocation after every reader stream without synchronizing the host.
  for (detail::ReaderStreamState const& reader_stream : entry->reader_streams) {
    if (reader_stream.stream == entry->deallocation_stream) { continue; }
    reader_stream.release_event.stream_wait(entry->deallocation_stream);
  }
  lru_.erase(entry->lru_pos);
  resident_bytes_ -= entry->charged_bytes;
  ++evictions_;
  // Copy the key out first: erasing the map node destroys the entry the key lives in.
  detail::DeviceInputCacheKey const key = entry->key;
  entries_.erase(key);
}

bool DeviceInputCache::evict_at_least(std::size_t bytes)
{
  if (bytes == 0) { return false; }

  bool evicted              = false;
  std::size_t bytes_pending = bytes;
  for (auto lru_it = lru_.begin(); lru_it != lru_.end();) {
    detail::DeviceInputCacheEntry* const victim = *lru_it;
    ++lru_it;
    if (victim->pin_count > 0) { continue; }

    std::size_t const victim_bytes = victim->charged_bytes;
    destroy_entry(victim);
    evicted = true;
    if (victim_bytes >= bytes_pending) { return true; }
    bytes_pending -= victim_bytes;
  }
  return evicted;
}

bool DeviceInputCache::evict_for_budget(std::size_t incoming_bytes)
{
  if (config_.budget_bytes == 0) {
    // budget_bytes == 0 means the cache has no configured byte limit.
    // Therefore, evict_for_budget() admits the new entry without budget-driven eviction. Actual
    // capacity is still limited by the device memory pool. If allocation fails, the allocator
    // callback can evict unpinned entries and retry.
    return true;
  }
  if (incoming_bytes > config_.budget_bytes) { return false; }

  std::size_t const maximum_existing_bytes = config_.budget_bytes - incoming_bytes;
  if (resident_bytes_ <= maximum_existing_bytes) { return true; }
  std::size_t const bytes_to_evict = resident_bytes_ - maximum_existing_bytes;

  // Performs a non-destructive preflight first to check whether enough unpinned entries exist to
  // satisfy the hard budget before evicting anything.
  std::size_t remaining_bytes = bytes_to_evict;
  for (detail::DeviceInputCacheEntry const* entry : lru_) {
    if (entry->pin_count > 0) { continue; }
    if (entry->charged_bytes >= remaining_bytes) {
      remaining_bytes = 0;
      break;
    }
    remaining_bytes -= entry->charged_bytes;
  }
  if (remaining_bytes != 0) { return false; }

  static_cast<void>(evict_at_least(bytes_to_evict));
  DBCOMPILER_EXPECTS(resident_bytes_ <= maximum_existing_bytes,
                     "DeviceInputCache: budget preflight did not reclaim enough memory");
  return true;
}

bool evict_on_allocation_failure(std::size_t bytes, void* cache)
{
  DBCOMPILER_EXPECTS(cache != nullptr,
                     "evict_on_allocation_failure: the callback argument must be the cache");
  return static_cast<DeviceInputCache*>(cache)->handle_allocation_failure(bytes);
}

void CachedColumnPinSet::add(CachedDeviceColumnHandle handle)
{
  if (!handle) { return; }
  std::lock_guard<std::mutex> const lock(mutex_);
  handles_by_stream_[handle.stream_.get()].push_back(std::move(handle));
}

void CachedColumnPinSet::add(std::vector<CachedDeviceColumnHandle> handles)
{
  std::lock_guard<std::mutex> const lock(mutex_);
  for (CachedDeviceColumnHandle& handle : handles) {
    if (!handle) { continue; }
    handles_by_stream_[handle.stream_.get()].push_back(std::move(handle));
  }
}

void CachedColumnPinSet::release_for_stream(cuda::stream_ref stream) noexcept
{
  // Moves ownership of the handles into the local `released` vector. At function exit, released is
  // destroyed and releases the cache pin. This deliberately happens after mutex_ is unlocked,
  // avoiding lock nesting with the cache's mutex during handle destruction.
  std::vector<CachedDeviceColumnHandle> released;
  {
    std::lock_guard<std::mutex> const lock(mutex_);
    auto const stream_it = handles_by_stream_.find(stream.get());
    if (stream_it != handles_by_stream_.end()) { released.swap(stream_it->second); }
  }
}

void CachedColumnPinSet::clear() noexcept
{
  decltype(handles_by_stream_) released;
  {
    std::lock_guard<std::mutex> const lock(mutex_);
    released.swap(handles_by_stream_);
  }
}

}  // namespace dbcompiler
