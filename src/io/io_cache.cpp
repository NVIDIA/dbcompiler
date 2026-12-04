/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/io/parquet_metadata.hpp>
#include <dbcompiler/io/read.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/parse.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuda/stream_ref>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>

namespace dbcompiler::io {
namespace detail {

/// One cached column chunk. The buffer and payload fields are immutable once `ready`; everything
/// else is guarded by the cache mutex.
struct IOCacheColumnChunkEntry {
  rmm::device_buffer bytes;  ///< Pinned allocation; includes the direct-I/O window padding.
  std::uint8_t const* payload = nullptr;  ///< First byte of the chunk within `bytes`.
  std::size_t payload_bytes   = 0;
  std::size_t charged_bytes   = 0;      ///< Allocation size accounted against the budget.
  bool ready                  = false;  ///< False while the loading caller populates the entry.
  int pin_count = 0;  ///< Number of active cache pins. Prevents eviction while positive.
  std::shared_ptr<CustomParquetChunkLayout const> custom_layout;    ///< Memoized custom layout.
  std::shared_ptr<VanillaParquetChunkLayout const> vanilla_layout;  ///< Memoized vanilla layout.
  std::list<IOCacheColumnChunkEntry*>::iterator lru_pos;  ///< LRU position; valid once ready.
  IOCacheFileChunks* file_chunks = nullptr;  ///< Owning file's map, for erasure on eviction.
  std::int64_t offset            = 0;        ///< Chunk file offset (the key in that map).
};

}  // namespace detail

namespace {

/// Initial size of the pinned pool backing a cache with `config`.
std::size_t initial_pool_bytes(IOCacheConfig const& config)
{
  std::size_t const requested = config.budget_bytes > 0
                                  ? std::min(config.budget_bytes, config.initial_pool_bytes)
                                  : config.initial_pool_bytes;
  // RMM requires the size to be a multiple of `CUDA_ALLOCATION_ALIGNMENT`.
  return align_up(requested, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

/// Owns an open file descriptor for the duration of one cache load.
class ScopedFileDescriptor {
 public:
  ScopedFileDescriptor(std::string const& path, int open_flags)
    : fd_(::open(path.c_str(), open_flags))
  {
    DBCOMPILER_EXPECTS(fd_ >= 0, "IOCache: could not open a parquet file for caching", SystemError);
  }
  ScopedFileDescriptor(ScopedFileDescriptor const&)            = delete;
  ScopedFileDescriptor& operator=(ScopedFileDescriptor const&) = delete;
  ~ScopedFileDescriptor() { ::close(fd_); }

  [[nodiscard]] int get() const { return fd_; }

 private:
  int fd_;
};

}  // namespace

CachedColumnChunkHandle::CachedColumnChunkHandle(CachedColumnChunkHandle&& other) noexcept
  : cache_(other.cache_), entry_(other.entry_)
{
  other.cache_ = nullptr;
  other.entry_ = nullptr;
}

CachedColumnChunkHandle& CachedColumnChunkHandle::operator=(
  CachedColumnChunkHandle&& other) noexcept
{
  if (this != &other) {
    reset();
    cache_       = other.cache_;
    entry_       = other.entry_;
    other.cache_ = nullptr;
    other.entry_ = nullptr;
  }
  return *this;
}

CachedColumnChunkHandle::~CachedColumnChunkHandle() { reset(); }

void CachedColumnChunkHandle::reset() noexcept
{
  if (entry_ != nullptr) { cache_->release_pin(entry_); }
  cache_ = nullptr;
  entry_ = nullptr;
}

std::uint8_t const* CachedColumnChunkHandle::data() const
{
  DBCOMPILER_EXPECTS(entry_ != nullptr, "CachedColumnChunkHandle: handle is empty");
  return entry_->payload;
}

std::size_t CachedColumnChunkHandle::size() const
{
  DBCOMPILER_EXPECTS(entry_ != nullptr, "CachedColumnChunkHandle: handle is empty");
  return entry_->payload_bytes;
}

IOCache::IOCache(IOCacheConfig config)
  : config_(config),
    pool_{std::make_unique<HostDevicePoolMemoryResource>(rmm::mr::pinned_host_memory_resource{},
                                                         initial_pool_bytes(config))},
    staging_mr_{*pool_}
{
}

IOCache::IOCache(IOCacheConfig config, rmm::host_device_async_resource_ref staging_mr)
  : config_{config}, staging_mr_{staging_mr}
{
}

IOCache::~IOCache() = default;

CachedColumnChunkHandle IOCache::get_chunk(std::string const& path,
                                           std::int64_t offset,
                                           std::size_t bytes)
{
  DBCOMPILER_EXPECTS(bytes > 0, "IOCache: requested an empty column chunk");
  std::unique_lock<std::mutex> lock(mutex_);
  // Find the file slot for the file. Insert a new one if it doesn't exist.
  detail::IOCacheFileChunks& file_chunks = files_[path];

  while (true) {
    auto const chunk_it = file_chunks.find(offset);
    if (chunk_it == file_chunks.end()) { break; }
    detail::IOCacheColumnChunkEntry& entry = *chunk_it->second;
    if (entry.ready) {
      DBCOMPILER_EXPECTS(entry.payload_bytes == bytes,
                         "IOCache: cached column chunk size mismatch");
      ++entry.pin_count;
      ++hits_;
      // Move the entry to the end of the LRU list.
      lru_.splice(lru_.end(), lru_, entry.lru_pos);
      return CachedColumnChunkHandle{this, &entry};
    }
    // Another caller is loading this chunk. Wait until it is ready and then re-check.
    ready_cv_.wait(lock);
  }

  // If the code reaches here, the column chunk is not in the cache or in-progress, so we read from
  // the file.
  int open_flags = O_RDONLY;
  if (config_.direct_io) {
#ifdef O_DIRECT
    open_flags |= O_DIRECT;
#else
    throw SystemError{"IOCache: O_DIRECT is not available on this platform"};
#endif
  }

  // Direct I/O relies on the writer's file alignment guarantee: the column chunk starts aligned and
  // its rounded-up extent stays in-file, so the read is simply the rounded length at the chunk
  // offset. The allocation carries one alignment unit of slack to align the buffer base (the
  // pinned pool only guarantees 256 bytes). Buffered reads land the chunk exactly at the
  // allocation start.
  std::size_t read_bytes  = bytes;
  std::size_t alloc_bytes = bytes;
  if (config_.direct_io) {
    DBCOMPILER_EXPECTS(offset % static_cast<std::int64_t>(column_chunk_file_alignment) == 0,
                       "IOCache: direct I/O requires file-aligned column chunks");
    read_bytes  = align_up(bytes, column_chunk_file_alignment);
    alloc_bytes = read_bytes + column_chunk_file_alignment;
  }

  // Reserve the entry before dropping the lock so concurrent callers wait on it instead of
  // loading the same chunk again.
  auto entry_owner                       = std::make_unique<detail::IOCacheColumnChunkEntry>();
  detail::IOCacheColumnChunkEntry* entry = entry_owner.get();
  entry->file_chunks                     = &file_chunks;
  entry->offset                          = offset;
  entry->pin_count                       = 1;
  entry->charged_bytes                   = alloc_bytes;
  file_chunks.emplace(offset, std::move(entry_owner));
  evict_unpinned(alloc_bytes);
  total_bytes_ += alloc_bytes;
  ++num_entries_;
  ++misses_;
  lock.unlock();

  // Allocate the pinned-memory buffer and read the chunk from disk.
  try {
    ScopedFileDescriptor const file_descriptor(path, open_flags);
    rmm::device_buffer chunk_buf(alloc_bytes, cuda::stream_ref{cudaStream_t{nullptr}}, staging_mr_);
    auto* buffer_base       = static_cast<std::uint8_t*>(chunk_buf.data());
    std::uint8_t* read_base = buffer_base;
    if (config_.direct_io) {
      read_base = reinterpret_cast<std::uint8_t*>(
        align_up(reinterpret_cast<std::uintptr_t>(buffer_base), column_chunk_file_alignment));
    }
    pread_exact(file_descriptor.get(), read_base, read_bytes, offset);

    lock.lock();
    entry->bytes         = std::move(chunk_buf);
    entry->payload       = read_base;
    entry->payload_bytes = bytes;
    entry->ready         = true;
    entry->lru_pos       = lru_.insert(lru_.end(), entry);
    ready_cv_.notify_all();
    return CachedColumnChunkHandle{this, entry};
  } catch (...) {
    if (!lock.owns_lock()) { lock.lock(); }
    total_bytes_ -= entry->charged_bytes;
    --num_entries_;
    file_chunks.erase(offset);
    ready_cv_.notify_all();
    throw;
  }
}

template <typename Layout, typename Parse>
std::shared_ptr<Layout const> IOCache::memoize_layout(std::shared_ptr<Layout const>& slot,
                                                      Parse const& parse)
{
  {
    std::lock_guard<std::mutex> const lock(mutex_);
    if (slot != nullptr) { return slot; }
  }
  // Parse outside the lock. Racing parsers are benign and only the first result is kept.
  auto built = std::make_shared<Layout const>(parse());
  std::lock_guard<std::mutex> const lock(mutex_);
  if (slot == nullptr) { slot = std::move(built); }
  return slot;
}

std::shared_ptr<CustomParquetChunkLayout const> IOCache::custom_chunk_layout(
  CachedColumnChunkHandle const& chunk)
{
  DBCOMPILER_EXPECTS(chunk.entry_ != nullptr && chunk.cache_ == this,
                     "IOCache: custom_chunk_layout requires a non-empty handle from this cache");
#ifndef DBCOMPILER_ENABLE_PARQUET
  throw NotImplementedError{
    "IOCache::custom_chunk_layout requires Parquet support; reconfigure with "
    "-DDBCOMPILER_ENABLE_PARQUET=ON"};
#else
  detail::IOCacheColumnChunkEntry* const entry = chunk.entry_;
  return memoize_layout(entry->custom_layout, [entry] {
    return parse_custom_parquet_chunk_layout(entry->payload, entry->payload_bytes);
  });
#endif
}

std::shared_ptr<VanillaParquetChunkLayout const> IOCache::vanilla_chunk_layout(
  CachedColumnChunkHandle const& chunk)
{
  DBCOMPILER_EXPECTS(chunk.entry_ != nullptr && chunk.cache_ == this,
                     "IOCache: vanilla_chunk_layout requires a non-empty handle from this cache");
#ifndef DBCOMPILER_ENABLE_PARQUET
  throw NotImplementedError{
    "IOCache::vanilla_chunk_layout requires Parquet support; reconfigure with "
    "-DDBCOMPILER_ENABLE_PARQUET=ON"};
#else
  detail::IOCacheColumnChunkEntry* const entry = chunk.entry_;
  return memoize_layout(entry->vanilla_layout, [entry] {
    return parse_vanilla_parquet_chunk_layout(entry->payload, entry->payload_bytes);
  });
#endif
}

std::size_t IOCache::cached_bytes() const
{
  std::lock_guard<std::mutex> const lock(mutex_);
  return total_bytes_;
}

IOCacheStats IOCache::stats() const
{
  std::lock_guard<std::mutex> const lock(mutex_);
  return IOCacheStats{hits_, misses_, evictions_, total_bytes_, num_entries_};
}

void IOCache::release_pin(detail::IOCacheColumnChunkEntry* entry) noexcept
{
  std::lock_guard<std::mutex> const lock(mutex_);
  --entry->pin_count;
}

void IOCache::evict_unpinned(std::size_t incoming_bytes)
{
  if (config_.budget_bytes == 0) { return; }
  auto lru_it = lru_.begin();
  while (lru_it != lru_.end() && total_bytes_ + incoming_bytes > config_.budget_bytes) {
    detail::IOCacheColumnChunkEntry* const victim = *lru_it;
    if (victim->pin_count > 0) {
      ++lru_it;
      continue;
    }
    lru_it = lru_.erase(lru_it);
    total_bytes_ -= victim->charged_bytes;
    --num_entries_;
    ++evictions_;
    victim->file_chunks->erase(victim->offset);
  }
}

std::optional<IOCacheConfig> io_cache_config_from_environment()
{
  char const* const enabled = std::getenv("DBCOMPILER_IO_CACHE");
  if (enabled != nullptr && enabled[0] == '0') { return std::nullopt; }
  IOCacheConfig config;
  if (char const* const budget = std::getenv("DBCOMPILER_IO_CACHE_BYTES")) {
    config.budget_bytes = parse_byte_count(budget);
  }
  if (char const* const direct = std::getenv("DBCOMPILER_IO_CACHE_DIRECT")) {
    config.direct_io = direct[0] == '1';
  }
  return config;
}

IOCache* io_cache()
{
  static IOCache* const cache = []() -> IOCache* {
    auto const config = io_cache_config_from_environment();
    // Compatibility cache. NUMA-aware runtimes own their caches and supply node-local storage.
    return config.has_value() ? new IOCache(*config) : nullptr;
  }();
  return cache;
}

}  // namespace dbcompiler::io
