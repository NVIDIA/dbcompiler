/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/runtime/numa_node_runtime.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>

#include <rmm/device_buffer.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using dbcompiler::io::CachedColumnChunkHandle;
using dbcompiler::io::CustomParquetChunkLayout;
using dbcompiler::io::IOCache;
using dbcompiler::io::IOCacheConfig;
using dbcompiler::io::IOCacheStats;

// A deterministic byte pattern so any window/offset mixup shows up as a content mismatch.
std::uint8_t pattern_byte(std::size_t file_offset)
{ return static_cast<std::uint8_t>((file_offset * 131 + 17) & 0xff); }

/// Writes a patterned scratch file in the working directory (a real filesystem, so the O_DIRECT
/// tests work; tmpfs rejects O_DIRECT opens) and removes it on destruction.
class PatternFile {
 public:
  explicit PatternFile(std::size_t bytes, std::string const& name_suffix = "")
    : path_("io_cache_test_scratch" + name_suffix + ".bin")
  {
    std::vector<char> contents(bytes);
    for (std::size_t byte_idx = 0; byte_idx < bytes; ++byte_idx) {
      contents[byte_idx] = static_cast<char>(pattern_byte(byte_idx));
    }
    std::ofstream out(path_, std::ios::binary | std::ios::trunc);
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    EXPECT_TRUE(out.good());
  }

  ~PatternFile() { std::filesystem::remove(path_); }

  [[nodiscard]] std::string const& path() const { return path_; }

 private:
  std::string path_;
};

#ifdef DBCOMPILER_ENABLE_PARQUET
class BytesFile {
 public:
  explicit BytesFile(std::vector<std::uint8_t> const& contents)
    : path_("io_cache_layout_test_scratch.bin")
  {
    std::ofstream out(path_, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<char const*>(contents.data()),
              static_cast<std::streamsize>(contents.size()));
    EXPECT_TRUE(out.good());
  }

  ~BytesFile() { std::filesystem::remove(path_); }

  [[nodiscard]] std::string const& path() const { return path_; }

 private:
  std::string path_;
};

std::vector<std::uint8_t> minimal_column_chunk()
{
  // Compact-protocol PageHeader for one uncompressed DATA_PAGE_V2 containing one required
  // custom-encoded value. Its body is one empty-but-structurally-valid CompressedBlock.
  std::vector<std::uint8_t> bytes = {
    0x15, 0x06,  // type = DATA_PAGE_V2
    0x15, 0x40,  // uncompressed_page_size = 32
    0x15, 0x40,  // compressed_page_size = 32
    0x5c,        // data_page_header_v2 struct
    0x15, 0x02,  // num_values = 1
    0x15, 0x00,  // num_nulls = 0
    0x15, 0x02,  // num_rows = 1
    0x15, 0x14,  // encoding = DBCOMPILER_CUSTOM
    0x15, 0x00,  // definition_levels_byte_length = 0
    0x15, 0x00,  // repetition_levels_byte_length = 0
    0x12,        // is_compressed = false
    0x00,        // end DataPageHeaderV2
    0x00         // end PageHeader
  };
  std::size_t const body_offset = bytes.size();
  std::size_t const body_bytes  = dbcompiler::io::compressed_block_header_bytes(0) +
                                  dbcompiler::io::compressed_block_payload_alignment;
  bytes.resize(body_offset + body_bytes, 0);
  bytes[body_offset]     = static_cast<std::uint8_t>(dbcompiler::io::BlockAlgorithm::cascaded);
  bytes[body_offset + 1] = static_cast<std::uint8_t>(sizeof(std::int32_t));
  std::uint16_t const payload_pad =
    static_cast<std::uint16_t>((dbcompiler::io::compressed_block_payload_alignment -
                                (body_offset + dbcompiler::io::compressed_block_header_bytes(0)) %
                                  dbcompiler::io::compressed_block_payload_alignment) %
                               dbcompiler::io::compressed_block_payload_alignment);
  std::memcpy(bytes.data() + body_offset + 2, &payload_pad, sizeof(payload_pad));
  return bytes;
}
#endif

void expect_pattern(CachedColumnChunkHandle const& chunk, std::int64_t offset, std::size_t bytes)
{
  ASSERT_TRUE(static_cast<bool>(chunk));
  ASSERT_EQ(chunk.size(), bytes);
  std::uint8_t const* data = chunk.data();
  for (std::size_t byte_idx = 0; byte_idx < bytes; ++byte_idx) {
    ASSERT_EQ(data[byte_idx], pattern_byte(static_cast<std::size_t>(offset) + byte_idx))
      << "mismatch at chunk byte " << byte_idx;
  }
}

/// Number of descriptors the process currently has open, from procfs.
std::size_t open_descriptor_count()
{
  std::size_t count = 0;
  for (auto const& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
    static_cast<void>(entry);
    ++count;
  }
  return count;
}

IOCacheConfig small_pool_config()
{
  IOCacheConfig config;
  config.initial_pool_bytes = std::size_t{1} << 20;
  return config;
}

class ScopedEnvironmentVariable {
 public:
  ScopedEnvironmentVariable(char const* name, std::string const& value) : name_{name}
  {
    if (char const* previous = std::getenv(name_)) { previous_value_ = previous; }
    DBCOMPILER_EXPECTS(::setenv(name_, value.c_str(), 1) == 0,
                       "Could not set test environment variable",
                       dbcompiler::SystemError);
  }
  ~ScopedEnvironmentVariable()
  {
    if (previous_value_.has_value()) {
      ::setenv(name_, previous_value_->c_str(), 1);
    } else {
      ::unsetenv(name_);
    }
  }
  ScopedEnvironmentVariable(ScopedEnvironmentVariable const&)            = delete;
  ScopedEnvironmentVariable& operator=(ScopedEnvironmentVariable const&) = delete;

 private:
  char const* name_;
  std::optional<std::string> previous_value_;
};

class NumaIOCacheTest : public ::testing::TestWithParam<bool> {};

TEST_P(NumaIOCacheTest, RetainsUnpinnedChunksBeyondInitialPoolSize)
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  dbcompiler::MachineTopology const topology = dbcompiler::MachineTopology::discover();
  auto const home                            = topology.host_node(dbcompiler::GPUDeviceId{device});
  if (!home.has_value()) { GTEST_SKIP() << "Requires a known CPU NUMA home"; }
  auto const& nodes = topology.cpu_topology().nodes;
  auto const node =
    std::find_if(nodes.begin(), nodes.end(), [&](dbcompiler::CpuNumaNode const& entry) {
      return entry.id == *home;
    });
  ASSERT_NE(node, nodes.end());
  dbcompiler::THPHostMemoryResource const sizing_resource{*home};
  std::size_t const chunk_bytes = sizing_resource.huge_page_size();
  ScopedEnvironmentVariable const enabled{"DBCOMPILER_IO_CACHE", "1"};
  ScopedEnvironmentVariable const direct_io{"DBCOMPILER_IO_CACHE_DIRECT", "0"};
  ScopedEnvironmentVariable const budget{"DBCOMPILER_IO_CACHE_BYTES",
                                         GetParam() ? "0" : std::to_string(2 * chunk_bytes)};
  dbcompiler::NumaNodeRuntime runtime{*node, {.staging_pool_bytes = chunk_bytes}};
  PatternFile file(2 * chunk_bytes, "_numa_growth");

  // Reporting must not create the cache or its pool, which would reserve memory just to say that
  // nothing has happened yet.
  IOCacheStats const unused_stats = runtime.io_cache_stats();
  EXPECT_EQ(unused_stats.misses, 0u);
  EXPECT_EQ(unused_stats.num_entries, 0u);
  EXPECT_EQ(runtime.staging_pool_bytes(), 0u);

  IOCache* const cache = runtime.io_cache();
  ASSERT_NE(cache, nullptr);
  EXPECT_EQ(runtime.staging_pool_bytes(), chunk_bytes);

  // Release each handle before the next miss. Retention must follow the configured cache budget,
  // even when keeping the chunks requires growing the pool beyond its initial allocation.
  for (std::size_t chunk_idx = 0; chunk_idx < 2; ++chunk_idx) {
    std::int64_t const offset     = static_cast<std::int64_t>(chunk_idx * chunk_bytes);
    CachedColumnChunkHandle chunk = cache->get_chunk(file.path(), offset, chunk_bytes);
    expect_pattern(chunk, offset, chunk_bytes);
    EXPECT_EQ(dbcompiler::pointer_memory_location(chunk.data()).numa_node_id(), home);
  }
  EXPECT_EQ(cache->cached_bytes(), 2 * chunk_bytes);

  // Transient staging shares the pool and must have room to grow without displacing cached data.
  rmm::device_buffer staging{
    chunk_bytes, cuda::stream_ref{cudaStream_t{nullptr}}, runtime.staging_mr()};
  EXPECT_EQ(dbcompiler::pointer_memory_location(staging.data()).numa_node_id(), home);
  // The pool started at one chunk and now holds both cached chunks and the staging buffer.
  EXPECT_GE(runtime.staging_pool_bytes(), 3 * chunk_bytes);
  ASSERT_TRUE(std::filesystem::remove(file.path()));
  for (std::size_t chunk_idx = 0; chunk_idx < 2; ++chunk_idx) {
    std::int64_t const offset     = static_cast<std::int64_t>(chunk_idx * chunk_bytes);
    CachedColumnChunkHandle chunk = cache->get_chunk(file.path(), offset, chunk_bytes);
    expect_pattern(chunk, offset, chunk_bytes);
  }

  // The runtime reports its cache's counters: two reads from the file, then two requests that the
  // retained chunks served after the file was gone.
  IOCacheStats const stats = runtime.io_cache_stats();
  EXPECT_EQ(stats.misses, 2u);
  EXPECT_EQ(stats.hits, 2u);
  EXPECT_EQ(stats.evictions, 0u);
  EXPECT_EQ(stats.resident_bytes, 2 * chunk_bytes);
  EXPECT_EQ(stats.num_entries, 2u);
}

INSTANTIATE_TEST_SUITE_P(CacheBudgets, NumaIOCacheTest, ::testing::Bool(), [](auto const& info) {
  return info.param ? "Unlimited" : "Finite";
});

TEST(IOCacheTest, LoadsAndHitsBufferedChunks)
{
  PatternFile file(1 << 16);
  IOCache cache(small_pool_config());

  // Deliberately unaligned offset and size.
  std::int64_t const offset     = 4097;
  std::size_t const bytes       = 12345;
  CachedColumnChunkHandle first = cache.get_chunk(file.path(), offset, bytes);
  expect_pattern(first, offset, bytes);
  IOCacheStats const stats_after_load = cache.stats();
  EXPECT_EQ(stats_after_load.misses, 1u);
  EXPECT_EQ(stats_after_load.hits, 0u);
  EXPECT_EQ(stats_after_load.num_entries, 1u);
  EXPECT_EQ(stats_after_load.resident_bytes, cache.cached_bytes());

  // A hit returns the same retained bytes without growing the cache.
  std::size_t const bytes_after_load = cache.cached_bytes();
  CachedColumnChunkHandle second     = cache.get_chunk(file.path(), offset, bytes);
  EXPECT_EQ(second.data(), first.data());
  EXPECT_EQ(cache.cached_bytes(), bytes_after_load);

  // A different size for a cached chunk is a caller bug.
  EXPECT_THROW((void)cache.get_chunk(file.path(), offset, bytes + 1), dbcompiler::LogicError);

  // Only the request that returned the retained bytes is a hit. The rejected one is neither.
  IOCacheStats const stats_after_hit = cache.stats();
  EXPECT_EQ(stats_after_hit.misses, 1u);
  EXPECT_EQ(stats_after_hit.hits, 1u);
  EXPECT_EQ(stats_after_hit.num_entries, 1u);
}

TEST(IOCacheTest, LoadsDirectIOChunks)
{
  PatternFile file(1 << 16);
  IOCacheConfig config = small_pool_config();
  config.direct_io     = true;
  IOCache cache(config);

  // Aligned starts with unaligned sizes exercise the rounded-up read length; the tail chunk's
  // rounded extent ends exactly at EOF, the tightest window the writer's padding guarantees.
  struct ChunkRequest {
    std::int64_t offset;
    std::size_t bytes;
  };
  ChunkRequest const requests[] = {{4096, 12345}, {0, 100}, {(1 << 16) - 4096, 777}};
  for (ChunkRequest const& request : requests) {
    CachedColumnChunkHandle chunk = cache.get_chunk(file.path(), request.offset, request.bytes);
    expect_pattern(chunk, request.offset, request.bytes);
  }
}

TEST(IOCacheTest, RejectsUnalignedDirectIOChunks)
{
  PatternFile file(1 << 16);
  IOCacheConfig config = small_pool_config();
  config.direct_io     = true;
  IOCache cache(config);

  // Files without the writer's column-chunk file alignment must fail loudly in direct mode.
  EXPECT_THROW((void)cache.get_chunk(file.path(), 4097, 100), dbcompiler::LogicError);
}

TEST(IOCacheTest, AcceptsAnUnalignedByteBudget)
{
  std::size_t const bytes = 512;
  PatternFile file(1 << 16);
  // Budgets come from `DBCOMPILER_IO_CACHE_BYTES`, so they are arbitrary byte counts, while the
  // pinned pool they size requires a 256-byte-aligned initial size.
  IOCacheConfig config = small_pool_config();
  config.budget_bytes  = 1000;
  IOCache cache(config);

  CachedColumnChunkHandle chunk = cache.get_chunk(file.path(), 0, bytes);
  expect_pattern(chunk, 0, bytes);
}

TEST(IOCacheTest, DoesNotRetainDescriptorsPerFile)
{
  std::size_t const bytes = 1024;
  IOCache cache(small_pool_config());

  // The cache is process-lifetime and never drops a file's slot, so a descriptor retained per
  // loaded path would accumulate until the process hits its descriptor limit.
  std::size_t const baseline_descriptors = open_descriptor_count();
  for (int file_idx = 0; file_idx < 16; ++file_idx) {
    PatternFile file(1 << 12, std::to_string(file_idx));
    CachedColumnChunkHandle chunk = cache.get_chunk(file.path(), 0, bytes);
    expect_pattern(chunk, 0, bytes);
  }
  EXPECT_EQ(open_descriptor_count(), baseline_descriptors);
}

TEST(IOCacheTest, EvictsLeastRecentlyUsedButSkipsPinned)
{
  PatternFile file(1 << 16);
  std::size_t const bytes = 8192;
  IOCacheConfig config    = small_pool_config();
  config.budget_bytes     = 2 * bytes;
  IOCache cache(config);

  {
    (void)cache.get_chunk(file.path(), 0, bytes);
  }
  {
    (void)cache.get_chunk(file.path(), 8192, bytes);
  }
  EXPECT_EQ(cache.cached_bytes(), 2 * bytes);

  // A third chunk exceeds the budget and evicts the least recently used one (offset 0).
  {
    (void)cache.get_chunk(file.path(), 16384, bytes);
  }
  EXPECT_EQ(cache.cached_bytes(), 2 * bytes);
  EXPECT_EQ(cache.stats().evictions, 1u);
  EXPECT_EQ(cache.stats().num_entries, 2u);

  // Pinned entries survive eviction: hold every cached chunk and load one more. The budget is
  // soft, so the cache overshoots instead of evicting a pinned entry.
  CachedColumnChunkHandle pinned_a = cache.get_chunk(file.path(), 8192, bytes);
  CachedColumnChunkHandle pinned_b = cache.get_chunk(file.path(), 16384, bytes);
  CachedColumnChunkHandle extra    = cache.get_chunk(file.path(), 24576, bytes);
  EXPECT_EQ(cache.cached_bytes(), 3 * bytes);
  EXPECT_EQ(cache.stats().evictions, 1u);
  EXPECT_EQ(cache.stats().num_entries, 3u);
  expect_pattern(pinned_a, 8192, bytes);
  expect_pattern(pinned_b, 16384, bytes);
  expect_pattern(extra, 24576, bytes);

  // Once released, the overshoot resolves on the next load.
  pinned_a.reset();
  pinned_b.reset();
  extra.reset();
  {
    (void)cache.get_chunk(file.path(), 0, bytes);
  }
  EXPECT_LE(cache.cached_bytes(), 2 * bytes);

  // Making room for that load dropped the two least recently used chunks. Offset 0 was read
  // twice because its first copy had been evicted, which is what a too-small budget costs.
  IOCacheStats const stats = cache.stats();
  EXPECT_EQ(stats.evictions, 3u);
  EXPECT_EQ(stats.misses, 5u);
  EXPECT_EQ(stats.hits, 2u);
  EXPECT_EQ(stats.num_entries, 2u);
}

TEST(IOCacheTest, DeduplicatesConcurrentLoads)
{
  PatternFile file(1 << 20);
  IOCache cache(small_pool_config());

  // All threads request the same chunk; every handle must expose the same retained bytes.
  std::size_t const bytes   = 1 << 19;
  constexpr int num_threads = 8;
  std::vector<std::uint8_t const*> seen(num_threads, nullptr);
  {
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
      threads.emplace_back([&, thread_idx] {
        CachedColumnChunkHandle chunk              = cache.get_chunk(file.path(), 512, bytes);
        seen[static_cast<std::size_t>(thread_idx)] = chunk.data();
      });
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
  }
  for (int thread_idx = 1; thread_idx < num_threads; ++thread_idx) {
    EXPECT_EQ(seen[static_cast<std::size_t>(thread_idx)], seen[0]);
  }
  EXPECT_EQ(cache.cached_bytes(), bytes);

  // One thread read the file. The others were served by its entry, whether they waited for the
  // read or arrived after it.
  IOCacheStats const stats = cache.stats();
  EXPECT_EQ(stats.misses, 1u);
  EXPECT_EQ(stats.hits, static_cast<std::size_t>(num_threads - 1));
  EXPECT_EQ(stats.num_entries, 1u);
}

#ifdef DBCOMPILER_ENABLE_PARQUET
TEST(IOCacheTest, MemoizesChunkLayout)
{
  std::vector<std::uint8_t> const bytes = minimal_column_chunk();
  BytesFile file(bytes);
  IOCache cache(small_pool_config());
  CachedColumnChunkHandle chunk = cache.get_chunk(file.path(), 0, bytes.size());

  std::shared_ptr<CustomParquetChunkLayout const> first  = cache.custom_chunk_layout(chunk);
  std::shared_ptr<CustomParquetChunkLayout const> second = cache.custom_chunk_layout(chunk);
  EXPECT_EQ(first.get(), second.get());
  EXPECT_EQ(first->num_rows, 1);
  EXPECT_FALSE(first->dictionary_page.has_value());
  ASSERT_EQ(first->data_pages.size(), 1);
  EXPECT_EQ(first->data_pages[0].info.kind, dbcompiler::io::CustomParquetPageKind::data);
  EXPECT_EQ(first->data_pages[0].blocks.size(), 1);
}
#else
TEST(IOCacheTest, RejectsChunkLayoutWithoutParquetSupport)
{
  PatternFile file(4096);
  IOCache cache(small_pool_config());
  CachedColumnChunkHandle chunk = cache.get_chunk(file.path(), 0, 4096);

  EXPECT_THROW(static_cast<void>(cache.custom_chunk_layout(chunk)),
               dbcompiler::NotImplementedError);
}
#endif

}  // namespace
