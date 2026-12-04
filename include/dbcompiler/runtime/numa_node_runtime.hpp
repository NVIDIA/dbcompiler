/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/runtime/topology.hpp>

#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

namespace io {
class IOCache;
struct IOCacheStats;
}  // namespace io

/**
 * @brief Sizes of the host memory pools owned by a `NumaNodeRuntime`.
 *
 * Each pool reserves its size on the runtime's CPU NUMA node when it is created. Sizes are rounded
 * down to a multiple of the huge-page size reported by `THPHostMemoryResource::huge_page_size()`.
 * A size must hold at least one huge page and must not exceed the node's RAM. An invalid size
 * throws `LogicError` from the call that creates the pool, not from the runtime constructor.
 */
struct NumaNodeRuntimeOptions {
  /**
   * @brief Fixed capacity, in bytes, of the pool that stores tables in host memory.
   *
   * Zero uses the `DBCOMPILER_HOST_POOL_BYTES` environment variable when it is set and 80% of the
   * node's RAM otherwise. The variable sets the capacity of each node's pool rather than a total
   * across nodes.
   */
  std::size_t host_pool_bytes = 0;

  /**
   * @brief Initial size, in bytes, of the pinned pool shared by I/O staging and the I/O cache.
   *
   * The pool grows on demand beyond this size. Zero uses the smaller of 8 GiB and 10% of the node's
   * RAM.
   */
  std::size_t staging_pool_bytes = 0;
};

/**
 * @brief Host memory resources for one CPU NUMA node, shared by the GPUs nearest to that node.
 *
 * A GPU reads host memory fastest when that memory is attached to its nearest CPU NUMA node. This
 * runtime keeps host-resident tables, I/O staging buffers, and cached file data on one such node.
 * GPU runtimes near the same node can share one instance instead of reserving host memory per GPU,
 * as `GPURuntime::create_group` does.
 *
 * The memory pools and the I/O cache are each created on first use, so constructing a runtime
 * reserves no memory. All allocations are bound strictly to this node. When the node runs out of
 * memory, allocations fail instead of using memory from another node.
 *
 * All member functions are thread-safe. The runtime is neither copyable nor movable, so callers
 * share it through `std::shared_ptr`. It must outlive every allocation from `host_mr()` and
 * `staging_mr()` and every handle obtained from `io_cache()`.
 */
class NumaNodeRuntime {
 public:
  /**
   * @brief Creates a runtime for one CPU NUMA node without allocating memory.
   *
   * @param[in] node    Node to manage, usually an entry of `MachineTopology::cpu_topology().nodes`.
   *                    The runtime keeps only those of its CPUs on which the calling thread is
   *                    allowed to run.
   * @param[in] options Pool sizes. Each size is validated when its pool is created.
   *
   * @throw LogicError if `node` has a negative ID or no memory.
   * @throw NotImplementedError if the calling thread is not allowed to run on any CPU of `node`.
   */
  explicit NumaNodeRuntime(CpuNumaNode node, NumaNodeRuntimeOptions options = {});

  /**
   * @brief Destroys the I/O cache and returns the memory of both pools to the operating system.
   */
  ~NumaNodeRuntime();

  NumaNodeRuntime(NumaNodeRuntime const&)            = delete;
  NumaNodeRuntime& operator=(NumaNodeRuntime const&) = delete;

  /**
   * @brief Returns the ID of the CPU NUMA node on which this runtime allocates memory.
   */
  [[nodiscard]] CpuNumaNodeId node() const;

  /**
   * @brief Returns the CPUs of this node on which the constructing thread was allowed to run.
   *
   * Execution workers for nearby GPUs restrict their CPU affinity to these CPUs. The list holds
   * Linux CPU numbers, is never empty, and does not change during the runtime's lifetime.
   */
  [[nodiscard]] std::vector<int> const& cpus() const;

  /**
   * @brief Returns the memory resource for tables stored in this node's host memory.
   *
   * Allocations are host memory that GPUs can access directly. The first call reserves and
   * populates the pool's full capacity on this node, which takes time proportional to that
   * capacity. Later calls return the same pool. The pool never grows, so an allocation that does
   * not fit in its remaining capacity fails.
   *
   * @return A reference to a pool owned by this runtime.
   *
   * @throw LogicError if the pool capacity or `DBCOMPILER_HOST_POOL_BYTES` is invalid.
   * @throw SystemError if transparent huge pages are unavailable or the process may not allocate
   *        memory on this node.
   * @throw CUDAError if the current CUDA device cannot be queried.
   * @throw rmm::out_of_memory if this node cannot supply the pool capacity.
   */
  [[nodiscard]] rmm::device_async_resource_ref host_mr();

  /**
   * @brief Returns the pinned memory resource for I/O staging buffers on this node.
   *
   * File scans read uncached data into these buffers before copying it to a GPU. Unlike
   * `host_mr()`, allocations are always pinned (page-locked), so CUDA can copy them asynchronously.
   * The first call reserves and populates the pool's initial size on this node. Later calls return
   * the same pool, which grows on demand until the node runs out of memory. The I/O cache from
   * `io_cache()` allocates its entries from this pool as well.
   *
   * @return A reference to a pool owned by this runtime.
   *
   * @throw LogicError if the initial pool size is invalid.
   * @throw SystemError if transparent huge pages are unavailable or the process may not allocate
   *        memory on this node.
   * @throw CUDAError if the current CUDA device cannot be queried.
   * @throw rmm::out_of_memory if this node cannot supply the initial pool size.
   */
  [[nodiscard]] rmm::host_device_async_resource_ref staging_mr();

  /**
   * @brief Returns this node's cache of Parquet column chunks read from files.
   *
   * The `DBCOMPILER_IO_CACHE*` environment variables configure the cache as described for
   * `io::io_cache()`. The first call that finds caching enabled creates the cache from the settings
   * at that time, and later calls return the same cache. Each node's cache has its own eviction
   * budget. Entries are allocated from `staging_mr()`, whose pool grows to hold them, so the budget
   * is not limited by `NumaNodeRuntimeOptions::staging_pool_bytes`. A call that creates the cache
   * also creates the staging pool if needed and can throw any exception documented there.
   *
   * @return The cache owned by this runtime, or null whenever `DBCOMPILER_IO_CACHE` disables
   *         caching.
   *
   * @throw LogicError if `DBCOMPILER_IO_CACHE_BYTES` is malformed.
   */
  [[nodiscard]] io::IOCache* io_cache();

  /**
   * @brief Returns the counters of this node's I/O cache.
   *
   * Unlike `io_cache()`, this only reads the existing cache’s counters. If there’s no cache yet,
   * it returns all zeros without creating the cache or its pool.
   *
   * @return The cache's counters, or all zeros while this runtime has no cache, either because
   *         caching is disabled or because no file scan has asked for the cache yet.
   */
  [[nodiscard]] io::IOCacheStats io_cache_stats() const;

  /**
   * @brief Returns how many bytes the pinned pool behind `staging_mr()` currently reserves.
   *
   * Call this only while no thread allocates from the pool, for example between query executions.
   * An allocation can grow the pool, and reading the size during that growth is a data race.
   *
   * @return The pool's current size in bytes, or zero before the pool is created.
   */
  [[nodiscard]] std::size_t staging_pool_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dbcompiler
