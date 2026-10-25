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

#include "host_memory_location.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/parse.hpp>

#include <cuda_runtime.h>

#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

// MADV_POPULATE_WRITE (Linux 5.14+) prefaults the region's page tables. The conda toolchain builds
// against an older sysroot that predates it, so define it when the build headers lack it.
// Its value is part of the stable Linux madvise ABI, and the runtime kernel honors the syscall.
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

#include <algorithm>
#include <bit>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

struct CpuNumaBinding {
  // Bit mask of CPU-bearing NUMA nodes on which this process may allocate memory.
  std::vector<unsigned long> node_mask;
  // Value to pass as the NUMA syscalls' maxnode argument. Linux consumes one fewer bit than
  // maxnode advertises, so this is one greater than the actual node-mask bit count.
  unsigned long syscall_maxnode;
};

CpuNumaBinding allowed_cpu_numa_binding(std::optional<CpuNumaNodeId> selected_node)
{
  CpuNumaTopology const topology = discover_cpu_numa_topology();
  DBCOMPILER_EXPECTS(topology.node_mask_bit_count > 0 && !topology.nodes.empty(),
                     "THPHostMemoryResource: cannot find a CPU-bearing NUMA node",
                     SystemError);
  DBCOMPILER_EXPECTS(topology.node_mask_bit_count < std::numeric_limits<unsigned long>::max(),
                     "THPHostMemoryResource: NUMA node mask exceeds the syscall range",
                     SystemError);

  // First, we discover all NUMA nodes permitted by the process and store in `allowed_node_mask`,
  // and it may include GPU HBM on nodes like GH200.
  // Linux's NUMA syscall ABI decrements maxnode before consuming the mask. Passing one more than
  // the real bit count is therefore required to include its last bit (and is what libnuma does).
  unsigned long const syscall_maxnode      = topology.node_mask_bit_count + 1;
  constexpr std::size_t bits_per_mask_word = sizeof(unsigned long) * CHAR_BIT;
  std::size_t const num_mask_words =
    divide_round_up(static_cast<std::size_t>(syscall_maxnode), bits_per_mask_word);
  std::vector<unsigned long> allowed_node_mask(num_mask_words, 0);
  long const allowed_status = ::syscall(SYS_get_mempolicy,
                                        nullptr,
                                        allowed_node_mask.data(),
                                        syscall_maxnode,
                                        nullptr,
                                        MPOL_F_MEMS_ALLOWED);
  if (allowed_status != 0) {
    throw SystemError{
      std::string{"THPHostMemoryResource: get_mempolicy(MPOL_F_MEMS_ALLOWED) failed: "} +
      std::strerror(errno)};
  }

  // Next, we intersects `allowed_node_mask` with `topology.nodes` to get the CPU-bearing NUMA
  // nodes.
  std::vector<unsigned long> cpu_node_mask(num_mask_words, 0);
  bool has_allowed_cpu_node = false;
  for (CpuNumaNode const& node : topology.nodes) {
    if (selected_node.has_value() && node.id != *selected_node) { continue; }
    std::size_t const node_id  = static_cast<std::size_t>(node.id.value);
    std::size_t const word_idx = node_id / bits_per_mask_word;
    unsigned long const bit    = 1UL << (node_id % bits_per_mask_word);
    if ((allowed_node_mask[word_idx] & bit) == 0) { continue; }
    cpu_node_mask[word_idx] |= bit;
    has_allowed_cpu_node = true;
  }
  DBCOMPILER_EXPECTS(has_allowed_cpu_node,
                     "THPHostMemoryResource: requested CPU NUMA node is unavailable or not allowed",
                     SystemError);
  return {std::move(cpu_node_mask), syscall_maxnode};
}

// Reads the kernel's THP PMD huge-page size in bytes. Throws if it cannot be read, which means
// transparent huge pages are not available.
std::size_t detect_thp_pmd_size()
{
  constexpr char const* thp_pmd_size_path = "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size";
  std::ifstream file{thp_pmd_size_path};
  std::size_t size = 0;
  DBCOMPILER_EXPECTS(static_cast<bool>(file >> size) && size > 0,
                     "THPHostMemoryResource: cannot read the THP PMD size from "
                     "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size "
                     "(transparent huge pages unavailable?)",
                     SystemError);
  return size;
}

// ATS devices access ordinary host allocations through the host page tables, so registering the
// entire allocation is unnecessary. Other devices retain the registered mapped-memory path.
bool cuda_registration_required()
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));

  int uses_host_page_tables = 0;
  DBCOMPILER_CUDA_TRY(cudaDeviceGetAttribute(
    &uses_host_page_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device));
  return uses_host_page_tables == 0;
}

// Returns the number of transparent-huge-page-backed bytes (the `AnonHugePages` fields) of the
// /proc/self/smaps mappings that intersect `[ptr, ptr + size)`. Used to confirm that a freshly
// registered region is actually huge-page-backed since a successful madvise only marks the region
// eligible, it does not guarantee THP.
std::size_t anon_huge_pages_for(void const* ptr, std::size_t size)
{
  std::uintptr_t const allocation_start = reinterpret_cast<std::uintptr_t>(ptr);
  std::uintptr_t const allocation_end   = allocation_start + size;
  std::ifstream smaps{"/proc/self/smaps"};
  std::string line;
  std::size_t overlap_bytes   = 0;
  std::size_t anon_huge_pages = 0;
  while (std::getline(smaps, line)) {
    unsigned long start = 0;
    unsigned long end   = 0;
    // Header lines begin with "<start>-<end> ...". Field lines ("AnonHugePages: N kB") do not parse
    // as a hex range, so a successful two-field parse identifies a header.
    if (std::sscanf(line.c_str(), "%lx-%lx", &start, &end) == 2) {
      std::uintptr_t const range_start = static_cast<std::uintptr_t>(start);
      std::uintptr_t const range_end   = static_cast<std::uintptr_t>(end);
      if (range_start < allocation_end && allocation_start < range_end) {
        std::uintptr_t const overlap_start = std::max(range_start, allocation_start);
        std::uintptr_t const overlap_end   = std::min(range_end, allocation_end);
        overlap_bytes                      = overlap_end - overlap_start;
      } else {
        overlap_bytes = 0;
      }
      continue;
    }
    if (overlap_bytes > 0) {
      unsigned long kb = 0;
      if (std::sscanf(line.c_str(), "AnonHugePages: %lu kB", &kb) == 1) {
        std::size_t const range_anon_huge_pages = static_cast<std::size_t>(kb) * 1024;
        anon_huge_pages += std::min(range_anon_huge_pages, overlap_bytes);
      }
    }
  }
  return anon_huge_pages;
}

}  // namespace

THPHostMemoryResource::THPHostMemoryResource() : THPHostMemoryResource{detect_thp_pmd_size()} {}

THPHostMemoryResource::THPHostMemoryResource(std::size_t huge_page_size)
  : huge_page_size_{huge_page_size}, cuda_registration_required_{cuda_registration_required()}
{
  DBCOMPILER_EXPECTS(huge_page_size_ > 0 && (huge_page_size_ & (huge_page_size_ - 1)) == 0,
                     "THPHostMemoryResource: huge_page_size must be a positive power of two");
  long const page_size = ::sysconf(_SC_PAGESIZE);
  DBCOMPILER_EXPECTS(page_size > 0 && huge_page_size_ >= static_cast<std::size_t>(page_size) &&
                       huge_page_size_ <= std::numeric_limits<std::size_t>::max() / 2,
                     "THPHostMemoryResource: alignment must cover a system page and fit size_t");
  std::fprintf(stderr,
               "[dbcompiler] THPHostMemoryResource: using THP huge-page size of %zu bytes\n",
               huge_page_size_);
}

THPHostMemoryResource::THPHostMemoryResource(CpuNumaNodeId node,
                                             std::size_t huge_page_size,
                                             bool force_registration)
  : THPHostMemoryResource{huge_page_size == 0 ? detect_thp_pmd_size() : huge_page_size}
{
  DBCOMPILER_EXPECTS(node.value >= 0, "THPHostMemoryResource: invalid CPU NUMA node");
  node_                       = node;
  cuda_registration_required_ = cuda_registration_required_ || force_registration;
  static_cast<void>(allowed_cpu_numa_binding(node_));
}

void* THPHostMemoryResource::allocate(cuda::stream_ref /*stream*/,
                                      std::size_t bytes,
                                      std::size_t alignment)
{ return allocate_sync(bytes, alignment); }

void* THPHostMemoryResource::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  DBCOMPILER_EXPECTS(std::has_single_bit(alignment) && alignment <= huge_page_size_,
                     "THPHostMemoryResource: alignment must be a power of two no larger than the "
                     "huge-page size");
  if (bytes == 0) { return nullptr; }

  CpuNumaBinding const binding = allowed_cpu_numa_binding(node_);

  // A fresh mapping cannot reuse pages previously faulted on another NUMA node. Trim its ends
  // to obtain huge-page alignment before binding and populating any pages.
  DBCOMPILER_EXPECTS(bytes <= std::numeric_limits<std::size_t>::max() - 2 * huge_page_size_,
                     "THPHostMemoryResource: allocation size overflow");
  std::size_t const size          = align_up(bytes, huge_page_size_);
  std::size_t const mapping_bytes = size + huge_page_size_;
  void* const mapping =
    ::mmap(nullptr, mapping_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  DBCOMPILER_EXPECTS(mapping != MAP_FAILED, "THPHostMemoryResource: mmap failed", SystemError);
  std::uintptr_t const base    = reinterpret_cast<std::uintptr_t>(mapping);
  std::uintptr_t const aligned = align_up(base, huge_page_size_);
  void* ptr                    = reinterpret_cast<void*>(aligned);
  std::size_t const prefix     = aligned - base;
  if (prefix != 0) { ::munmap(mapping, prefix); }
  std::size_t const suffix = mapping_bytes - prefix - size;
  if (suffix != 0) { ::munmap(reinterpret_cast<void*>(aligned + size), suffix); }

  // Bind the untouched mapping to CPU-bearing nodes. MPOL_BIND is strict: if those nodes cannot
  // supply the pages, population fails instead of falling back to a GPU-memory NUMA node.
  // STATIC_NODES keeps the physical node IDs from being remapped if the cpuset changes.
  long const bind_status = ::syscall(SYS_mbind,
                                     ptr,
                                     size,
                                     MPOL_BIND | MPOL_F_STATIC_NODES,
                                     binding.node_mask.data(),
                                     binding.syscall_maxnode,
                                     0UL);
  if (bind_status != 0) {
    int const bind_errno = errno;
    ::munmap(ptr, size);
    throw SystemError{std::string{"THPHostMemoryResource: mbind(MPOL_BIND) failed: "} +
                      std::strerror(bind_errno)};
  }

  // Mark the bound region eligible for THP, then fault it in under that advice so the pages are
  // filled in now.
  // MADV_POPULATE_WRITE requires Linux 5.14 / glibc 2.35.
  if (::madvise(ptr, size, MADV_HUGEPAGE) != 0) {
    int const advise_errno = errno;
    ::munmap(ptr, size);
    throw SystemError{std::string{"THPHostMemoryResource: MADV_HUGEPAGE failed: "} +
                      std::strerror(advise_errno)};
  }
  if (::madvise(ptr, size, MADV_POPULATE_WRITE) != 0) {
    int const advise_errno = errno;
    ::munmap(ptr, size);
    throw SystemError{std::string{"THPHostMemoryResource: MADV_POPULATE_WRITE failed under "
                                  "CPU NUMA binding: "} +
                      std::strerror(advise_errno)};
  }

  if (cuda_registration_required_) {
    // Devices without ATS need pinned pages mapped for every CUDA context in the process.
    cudaError_t const register_status =
      cudaHostRegister(ptr, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (register_status != cudaSuccess) {
      cudaGetLastError();  // clear the error state so later calls are not poisoned
      ::munmap(ptr, size);
      throw CUDAError{std::string{"THPHostMemoryResource: cudaHostRegister failed: "} +
                      cudaGetErrorName(register_status) + " " +
                      cudaGetErrorString(register_status)};
    }

    // UVA invariant: the registered host pointer must be valid on the device at the same address.
    void* device_ptr                    = nullptr;
    cudaError_t const device_ptr_status = cudaHostGetDevicePointer(&device_ptr, ptr, 0);
    if (device_ptr_status != cudaSuccess) {
      cudaGetLastError();
      cudaHostUnregister(ptr);
      ::munmap(ptr, size);
      throw CUDAError{std::string{"THPHostMemoryResource: cudaHostGetDevicePointer failed: "} +
                      cudaGetErrorName(device_ptr_status) + " " +
                      cudaGetErrorString(device_ptr_status)};
    }
    if (device_ptr != ptr) {
      cudaHostUnregister(ptr);
      ::munmap(ptr, size);
      throw SystemError{
        "THPHostMemoryResource: registered host pointer is not device-addressable at "
        "the same address (likely because the system does not support UVA)"};
    }
  }

  // THP check: a successful madvise/register does not guarantee huge-page backing, as the kernel
  // may fall back to 4 KB pages under fragmentation, or THP may be unavailable in the environment.
  // This is not fatal as the memory is still valid and device-accessible but could lead to higher
  // TLB pressure so warn loudly and proceed.
  std::size_t const huge_page_bytes = anon_huge_pages_for(ptr, size);
  if (huge_page_bytes < size) {
    std::fprintf(stderr,
                 "[dbcompiler] THPHostMemoryResource: allocation not fully THP-backed "
                 "(AnonHugePages=%zu of %zu bytes); proceeding on base pages. Transparent huge "
                 "pages may be unavailable in this environment.\n",
                 huge_page_bytes,
                 size);
  }

  if (node_.has_value()) {
    try {
      detail::register_host_memory(ptr, size, *node_);
    } catch (...) {
      if (cuda_registration_required_) { cudaHostUnregister(ptr); }
      ::munmap(ptr, size);
      throw;
    }
  }
  return ptr;
}

void THPHostMemoryResource::deallocate(cuda::stream_ref stream,
                                       void* ptr,
                                       std::size_t bytes,
                                       std::size_t alignment) noexcept
{
  if (ptr == nullptr) { return; }
  // Synchronize the stream first to avoid a use-after-free.
  static_cast<void>(cudaStreamSynchronize(stream.get()));
  deallocate_sync(ptr, bytes, alignment);
}

void THPHostMemoryResource::deallocate_sync(void* ptr,
                                            std::size_t bytes,
                                            std::size_t /*alignment*/) noexcept
{
  if (ptr == nullptr) { return; }
  detail::unregister_host_memory(ptr);
  if (cuda_registration_required_) { cudaHostUnregister(ptr); }
  ::munmap(ptr, align_up(bytes, huge_page_size_));
}

bool THPHostMemoryResource::operator==(THPHostMemoryResource const& other) const noexcept
{
  return cuda_registration_required_ == other.cuda_registration_required_ &&
         huge_page_size_ == other.huge_page_size_;
}

std::size_t host_memory_pool_size(std::size_t allocation_alignment,
                                  std::optional<CpuNumaNodeId> node)
{
  // RMM pool sizes must be 256 B-aligned; upstream THP allocations also need whole-page multiples.
  constexpr std::size_t pool_memory_alignment = 256;
  DBCOMPILER_EXPECTS(allocation_alignment >= pool_memory_alignment &&
                       allocation_alignment % pool_memory_alignment == 0,
                     "host_memory_pool_size: allocation alignment must be a multiple of 256 B");

  if (char const* const override_bytes = std::getenv("DBCOMPILER_HOST_POOL_BYTES")) {
    std::size_t const requested = parse_byte_count(override_bytes);
    DBCOMPILER_EXPECTS(requested >= allocation_alignment,
                       "DBCOMPILER_HOST_POOL_BYTES must be at least the allocation alignment");
    return requested / allocation_alignment * allocation_alignment;
  }

  // A coherent GPU's memory appears as a CPU-less NUMA node, so summing only CPU-bearing nodes
  // separates host RAM from device memory. Fall back to the system-wide total when NUMA sysfs is
  // absent.
  CpuNumaTopology const topology = discover_cpu_numa_topology();
  std::size_t host_bytes         = topology.memory_bytes();
  if (node.has_value()) {
    auto const found =
      std::find_if(topology.nodes.begin(), topology.nodes.end(), [&](CpuNumaNode const& candidate) {
        return candidate.id == *node;
      });
    DBCOMPILER_EXPECTS(found != topology.nodes.end(), "Unknown CPU NUMA node");
    host_bytes = found->memory_bytes;
  }
  if (host_bytes == 0) {
    long const num_pages = sysconf(_SC_PHYS_PAGES);
    long const page_size = sysconf(_SC_PAGE_SIZE);
    DBCOMPILER_EXPECTS(num_pages > 0 && page_size > 0, "host_memory_pool_size: sysconf failed");
    host_bytes = static_cast<std::size_t>(num_pages) * static_cast<std::size_t>(page_size);
  }

  // 80% of host RAM (divide first to avoid overflow).
  std::size_t const eighty_percent = host_bytes / 10 * 8;
  return eighty_percent / allocation_alignment * allocation_alignment;
}

}  // namespace dbcompiler
