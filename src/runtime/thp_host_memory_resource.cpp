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
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/parse.hpp>

#include <cuda_runtime.h>

#include <sys/mman.h>
#include <unistd.h>

// MADV_POPULATE_WRITE (Linux 5.14+) prefaults the region's page tables. The conda toolchain builds
// against an older sysroot that predates it, so define it when the build headers lack it.
// Its value is part of the stable Linux madvise ABI, and the runtime kernel honors the syscall.
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace dbcompiler {
namespace {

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

// Total memory of the NUMA nodes that have CPUs, or 0 when the NUMA sysfs is absent so the caller
// can fall back to the system-wide total. A coherent GPU's memory appears as a CPU-less node, so
// summing only CPU-bearing nodes is what separates host RAM from device memory.
std::size_t cpu_numa_memory_bytes()
{
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path const node_root{"/sys/devices/system/node"};
  if (!fs::is_directory(node_root, ec)) { return 0; }

  std::size_t total_kb = 0;
  for (auto const& entry : fs::directory_iterator{node_root, ec}) {
    if (entry.path().filename().string().rfind("node", 0) != 0) { continue; }

    std::ifstream cpulist_file{entry.path() / "cpulist"};
    std::string cpulist;
    std::getline(cpulist_file, cpulist);
    if (cpulist.empty()) { continue; }

    std::ifstream meminfo_file{entry.path() / "meminfo"};
    std::string line;
    while (std::getline(meminfo_file, line)) {
      unsigned long kb = 0;
      // Per-node line format: "Node 0 MemTotal:       493539248 kB".
      if (std::sscanf(line.c_str(), "Node %*d MemTotal: %lu kB", &kb) == 1) {
        total_kb += kb;
        break;
      }
    }
  }
  return total_kb * 1024;
}

}  // namespace

THPHostMemoryResource::THPHostMemoryResource() : THPHostMemoryResource{detect_thp_pmd_size()} {}

THPHostMemoryResource::THPHostMemoryResource(std::size_t huge_page_size)
  : huge_page_size_{huge_page_size}, cuda_registration_required_{cuda_registration_required()}
{
  DBCOMPILER_EXPECTS(huge_page_size_ > 0 && (huge_page_size_ & (huge_page_size_ - 1)) == 0,
                     "THPHostMemoryResource: huge_page_size must be a positive power of two");
  std::fprintf(stderr,
               "[dbcompiler] THPHostMemoryResource: using THP huge-page size of %zu bytes\n",
               huge_page_size_);
}

void* THPHostMemoryResource::do_allocate(std::size_t bytes, rmm::cuda_stream_view /*stream*/)
{
  if (bytes == 0) { return nullptr; }

  // aligned_alloc requires the size to be a multiple of the alignment, and THP needs whole-page
  // regions, so round the request up to a multiple of the huge-page size.
  std::size_t const size = align_up(bytes, huge_page_size_);
  void* ptr              = std::aligned_alloc(huge_page_size_, size);
  DBCOMPILER_EXPECTS(ptr != nullptr, "THPHostMemoryResource: aligned_alloc failed", SystemError);

  // Mark the region eligible for THP, then fault it in under that advice so the pages are filled in
  // now.
  // MADV_POPULATE_WRITE requires Linux 5.14 / glibc 2.35.
  if (::madvise(ptr, size, MADV_HUGEPAGE) != 0 || ::madvise(ptr, size, MADV_POPULATE_WRITE) != 0) {
    int const advise_errno = errno;
    std::free(ptr);
    throw SystemError{std::string{"THPHostMemoryResource: madvise failed: "} +
                      std::strerror(advise_errno)};
  }

  if (cuda_registration_required_) {
    // Devices without ATS need the host pages pinned and mapped into their address space.
    cudaError_t const register_status = cudaHostRegister(ptr, size, cudaHostRegisterMapped);
    if (register_status != cudaSuccess) {
      cudaGetLastError();  // clear the error state so later calls are not poisoned
      std::free(ptr);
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
      std::free(ptr);
      throw CUDAError{std::string{"THPHostMemoryResource: cudaHostGetDevicePointer failed: "} +
                      cudaGetErrorName(device_ptr_status) + " " +
                      cudaGetErrorString(device_ptr_status)};
    }
    if (device_ptr != ptr) {
      cudaHostUnregister(ptr);
      std::free(ptr);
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

  return ptr;
}

void THPHostMemoryResource::do_deallocate(void* ptr,
                                          std::size_t /*bytes*/,
                                          rmm::cuda_stream_view stream) noexcept
{
  if (ptr == nullptr) { return; }
  // Synchronize the stream first to avoid a use-after-free.
  stream.synchronize_no_throw();
  if (cuda_registration_required_) { cudaHostUnregister(ptr); }
  std::free(ptr);
}

bool THPHostMemoryResource::do_is_equal(rmm::mr::device_memory_resource const& other) const noexcept
{
  THPHostMemoryResource const* other_resource = dynamic_cast<THPHostMemoryResource const*>(&other);
  // RMM equality means allocations from one resource can be deallocated by the other, not that the
  // resources have identical allocation configuration. Deallocation only depends on whether the
  // allocation was CUDA-registered: registered allocations must be unregistered before `free`,
  // while ATS/page-table allocations must not.
  return other_resource != nullptr &&
         cuda_registration_required_ == other_resource->cuda_registration_required_;
}

std::size_t host_memory_pool_size(std::size_t allocation_alignment)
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

  std::size_t host_bytes = cpu_numa_memory_bytes();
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
