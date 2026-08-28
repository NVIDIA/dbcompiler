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
#include <cerrno>
#include <charconv>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

struct CpuNumaTopology {
  // Physical IDs of NUMA nodes that contain CPUs and report nonzero memory.
  std::vector<std::size_t> node_ids;
  // Total memory reported by the nodes in node_ids, in bytes.
  std::size_t memory_bytes = 0;
  // Number of bits needed to cover every possible NUMA node, i.e. one plus the highest possible
  // node ID.
  // Note that storing the actual node count would be incorrect because IDs can be sparse. For IDs
  // {0, 3}, the count is 2, but the mask requires 4 bits.
  unsigned long node_mask_bit_count = 0;
};

struct CpuNumaBinding {
  // Bit mask of CPU-bearing NUMA nodes on which this process may allocate memory.
  std::vector<unsigned long> node_mask;
  // Value to pass as the NUMA syscalls' maxnode argument. Linux consumes one fewer bit than
  // maxnode advertises, so this is one greater than the actual node-mask bit count.
  unsigned long syscall_maxnode;
};

// Parses a path of the form "/sys/devices/system/node/node<ID>" and writes its decimal ID to
// `node_id`. Return true if the filename matches that form.
bool parse_numa_node_id(std::filesystem::path const& path, std::size_t& node_id)
{
  std::string const name            = path.filename().string();
  constexpr std::string_view prefix = "node";
  if (!name.starts_with(prefix)) { return false; }

  char const* const first = name.data() + prefix.size();
  char const* const last  = name.data() + name.size();
  auto const [end, error] = std::from_chars(first, last, node_id);
  return error == std::errc{} && end == last;
}

// Returns one plus the highest NUMA node ID the kernel considers possible, or 0 if
// /sys/devices/system/node/possible cannot be read. Possible nodes include offline ones, e.g. GPU
// memory nodes on GH200 before the driver onlines their memory.
unsigned long possible_numa_node_bit_count()
{
  std::ifstream possible_file{"/sys/devices/system/node/possible"};
  std::string range_list;
  std::getline(possible_file, range_list);

  // The file holds an ascending range list such as "0-8", so the last number parsed is the
  // highest possible node ID.
  unsigned long highest_node_id = 0;
  bool parsed_any               = false;
  char const* cursor            = range_list.data();
  char const* const last        = range_list.data() + range_list.size();
  while (cursor != last) {
    unsigned long node_id   = 0;
    auto const [end, error] = std::from_chars(cursor, last, node_id);
    if (error == std::errc{}) {
      highest_node_id = std::max(highest_node_id, node_id);
      parsed_any      = true;
      cursor          = end;
    } else {
      ++cursor;
    }
  }
  return parsed_any ? highest_node_id + 1 : 0;
}

// Returns the physical IDs and total memory of NUMA nodes that have CPUs.
CpuNumaTopology cpu_numa_topology()
{
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path const node_root{"/sys/devices/system/node"};
  if (!fs::is_directory(node_root, ec)) { return {}; }

  CpuNumaTopology topology;
  for (auto const& entry : fs::directory_iterator{node_root, ec}) {
    std::size_t node_id = 0;
    if (!parse_numa_node_id(entry.path(), node_id)) { continue; }
    DBCOMPILER_EXPECTS(node_id < std::numeric_limits<unsigned long>::max(),
                       "THPHostMemoryResource: NUMA node ID exceeds the supported mask range",
                       SystemError);
    // Track the highest node seen in sysfs as a fallback in case the "possible" file is absent.
    // Sysfs only lists online nodes, so this alone may undercount. We use
    // `possible_numa_node_bit_count` below.
    topology.node_mask_bit_count =
      std::max(topology.node_mask_bit_count, static_cast<unsigned long>(node_id + 1));

    // Only include entries with a non-empty cpulist.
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
        if (kb > 0) {
          topology.node_ids.push_back(node_id);
          topology.memory_bytes += static_cast<std::size_t>(kb) * 1024;
        }
        break;
      }
    }
  }
  DBCOMPILER_EXPECTS(!ec, "THPHostMemoryResource: cannot enumerate NUMA nodes", SystemError);

  // The /sys/devices/system/node/node<ID> directories scanned above exist only for online nodes,
  // so widen the bit count to cover every *possible* node. Otherwise, a mask may omit an offline
  // node that the kernel still includes in its NUMA node range.
  topology.node_mask_bit_count =
    std::max(topology.node_mask_bit_count, possible_numa_node_bit_count());
  return topology;
}

CpuNumaBinding allowed_cpu_numa_binding()
{
  CpuNumaTopology const topology = cpu_numa_topology();
  DBCOMPILER_EXPECTS(topology.node_mask_bit_count > 0 && !topology.node_ids.empty(),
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

  // Next, we intersects `allowed_node_mask` with `topology.node_ids` to get the CPU-bearing NUMA
  // nodes.
  std::vector<unsigned long> cpu_node_mask(num_mask_words, 0);
  bool has_allowed_cpu_node = false;
  for (std::size_t const node_id : topology.node_ids) {
    std::size_t const word_idx = node_id / bits_per_mask_word;
    unsigned long const bit    = 1UL << (node_id % bits_per_mask_word);
    if ((allowed_node_mask[word_idx] & bit) == 0) { continue; }
    cpu_node_mask[word_idx] |= bit;
    has_allowed_cpu_node = true;
  }
  DBCOMPILER_EXPECTS(has_allowed_cpu_node,
                     "THPHostMemoryResource: no CPU-bearing NUMA node is allowed by this process",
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
  std::fprintf(stderr,
               "[dbcompiler] THPHostMemoryResource: using THP huge-page size of %zu bytes\n",
               huge_page_size_);
}

void* THPHostMemoryResource::do_allocate(std::size_t bytes, rmm::cuda_stream_view /*stream*/)
{
  if (bytes == 0) { return nullptr; }

  CpuNumaBinding const binding = allowed_cpu_numa_binding();

  // aligned_alloc requires the size to be a multiple of the alignment, and THP needs whole-page
  // regions, so round the request up to a multiple of the huge-page size.
  std::size_t const size = align_up(bytes, huge_page_size_);
  void* ptr              = std::aligned_alloc(huge_page_size_, size);
  DBCOMPILER_EXPECTS(ptr != nullptr, "THPHostMemoryResource: aligned_alloc failed", SystemError);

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
    std::free(ptr);
    throw SystemError{std::string{"THPHostMemoryResource: mbind(MPOL_BIND) failed: "} +
                      std::strerror(bind_errno)};
  }

  // Mark the bound region eligible for THP, then fault it in under that advice so the pages are
  // filled in now.
  // MADV_POPULATE_WRITE requires Linux 5.14 / glibc 2.35.
  if (::madvise(ptr, size, MADV_HUGEPAGE) != 0) {
    int const advise_errno = errno;
    std::free(ptr);
    throw SystemError{std::string{"THPHostMemoryResource: MADV_HUGEPAGE failed: "} +
                      std::strerror(advise_errno)};
  }
  if (::madvise(ptr, size, MADV_POPULATE_WRITE) != 0) {
    int const advise_errno = errno;
    std::free(ptr);
    throw SystemError{std::string{"THPHostMemoryResource: MADV_POPULATE_WRITE failed under "
                                  "CPU NUMA binding: "} +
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

  // A coherent GPU's memory appears as a CPU-less NUMA node, so summing only CPU-bearing nodes
  // separates host RAM from device memory. Fall back to the system-wide total when NUMA sysfs is
  // absent.
  std::size_t host_bytes = cpu_numa_topology().memory_bytes;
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
