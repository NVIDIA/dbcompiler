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

// Multi-query JIT-compilation microbenchmark: compiles the code containers of the compressed
// TPC-H variants -- Q1 compressed, Q4 compressed, Q6 FOR-bitpack, and Q21 RLE -- in ONE
// compile_in_parallel batch (fragment sources in tpch_jit_containers.hpp) and prints the
// JitTimings breakdown per container, modeling a scheduler that JIT-compiles several queries at
// once. No table data is loaded and no kernels are launched, so it needs no dataset argument.
//
// Usage: tpch_jit_time_benchmark [parallel|parallel_no_sort] [num_threads]
//   parallel          all containers of the four queries, sorts included (default)
//   parallel_no_sort  the same batch without the three sort containers, whose pre-compiled sort
//                     kernel dominates cold link time
//   num_threads       worker threads; 0 or omitted = hardware concurrency
//
// Run each mode in its own process (the PCH and NVRTC state are per-process), and run with
// CUDA_CACHE_DISABLE=1 for the cold-cache numbers.

#include "tpch_jit_containers.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/types.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

using tpch_jit::NamedContainer;

int main(int argc, char** argv)
{
  std::string const mode = argc > 1 ? argv[1] : "parallel";
  dbcompiler::SizeType const num_threads =
    argc > 2 ? static_cast<dbcompiler::SizeType>(std::atoi(argv[2])) : 0;
  if (mode != "parallel" && mode != "parallel_no_sort") {
    std::cerr << "usage: " << argv[0] << " [parallel|parallel_no_sort] [num_threads]\n";
    return 1;
  }
  bool const include_sort = mode != "parallel_no_sort";

  // Force the CUDA runtime to initialize the primary context so the driver API calls inside the
  // link phase (cuModuleLoadData, etc.) find a current context.
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  // Create the prelude PCH and cache the device arch outside the timed region, so the walls below
  // measure per-batch JIT cost only.
  dbcompiler::initialize_jit_compiler();

  std::vector<NamedContainer> containers = tpch_jit::make_q1_compressed_containers(include_sort);
  for (auto* make_query_containers :
       {&tpch_jit::make_q4_compressed_containers, &tpch_jit::make_q21_rle_containers}) {
    std::vector<NamedContainer> query_containers = (*make_query_containers)(include_sort);
    containers.insert(containers.end(),
                      std::make_move_iterator(query_containers.begin()),
                      std::make_move_iterator(query_containers.end()));
  }
  std::vector<NamedContainer> q6_containers = tpch_jit::make_q6_for_bitpack_containers();
  containers.insert(containers.end(),
                    std::make_move_iterator(q6_containers.begin()),
                    std::make_move_iterator(q6_containers.end()));

  std::vector<dbcompiler::CodeContainer*> container_pointers;
  container_pointers.reserve(containers.size());
  for (NamedContainer const& named : containers) {
    container_pointers.push_back(named.container.get());
  }

  auto const batch_start = std::chrono::steady_clock::now();
  dbcompiler::compile_in_parallel(container_pointers, num_threads);
  auto const batch_end = std::chrono::steady_clock::now();

  tpch_jit::print_header();
  for (NamedContainer const& named : containers) {
    tpch_jit::print_row(named.name, named.container->jit_timings(), /*wall_ms=*/-1.0);
  }
  std::cout << std::string(116, '-') << "\n";
  tpch_jit::print_row(
    "total", tpch_jit::accumulate_totals(containers), tpch_jit::to_ms(batch_end - batch_start));
  std::cout << "\n"
            << mode << " batch wall (PCH pre-created): " << std::fixed << std::setprecision(2)
            << tpch_jit::to_ms(batch_end - batch_start) << " ms  [" << containers.size()
            << " containers, "
            << (num_threads == 0 ? std::thread::hardware_concurrency() : num_threads)
            << " threads]\n";
  return 0;
}
