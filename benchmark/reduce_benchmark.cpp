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
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/random.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

double to_ms(std::chrono::steady_clock::duration duration)
{ return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3; }

constexpr dbcompiler::SizeType total_rows = 400'000'000;

// SUM(INT32) → INT64 aggregate fragments. atomicAdd has no signed-long-long overload, so the
// state pointer is reinterpreted as unsigned long long (bit-identical under two's complement).
std::string const sum_init = R"(
extern "C" __device__ void aggregate_init(void* aggregate) {
  *static_cast<long long*>(aggregate) = 0;
}
)";

std::string const sum_update = R"(
extern "C" __device__ void aggregate_update(void const* const* columns,
                                            unsigned int row_idx,
                                            void* aggregate) {
  auto const* col = static_cast<int const*>(columns[0]);
  atomicAdd(static_cast<unsigned long long*>(aggregate),
            static_cast<unsigned long long>(static_cast<long long>(col[row_idx])));
}
)";

std::string const sum_merge = R"(
extern "C" __device__ void aggregate_merge(void* dst, void const* src) {
  atomicAdd(static_cast<unsigned long long*>(dst),
            *static_cast<unsigned long long const*>(src));
}
)";

std::string const sum_extract = R"(
extern "C" __device__ void aggregate_extract(void const* state, void** output_columns) {
  static_cast<long long*>(output_columns[0])[0] =
      *static_cast<long long const*>(state);
}
)";

double compute_median(std::vector<double> values)
{
  std::sort(values.begin(), values.end());
  auto const count = values.size();
  return (count % 2 == 0) ? (values[count / 2 - 1] + values[count / 2]) / 2.0 : values[count / 2];
}

double total_jit_phase_ms(dbcompiler::JitTimings const& timings)
{
  return timings.nvrtc_compile_ms + timings.nvvm_compile_ms + timings.fatbin_load_ms +
         timings.jitlink_ms + timings.module_load_ms;
}

void print_jit_timings(dbcompiler::JitTimings const& timings, double wall_ms)
{
  std::cerr << "JIT timings:\n"
            << "  wall=" << wall_ms << " ms\n"
            << "  phases_total=" << total_jit_phase_ms(timings) << " ms\n"
            << "  nvrtc_compile=" << timings.nvrtc_compile_ms << " ms\n"
            << "  nvvm_compile=" << timings.nvvm_compile_ms << " ms\n"
            << "  fatbin_load=" << timings.fatbin_load_ms << " ms\n"
            << "  jitlink=" << timings.jitlink_ms << " ms\n"
            << "  module_load=" << timings.module_load_ms << " ms\n"
            << "  ltoir_size=" << timings.ltoir_size << " B\n"
            << "  kernel_object_size=" << timings.kernel_object_size << " B\n"
            << "  cubin_size=" << timings.cubin_size << " B\n";
}

/// Returns chunks built as non-owning views into `buffer`, partitioning total_rows as evenly as
/// possible across num_chunks; the last chunk absorbs any remainder.
std::vector<std::unique_ptr<dbcompiler::Table>> make_chunk_views(
  rmm::device_uvector<int32_t> const& buffer, dbcompiler::SizeType num_chunks)
{
  dbcompiler::SizeType const chunk_size      = total_rows / num_chunks;
  dbcompiler::SizeType const last_chunk_size = total_rows - chunk_size * (num_chunks - 1);

  std::vector<std::unique_ptr<dbcompiler::Table>> chunks;
  chunks.reserve(num_chunks);
  for (dbcompiler::SizeType chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    dbcompiler::SizeType const rows = (chunk_idx == num_chunks - 1) ? last_chunk_size : chunk_size;
    std::size_t const bytes         = static_cast<std::size_t>(rows) * sizeof(int32_t);

    std::vector<std::unique_ptr<dbcompiler::Column>> cols;
    cols.push_back(std::make_unique<dbcompiler::Column>(
      dbcompiler::DataType{dbcompiler::DataType::INT32},
      rows,
      dbcompiler::Buffer{buffer.data() + chunk_idx * chunk_size, bytes}));
    chunks.push_back(std::make_unique<dbcompiler::Table>(rows, std::move(cols)));
  }
  return chunks;
}

}  // namespace

int main()
{
  // Force the primary CUDA context to initialize before any driver-API calls (LTOIRModule).
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));

  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  auto mr                      = rmm::mr::get_current_device_resource_ref();

  // 1. JIT compile once and reuse across all configs / runs.
  auto const jit_start = std::chrono::steady_clock::now();
  dbcompiler::ReduceCodeContainer code(
    dbcompiler::NvrtcSource{sum_init, "aggregate_init.cu"},
    dbcompiler::NvrtcSource{sum_update, "aggregate_update.cu"},
    dbcompiler::NvrtcSource{sum_merge, "aggregate_merge.cu"},
    dbcompiler::NvrtcSource{sum_extract, "aggregate_extract.cu"});
  auto const jit_end  = std::chrono::steady_clock::now();
  double const jit_ms = to_ms(jit_end - jit_start);

  print_jit_timings(code.jit_timings(), jit_ms);

  // 2. Allocate one big buffer and generate the random data once. Each timed run constructs
  // fresh non-owning Tables over slices of this buffer, so we never re-pay generation or
  // allocation inside the timed region.
  rmm::device_uvector<int32_t> big_buffer(total_rows, stream, mr);
  constexpr int32_t value_range  = 10;  // values uniform in [0, value_range - 1]
  constexpr uint64_t random_seed = 0x9E3779B97F4A7C15ULL;
  dbcompiler::generate_uniform_int32(
    big_buffer.data(), total_rows, value_range, random_seed, stream);
  stream.synchronize();

  std::vector<dbcompiler::SizeType> const chunk_counts = {1, 4, 16, 64};
  constexpr int warmup_runs                            = 1;
  constexpr int timed_runs                             = 5;

  std::cout << "num_rows,num_chunks,jit_ms,execute_ms,finalize_ms,gb_per_s,grows_per_s\n";

  for (dbcompiler::SizeType const num_chunks : chunk_counts) {
    std::vector<double> exec_times_ms;
    std::vector<double> finalize_times_ms;
    exec_times_ms.reserve(timed_runs);
    finalize_times_ms.reserve(timed_runs);

    for (int run = 0; run < warmup_runs + timed_runs; ++run) {
      auto chunks = make_chunk_views(big_buffer, num_chunks);

      // finalize() is single-use, so we build a fresh operator for every run.
      dbcompiler::ReduceOperator reduce(
        &code, sizeof(int64_t), {dbcompiler::DataType{dbcompiler::DataType::INT64}}, stream, mr);

      stream.synchronize();
      auto const exec_start = std::chrono::steady_clock::now();
      for (auto& chunk : chunks) {
        std::unique_ptr<dbcompiler::Table> dummy;
        reduce.execute(std::move(chunk), dummy, stream, mr);
      }
      stream.synchronize();
      auto const exec_end = std::chrono::steady_clock::now();

      auto const fin_start = std::chrono::steady_clock::now();
      reduce.finalize(stream, mr);
      [[maybe_unused]] auto result = reduce.release_result();
      stream.synchronize();
      auto const fin_end = std::chrono::steady_clock::now();

      if (run >= warmup_runs) {
        exec_times_ms.push_back(to_ms(exec_end - exec_start));
        finalize_times_ms.push_back(to_ms(fin_end - fin_start));
      }
    }

    double const exec_median_ms = compute_median(exec_times_ms);
    double const fin_median_ms  = compute_median(finalize_times_ms);

    double const total_bytes = static_cast<double>(total_rows) * sizeof(int32_t);
    double const gb_per_s    = (total_bytes / 1e9) / (exec_median_ms / 1e3);
    double const grows_per_s = static_cast<double>(total_rows) / (exec_median_ms / 1e3) / 1e9;

    std::cout << total_rows << "," << num_chunks << "," << jit_ms << "," << exec_median_ms << ","
              << fin_median_ms << "," << gb_per_s << "," << grows_per_s << "\n";
  }

  return 0;
}
