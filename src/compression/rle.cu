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

#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace dbcompiler {
namespace {

constexpr int gather_block_size = 256;

/// Tail pad on each payload so a run-oriented kernel's vectorized over-read stays in bounds.
constexpr std::size_t payload_tail_pad = 16;

// One thread per output row: binary-search the run containing row `row_indices[output_idx]` and
// write that run's index (a position into the run-values stream) to `out`. A null `row_indices`
// means the output rows are the column's own rows in order.
__global__ void rle_gather_run_index_kernel(SizeType const* run_ends,
                                            unsigned int num_runs,
                                            SizeType const* row_indices,
                                            SizeType count,
                                            SizeType* out)
{
  SizeType const output_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (output_idx >= count) { return; }
  long long const row = row_indices == nullptr ? output_idx : row_indices[output_idx];

  // Largest run `lo` with run_ends[lo] <= row; run_ends[num_runs] == num_rows is the upper
  // sentinel so the search always lands on a real run.
  unsigned int lo = 0;
  unsigned int hi = num_runs;
  while (hi - lo > 1) {
    unsigned int const mid = lo + (hi - lo) / 2;
    if (static_cast<long long>(run_ends[mid]) <= row) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  out[output_idx] = static_cast<SizeType>(lo);
}

constexpr int decode_block_size = 128;

/// Most runs one decode block takes on, which bounds the shared-memory window it searches.
constexpr SizeType decode_max_runs_per_block = rle_runs_per_warp;

/// Rows a decode block aims to cover, which is what its run count is derived from.
constexpr SizeType decode_target_rows_per_block = 4 * decode_block_size;

// One block per tile of `runs_per_block` runs. A tile covers exactly the rows
// [run_ends[first_run], run_ends[first_run + tile_runs]), so the block stages that window of
// boundaries and values into shared memory once, and each thread then binary-searches the window
// for every row it writes.
template <typename T>
__global__ void rle_decode_kernel(SizeType const* __restrict__ run_ends,
                                  T const* __restrict__ run_values,
                                  SizeType num_runs,
                                  SizeType runs_per_block,
                                  T* __restrict__ out)
{
  // One more boundary than runs: the tile's last run needs its exclusive end.
  __shared__ SizeType tile_run_ends[decode_max_runs_per_block + 1];
  __shared__ T tile_run_values[decode_max_runs_per_block];

  SizeType const first_run = blockIdx.x * runs_per_block;
  if (first_run >= num_runs) { return; }
  SizeType const runs_left = num_runs - first_run;
  SizeType const tile_runs = runs_left < runs_per_block ? runs_left : runs_per_block;

  for (SizeType run_idx = threadIdx.x; run_idx <= tile_runs; run_idx += blockDim.x) {
    tile_run_ends[run_idx] = run_ends[first_run + run_idx];
    if (run_idx < tile_runs) { tile_run_values[run_idx] = run_values[first_run + run_idx]; }
  }
  __syncthreads();

  SizeType const row_end = tile_run_ends[tile_runs];
  for (SizeType row = tile_run_ends[0] + threadIdx.x; row < row_end; row += blockDim.x) {
    // Invariant: tile_run_ends[lo] <= row < tile_run_ends[hi], so `lo` converges to row's run.
    SizeType lo = 0;
    SizeType hi = tile_runs;
    while (hi - lo > 1) {
      SizeType const mid = lo + (hi - lo) / 2;
      if (tile_run_ends[mid] <= row) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    out[row] = tile_run_values[lo];
  }
}

}  // namespace

template <typename T>
EncodedSequence encode_rle(T const* d_values,
                           SizeType num_rows,
                           cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(num_rows > 0, "encode_rle: num_rows must be positive");

  // CUB device algorithms run in two passes: one to size the temp storage, one to do the work.
  // This wraps that dance so each call site spells out its arguments only once; `launch` returns
  // the CUB call's cudaError_t so both passes are checked.
  auto const run_cub = [&](auto&& launch) {
    std::size_t temp_bytes = 0;
    DBCOMPILER_CUDA_TRY(launch(nullptr, temp_bytes));
    rmm::device_buffer temp(temp_bytes, stream, mr);
    DBCOMPILER_CUDA_TRY(launch(temp.data(), temp_bytes));
  };

  // 1. Run-length-encode the column into scratch sized for the worst case (all rows distinct).
  rmm::device_uvector<T> run_values_scratch(num_rows, stream, mr);
  rmm::device_uvector<SizeType> run_lengths_scratch(num_rows, stream, mr);
  rmm::device_scalar<SizeType> num_runs_scalar = zeroed_device_scalar<SizeType>(stream, mr);
  run_cub([&](void* d_temp, std::size_t& temp_bytes) {
    return cub::DeviceRunLengthEncode::Encode(d_temp,
                                              temp_bytes,
                                              d_values,
                                              run_values_scratch.data(),
                                              run_lengths_scratch.data(),
                                              num_runs_scalar.data(),
                                              num_rows,
                                              stream.get());
  });

  SizeType const num_runs = num_runs_scalar.value(stream);  // syncs the stream

  // 2. Size the two payload streams: run_values (int64[num_runs]) and run_ends (SizeType[num_runs +
  // 1], the run boundaries plus a trailing num_rows sentinel).
  std::size_t const run_values_bytes = static_cast<std::size_t>(num_runs) * sizeof(int64_t);
  std::size_t const run_ends_bytes   = (static_cast<std::size_t>(num_runs) + 1) * sizeof(SizeType);

  // Inflation guard: if the encoded streams are not smaller than the dense layout the column is too
  // run-poor for RLE to help. A dense fallback is not implemented yet, so fail loudly.
  std::size_t const dense_bytes = static_cast<std::size_t>(num_rows) * sizeof(T);
  DBCOMPILER_EXPECTS(
    run_values_bytes + run_ends_bytes + 2 * payload_tail_pad < dense_bytes,
    "encode_rle: column is too run-poor for RLE to help (dense fallback is not yet "
    "implemented)",
    NotImplementedError);

  // 3. Exclusive prefix sum of the run lengths gives each run's absolute start row; the entry at
  // num_runs is the trailing sentinel equal to num_rows (the total length), which bounds the last
  // run during lookup.
  rmm::device_uvector<SizeType> run_ends_scratch(
    static_cast<std::size_t>(num_runs) + 1, stream, mr);
  run_cub([&](void* d_temp, std::size_t& temp_bytes) {
    return cub::DeviceScan::ExclusiveSum(d_temp,
                                         temp_bytes,
                                         run_lengths_scratch.data(),
                                         run_ends_scratch.data(),
                                         num_runs,
                                         stream.get());
  });
  // ExclusiveSum writes entries [0, num_runs); set the sentinel at num_runs to num_rows.
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(run_ends_scratch.data() + num_runs,
                                      &num_rows,
                                      sizeof(SizeType),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));

  // 4. Copy each stream into a right-sized buffer of its own. The scratch vectors are sized for the
  // worst case (run_values) or lack the tail pad (run_ends), so neither can simply be released.
  auto run_values =
    std::make_unique<rmm::device_buffer>(run_values_bytes + payload_tail_pad, stream, mr);
  auto run_ends =
    std::make_unique<rmm::device_buffer>(run_ends_bytes + payload_tail_pad, stream, mr);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(run_values->data(),
                                      run_values_scratch.data(),
                                      run_values_bytes,
                                      cudaMemcpyDeviceToDevice,
                                      stream.get()));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(run_ends->data(),
                                      run_ends_scratch.data(),
                                      run_ends_bytes,
                                      cudaMemcpyDeviceToDevice,
                                      stream.get()));
  stream.sync();

  // 5. Assemble the tree: the interior node carries the run count and no payload of its own, then
  // the two streams in the spec's pre-order.
  std::vector<EncodedSlot> slots;
  slots.reserve(3);
  slots.push_back(EncodedSlot{
    Buffer{},
    CompressionMetadata{.rle = {.num_runs          = static_cast<unsigned int>(num_runs),
                                .num_physical_rows = static_cast<unsigned int>(num_rows)}}});
  slots.push_back(EncodedSlot{Buffer{std::move(run_values)}, CompressionMetadata{}});
  slots.push_back(EncodedSlot{Buffer{std::move(run_ends)}, CompressionMetadata{}});
  return EncodedSequence{rle_spec(plain_spec(), plain_spec()), std::move(slots)};
}

template EncodedSequence encode_rle<int64_t>(int64_t const*,
                                             SizeType,
                                             cuda::stream_ref,
                                             rmm::device_async_resource_ref);

rmm::device_uvector<SizeType> gather_rle_run_indices(SizeType const* run_ends,
                                                     unsigned int num_runs,
                                                     SizeType const* row_indices,
                                                     SizeType count,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(run_ends != nullptr, "gather_rle_run_indices: run_ends must not be null");

  rmm::device_uvector<SizeType> out(static_cast<std::size_t>(count), stream, mr);
  if (count == 0) { return out; }

  SizeType const grid = divide_round_up(count, static_cast<SizeType>(gather_block_size));
  rle_gather_run_index_kernel<<<grid, gather_block_size, 0, stream.get()>>>(
    run_ends, num_runs, row_indices, count, out.data());
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  return out;
}

template <typename T>
Buffer decode_rle(SizeType const* run_ends,
                  T const* run_values,
                  SizeType num_runs,
                  SizeType num_rows,
                  cuda::stream_ref stream,
                  rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(run_ends != nullptr && run_values != nullptr,
                     "decode_rle: both run streams must be present");
  DBCOMPILER_EXPECTS(num_rows > 0, "decode_rle: num_rows must be positive");
  // A run covers at least one row, so a run count above the row count describes different data.
  DBCOMPILER_EXPECTS(num_runs > 0 && num_runs <= num_rows,
                     "decode_rle: the run count does not describe num_rows rows");

  auto expanded = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(num_rows) * sizeof(T), stream, mr);
  SizeType const mean_run_length = num_rows / num_runs;
  SizeType const runs_per_block  = std::clamp(
    decode_target_rows_per_block / mean_run_length, SizeType{1}, decode_max_runs_per_block);
  SizeType const grid = divide_round_up(num_runs, runs_per_block);
  rle_decode_kernel<T><<<grid, decode_block_size, 0, stream.get()>>>(
    run_ends, run_values, num_runs, runs_per_block, static_cast<T*>(expanded->data()));
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  return Buffer{std::move(expanded)};
}

template Buffer decode_rle<int64_t>(SizeType const*,
                                    int64_t const*,
                                    SizeType,
                                    SizeType,
                                    cuda::stream_ref,
                                    rmm::device_async_resource_ref);

}  // namespace dbcompiler
