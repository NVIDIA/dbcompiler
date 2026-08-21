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

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>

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

}  // namespace

template <typename T>
EncodedSequence encode_rle(T const* d_values,
                           SizeType num_rows,
                           rmm::cuda_stream_view stream,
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
  rmm::device_scalar<SizeType> num_runs_scalar(0, stream, mr);
  run_cub([&](void* d_temp, std::size_t& temp_bytes) {
    return cub::DeviceRunLengthEncode::Encode(d_temp,
                                              temp_bytes,
                                              d_values,
                                              run_values_scratch.data(),
                                              run_lengths_scratch.data(),
                                              num_runs_scalar.data(),
                                              num_rows,
                                              stream.value());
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
                                         stream.value());
  });
  // ExclusiveSum writes entries [0, num_runs); set the sentinel at num_runs to num_rows.
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(run_ends_scratch.data() + num_runs,
                                      &num_rows,
                                      sizeof(SizeType),
                                      cudaMemcpyHostToDevice,
                                      stream.value()));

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
                                      stream.value()));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(run_ends->data(),
                                      run_ends_scratch.data(),
                                      run_ends_bytes,
                                      cudaMemcpyDeviceToDevice,
                                      stream.value()));
  stream.synchronize();

  // 5. Assemble the tree: the interior node carries the run count and no payload of its own, then
  // the two streams in the spec's pre-order.
  std::vector<EncodedSlot> slots;
  slots.reserve(3);
  slots.push_back(EncodedSlot{
    Buffer{}, CompressionMetadata{.rle = {.num_runs = static_cast<unsigned int>(num_runs)}}});
  slots.push_back(EncodedSlot{Buffer{std::move(run_values)}, CompressionMetadata{}});
  slots.push_back(EncodedSlot{Buffer{std::move(run_ends)}, CompressionMetadata{}});
  return EncodedSequence{rle_spec(plain_spec(), plain_spec()), std::move(slots)};
}

template EncodedSequence encode_rle<int64_t>(int64_t const*,
                                             SizeType,
                                             rmm::cuda_stream_view,
                                             rmm::device_async_resource_ref);

rmm::device_uvector<SizeType> gather_rle_run_indices(SizeType const* run_ends,
                                                     unsigned int num_runs,
                                                     SizeType const* row_indices,
                                                     SizeType count,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(run_ends != nullptr, "gather_rle_run_indices: run_ends must not be null");

  rmm::device_uvector<SizeType> out(static_cast<std::size_t>(count), stream, mr);
  if (count == 0) { return out; }

  SizeType const grid = divide_round_up(count, static_cast<SizeType>(gather_block_size));
  rle_gather_run_index_kernel<<<grid, gather_block_size, 0, stream.value()>>>(
    run_ends, num_runs, row_indices, count, out.data());
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  return out;
}

}  // namespace dbcompiler
