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
#include <dbcompiler/compression/rle_device.cuh>
#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace dbcompiler {
namespace {

constexpr int gather_block_size = 256;

// One thread per output row: decode the value of the run containing row `row_indices[output_idx]`.
// `run_offsets` is the monotonically increasing exclusive prefix sum of the run lengths with a
// trailing sentinel equal to num_rows, so locating an arbitrary row is a single binary search.
template <typename T>
__global__ void rle_gather_decode_kernel(void const* blob,
                                         SizeType const* row_indices,
                                         SizeType count,
                                         T* out)
{
  SizeType const output_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (output_idx >= count) { return; }
  long long const row = row_indices[output_idx];

  unsigned int const num_runs = rle_num_runs(blob);

  // Largest run `lo` with run_offset(lo) <= row; run_offset(num_runs) == num_rows is the upper
  // sentinel so the search always lands on a real run.
  unsigned int lo = 0;
  unsigned int hi = num_runs;
  while (hi - lo > 1) {
    unsigned int const mid = lo + (hi - lo) / 2;
    if (static_cast<long long>(rle_run_offset(blob, mid)) <= row) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  out[output_idx] = static_cast<T>(rle_run_value(blob, lo));
}

}  // namespace

template <typename T>
std::unique_ptr<rmm::device_buffer> encode_rle(T const* d_values,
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

  // 2. Size the two sections. run_values is 8B aligned right after the 16B header; run_offsets is a
  // SizeType array of num_runs + 1 entries (the per-run start rows plus a trailing num_rows
  // sentinel), naturally aligned after run_values. The blob stores no run_lengths and no per-warp
  // anchors.
  std::size_t const run_values_bytes  = static_cast<std::size_t>(num_runs) * sizeof(int64_t);
  std::size_t const run_offsets_bytes = (static_cast<std::size_t>(num_runs) + 1) * sizeof(SizeType);

  std::size_t const run_values_offset  = rle_header_bytes;
  std::size_t const run_offsets_offset = run_values_offset + run_values_bytes;
  // Pad the tail so any vectorized over-read by a run-oriented kernel stays in bounds.
  std::size_t const total_blob_bytes = run_offsets_offset + run_offsets_bytes + 16;

  // Inflation guard: if the blob is not smaller than the dense layout the column is too run-poor
  // for RLE to help. A dense fallback is not implemented yet, so fail loudly.
  std::size_t const dense_bytes = static_cast<std::size_t>(num_rows) * sizeof(T);
  DBCOMPILER_EXPECTS(
    total_blob_bytes < dense_bytes,
    "encode_rle: column is too run-poor for RLE to help (dense fallback is not yet "
    "implemented)",
    NotImplementedError);

  // 3. Exclusive prefix sum of the run lengths gives each run's absolute start row; the entry at
  // num_runs is the trailing sentinel equal to num_rows (the total length), which bounds the last
  // run during lookup.
  rmm::device_uvector<SizeType> run_offsets(static_cast<std::size_t>(num_runs) + 1, stream, mr);
  run_cub([&](void* d_temp, std::size_t& temp_bytes) {
    return cub::DeviceScan::ExclusiveSum(
      d_temp, temp_bytes, run_lengths_scratch.data(), run_offsets.data(), num_runs, stream.value());
  });
  // ExclusiveSum writes entries [0, num_runs); set the sentinel at num_runs to num_rows.
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(run_offsets.data() + num_runs,
                                      &num_rows,
                                      sizeof(SizeType),
                                      cudaMemcpyHostToDevice,
                                      stream.value()));

  // 4. Assemble the self-describing blob: build the header on the host and copy it in, then copy
  // the two device sections into place. The header stores the run_offsets section's byte offset at
  // `rle_run_offsets_offset`.
  auto blob = std::make_unique<rmm::device_buffer>(total_blob_bytes, stream, mr);

  std::array<unsigned char, rle_header_bytes> header{};
  uint32_t const num_runs_u32           = static_cast<uint32_t>(num_runs);
  uint32_t const run_values_offset_u32  = static_cast<uint32_t>(run_values_offset);
  uint32_t const run_offsets_offset_u32 = static_cast<uint32_t>(run_offsets_offset);
  std::memcpy(header.data() + rle_num_runs_offset, &num_runs_u32, sizeof(uint32_t));
  std::memcpy(
    header.data() + rle_run_values_offset_offset, &run_values_offset_u32, sizeof(uint32_t));
  std::memcpy(header.data() + rle_run_offsets_offset, &run_offsets_offset_u32, sizeof(uint32_t));

  auto* const blob_bytes = static_cast<unsigned char*>(blob->data());
  cudaMemcpyAsync(blob_bytes, header.data(), header.size(), cudaMemcpyHostToDevice, stream.value());
  cudaMemcpyAsync(blob_bytes + run_values_offset,
                  run_values_scratch.data(),
                  run_values_bytes,
                  cudaMemcpyDeviceToDevice,
                  stream.value());
  cudaMemcpyAsync(blob_bytes + run_offsets_offset,
                  run_offsets.data(),
                  run_offsets_bytes,
                  cudaMemcpyDeviceToDevice,
                  stream.value());
  stream.synchronize();
  return blob;
}

template std::unique_ptr<rmm::device_buffer> encode_rle<int64_t>(int64_t const*,
                                                                 SizeType,
                                                                 rmm::cuda_stream_view,
                                                                 rmm::device_async_resource_ref);

template <typename T>
std::unique_ptr<rmm::device_buffer> gather_decode_rle(void const* blob,
                                                      SizeType const* row_indices,
                                                      SizeType count,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(blob != nullptr, "gather_decode_rle: blob must not be null");

  auto out =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(count) * sizeof(T), stream, mr);
  if (count == 0) { return out; }

  SizeType const grid = divide_round_up(count, static_cast<SizeType>(gather_block_size));
  rle_gather_decode_kernel<T><<<grid, gather_block_size, 0, stream.value()>>>(
    blob, row_indices, count, static_cast<T*>(out->data()));
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  return out;
}

template std::unique_ptr<rmm::device_buffer> gather_decode_rle<int64_t>(
  void const*, SizeType const*, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);

}  // namespace dbcompiler
