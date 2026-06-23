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

constexpr int anchor_block_size = 128;

// Builds the per-warp start-row anchors: `warp_start_row[w] = full_offsets[w * runs_per_warp]` for
// `w < num_warps`, with a trailing sentinel `warp_start_row[num_warps] = num_rows`. `full_offsets`
// is the exclusive prefix sum of the run lengths, so its value at run index r is the absolute first
// row of run r; sampling it every `runs_per_warp` runs hands each warp tile its starting row.
__global__ void gather_warp_anchors_kernel(SizeType const* full_offsets,
                                           SizeType num_warps,
                                           SizeType runs_per_warp,
                                           SizeType num_rows,
                                           SizeType* warp_start_row)
{
  SizeType const warp_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (warp_idx > num_warps) { return; }
  warp_start_row[warp_idx] =
    warp_idx < num_warps ? full_offsets[warp_idx * runs_per_warp] : num_rows;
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

  SizeType const num_runs  = num_runs_scalar.value(stream);  // syncs the stream
  SizeType const num_warps = divide_round_up(num_runs, rle_runs_per_warp);

  // 2. Size the three sections (run_values is 8B aligned right after the 16B header; run_lengths
  // and warp_start_row are SizeType arrays, so all section starts stay naturally aligned).
  std::size_t const run_values_bytes  = static_cast<std::size_t>(num_runs) * sizeof(int64_t);
  std::size_t const run_lengths_bytes = static_cast<std::size_t>(num_runs) * sizeof(SizeType);
  std::size_t const warp_start_row_bytes =
    (static_cast<std::size_t>(num_warps) + 1) * sizeof(SizeType);

  std::size_t const run_values_offset     = rle_header_bytes;
  std::size_t const run_lengths_offset    = run_values_offset + run_values_bytes;
  std::size_t const warp_start_row_offset = run_lengths_offset + run_lengths_bytes;
  // Pad the tail so any vectorized over-read by a run-oriented kernel stays in bounds.
  std::size_t const total_blob_bytes = warp_start_row_offset + warp_start_row_bytes + 16;

  // Inflation guard: if the blob is not smaller than the dense layout the column is too run-poor
  // for RLE to help. A dense fallback is not implemented yet, so fail loudly.
  std::size_t const dense_bytes = static_cast<std::size_t>(num_rows) * sizeof(T);
  DBCOMPILER_EXPECTS(
    total_blob_bytes < dense_bytes,
    "encode_rle: column is too run-poor for RLE to help (dense fallback is not yet "
    "implemented)",
    NotImplementedError);

  // 3. Exclusive prefix sum of the run lengths, sampled into the per-warp anchors.
  rmm::device_uvector<SizeType> full_offsets(num_runs, stream, mr);
  run_cub([&](void* d_temp, std::size_t& temp_bytes) {
    return cub::DeviceScan::ExclusiveSum(d_temp,
                                         temp_bytes,
                                         run_lengths_scratch.data(),
                                         full_offsets.data(),
                                         num_runs,
                                         stream.value());
  });

  rmm::device_uvector<SizeType> warp_start_row(static_cast<std::size_t>(num_warps) + 1, stream, mr);
  SizeType const anchor_grid =
    divide_round_up(num_warps + 1, static_cast<SizeType>(anchor_block_size));
  gather_warp_anchors_kernel<<<anchor_grid, anchor_block_size, 0, stream.value()>>>(
    full_offsets.data(), num_warps, rle_runs_per_warp, num_rows, warp_start_row.data());
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  // 4. Assemble the self-describing blob: build the header on the host and copy it in, then copy
  // the three device sections into place.
  auto blob = std::make_unique<rmm::device_buffer>(total_blob_bytes, stream, mr);

  std::array<unsigned char, rle_header_bytes> header{};
  uint32_t const num_runs_u32              = static_cast<uint32_t>(num_runs);
  uint32_t const run_values_offset_u32     = static_cast<uint32_t>(run_values_offset);
  uint32_t const run_lengths_offset_u32    = static_cast<uint32_t>(run_lengths_offset);
  uint32_t const warp_start_row_offset_u32 = static_cast<uint32_t>(warp_start_row_offset);
  std::memcpy(header.data(), &num_runs_u32, sizeof(uint32_t));
  std::memcpy(
    header.data() + rle_run_values_offset_offset, &run_values_offset_u32, sizeof(uint32_t));
  std::memcpy(
    header.data() + rle_run_lengths_offset_offset, &run_lengths_offset_u32, sizeof(uint32_t));
  std::memcpy(header.data() + rle_warp_start_row_offset_offset,
              &warp_start_row_offset_u32,
              sizeof(uint32_t));

  auto* const blob_bytes = static_cast<unsigned char*>(blob->data());
  cudaMemcpyAsync(blob_bytes, header.data(), header.size(), cudaMemcpyHostToDevice, stream.value());
  cudaMemcpyAsync(blob_bytes + run_values_offset,
                  run_values_scratch.data(),
                  run_values_bytes,
                  cudaMemcpyDeviceToDevice,
                  stream.value());
  cudaMemcpyAsync(blob_bytes + run_lengths_offset,
                  run_lengths_scratch.data(),
                  run_lengths_bytes,
                  cudaMemcpyDeviceToDevice,
                  stream.value());
  cudaMemcpyAsync(blob_bytes + warp_start_row_offset,
                  warp_start_row.data(),
                  warp_start_row_bytes,
                  cudaMemcpyDeviceToDevice,
                  stream.value());
  stream.synchronize();
  return blob;
}

template std::unique_ptr<rmm::device_buffer> encode_rle<int64_t>(int64_t const*,
                                                                 SizeType,
                                                                 rmm::cuda_stream_view,
                                                                 rmm::device_async_resource_ref);

}  // namespace dbcompiler
