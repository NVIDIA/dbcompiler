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

/*
RLE decode microbenchmark.

Compares the two ways TPC-H Q21 stage 3 (the lineitem-supplier inner join) can materialize the
matched rows of an RLE-encoded int64 column:

  1. length gather (per-row): the length-format path. For each selected row it binary-searches the
     per-warp start-row anchors, then scans that warp tile's runs -- so its cost scales with the
     number of selected rows (the selectivity). The library's canonical RLE is now the offset format
     (variant 1b), so the length-format blob plus its encoder and gather live locally in this
     benchmark (see encode_rle_length / length_gather), keeping the byte layout and algorithm the
     library used before so the comparison stays honest.
  1b. offset gather: a what-if for storing each run's absolute start row instead of its length. The
     per-row in-tile linear run-length scan of (1) collapses to one bounded binary search over the
     monotonic run_offsets. To keep the cache/access comparison honest this does NOT read a side
     array bolted onto the original blob; instead a faithful standalone offset-format blob is built
     once (untimed) -- run_values plus dense run_offsets, with the run_lengths array and the
     warp_start_row anchors dropped entirely -- so the gather touches exactly the memory an
     offset-format column would occupy (see build_offset_blob / offset_gather_kernel).
  2. whole-column ("full") decode: expand the whole RLE blob back to dense. Its cost is fixed at
     ~O(num_rows) regardless of how many rows are later read. The library has no whole-column RLE
     decode, so the baseline is implemented locally as a single bandwidth-bound fused pass (one
     block per warp tile; see fused_decode_kernel).

Data source (CLI):
  - real:      <lineitem.parquet> [seed]            load lineitem.l_orderkey dense, then
                                                     length-encode it locally.
  - synthetic: --synthetic <num_rows> <mean_run_len> [seed]
                                                     generate an int64 column whose run lengths are
                                                     geometric with the given mean, then
                                                     length-encode it locally.

For each selectivity the benchmark times the per-row and offset gather variants on three position
lists that select the *same* rows but differ only in access locality:
  - sequential: a random subset sorted ascending (monotonic, random gaps).
  - strided:    every (1/selectivity)-th row (monotonic, uniform gaps).
  - random:     that subset left shuffled.
Each is compared against the constant whole-column decode time, and the crossover selectivity (where
the gather first becomes slower than full decode) is reported per ordering and per variant.
*/

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/primitive/gather.cuh>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cub/block/block_scan.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/tabulate.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using dbcompiler::SizeType;

constexpr int decode_block_size = 256;
constexpr int gather_block_size = 256;

// The selection fractions swept, covering 0.1% up to the whole column. Size is deduced so the list
// can be edited freely.
constexpr std::array selectivities = {
  0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.35, 0.5, 0.75, 1.0};

// This benchmark builds and reads its own self-describing length-format blob (and derives an
// offset-format blob from it). The library no longer keeps an on-blob header, so the header layout
// and device accessors that used to live in the deleted rle_device.cuh are re-homed here unchanged,
// keeping the timed access pattern a faithful comparison. Header (16 B): uint32 num_runs, then the
// uint32 byte offsets of the sections.
constexpr std::size_t rle_header_bytes              = 16;  ///< run_values follows the header.
constexpr unsigned int rle_num_runs_offset          = 0;   ///< header word: num_runs.
constexpr unsigned int rle_run_values_offset_offset = 4;   ///< header word: run_values byte offset.
constexpr unsigned int rle_run_offsets_offset       = 8;  ///< header word: run_offsets byte offset.

/// Reads a uint32 header field at `field_offset` bytes from the blob base.
__device__ inline unsigned int rle_header_u32(void const* blob, unsigned int field_offset)
{
  return *reinterpret_cast<unsigned int const*>(static_cast<unsigned char const*>(blob) +
                                                field_offset);
}

/// Number of runs in the column.
__device__ inline unsigned int rle_num_runs(void const* blob)
{ return rle_header_u32(blob, rle_num_runs_offset); }

/// Value of run `run_idx` (the run_values section byte offset lives in header word 1).
__device__ inline long long rle_run_value(void const* blob, unsigned int run_idx)
{
  return reinterpret_cast<long long const*>(
    static_cast<unsigned char const*>(blob) +
    rle_header_u32(blob, rle_run_values_offset_offset))[run_idx];
}

// Reads a uint32 header field at `field_offset` bytes from the blob base. The host needs a few
// fields -- num_runs to size arrays and launch grids, and the section byte offsets to reach the
// run_lengths / run_values / run_offsets sections directly -- so they are copied straight from
// their header slots.
SizeType read_header_u32(void const* blob, unsigned int field_offset, rmm::cuda_stream_view stream)
{
  SizeType value = 0;
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(&value,
                                      static_cast<unsigned char const*>(blob) + field_offset,
                                      sizeof(SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();
  return value;
}

SizeType read_num_runs(void const* blob, rmm::cuda_stream_view stream)
{ return read_header_u32(blob, rle_num_runs_offset, stream); }

// ------------------------------------------------------------------------------------------------
// Local length-format RLE implementation.
//
// The library's canonical RLE is now the offset format (run_values + per-run absolute start-row
// offsets). This benchmark still compares it against the older length format, so it keeps a
// self-contained copy of exactly what that comparison needs: the length-format encoder, the per-row
// length-format gather kernel, and the two length-only header accessors. The blob byte layout is
// identical to the library's former length format, so build_offset_blob still derives the offset
// blob from it unchanged.
//
//   [header 16B] [run_values: int64[num_runs]] [run_lengths: SizeType[num_runs]]
//   [warp_start_row: SizeType[num_warps + 1]]
//
// Header words [0] num_runs and [4] run_values byte offset reuse the local rle_num_runs_offset /
// rle_run_values_offset_offset constants; the length-only words live at [8] and [12] below.

/// Byte offset of the uint32 byte-offset of the `run_lengths` section (length format only).
constexpr unsigned int length_run_lengths_offset_offset = 8;

/// Byte offset of the uint32 byte-offset of the `warp_start_row` section (length format only).
constexpr unsigned int length_warp_start_row_offset_offset = 12;

/// Length of run `run_idx`; header word 2 locates the run_lengths section.
__device__ inline unsigned int length_run_length(void const* blob, unsigned int run_idx)
{
  return reinterpret_cast<unsigned int const*>(
    static_cast<unsigned char const*>(blob) +
    rle_header_u32(blob, length_run_lengths_offset_offset))[run_idx];
}

/// Absolute first row of the first run in warp tile `warp_idx` (the exclusive-scan anchor).
__device__ inline unsigned int length_warp_start_row(void const* blob, unsigned int warp_idx)
{
  return reinterpret_cast<unsigned int const*>(
    static_cast<unsigned char const*>(blob) +
    rle_header_u32(blob, length_warp_start_row_offset_offset))[warp_idx];
}

constexpr int anchor_block_size = 128;

// Builds the per-warp start-row anchors: warp_start_row[w] = full_offsets[w * runs_per_warp] for
// w < num_warps, with a trailing sentinel warp_start_row[num_warps] = num_rows. full_offsets is the
// exclusive prefix sum of the run lengths.
__global__ void length_anchor_kernel(SizeType const* full_offsets,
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

// Length-format RLE encoder: run-length-encode the dense int64 column, sample a per-warp start-row
// anchor every rle_runs_per_warp runs, and assemble the self-describing blob. Byte layout matches
// the library's former encode_rle exactly. Used (untimed) for both the synthetic and real data
// paths, so the timed length gather sees the same blob it always did.
std::unique_ptr<rmm::device_buffer> encode_rle_length(int64_t const* d_values,
                                                      SizeType num_rows,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(num_rows > 0, "encode_rle_length: num_rows must be positive");

  // CUB device algorithms run in two passes: one to size the temp storage, one to do the work.
  auto const run_cub = [&](auto&& launch) {
    std::size_t temp_bytes = 0;
    DBCOMPILER_CUDA_TRY(launch(nullptr, temp_bytes));
    rmm::device_buffer temp(temp_bytes, stream, mr);
    DBCOMPILER_CUDA_TRY(launch(temp.data(), temp_bytes));
  };

  // 1. Run-length-encode the column into scratch sized for the worst case (all rows distinct).
  rmm::device_uvector<int64_t> run_values_scratch(num_rows, stream, mr);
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
  SizeType const num_warps = dbcompiler::divide_round_up(num_runs, dbcompiler::rle_runs_per_warp);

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
    dbcompiler::divide_round_up(num_warps + 1, static_cast<SizeType>(anchor_block_size));
  length_anchor_kernel<<<anchor_grid, anchor_block_size, 0, stream.value()>>>(
    full_offsets.data(), num_warps, dbcompiler::rle_runs_per_warp, num_rows, warp_start_row.data());
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  // 4. Assemble the self-describing blob: build the header on the host and copy it in, then copy
  // the three device sections into place.
  auto blob = std::make_unique<rmm::device_buffer>(total_blob_bytes, stream, mr);

  std::array<unsigned char, rle_header_bytes> header{};
  uint32_t const num_runs_u32              = static_cast<uint32_t>(num_runs);
  uint32_t const run_values_offset_u32     = static_cast<uint32_t>(run_values_offset);
  uint32_t const run_lengths_offset_u32    = static_cast<uint32_t>(run_lengths_offset);
  uint32_t const warp_start_row_offset_u32 = static_cast<uint32_t>(warp_start_row_offset);
  std::memcpy(header.data() + rle_num_runs_offset, &num_runs_u32, sizeof(uint32_t));
  std::memcpy(
    header.data() + rle_run_values_offset_offset, &run_values_offset_u32, sizeof(uint32_t));
  std::memcpy(
    header.data() + length_run_lengths_offset_offset, &run_lengths_offset_u32, sizeof(uint32_t));
  std::memcpy(header.data() + length_warp_start_row_offset_offset,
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

// Per-row length-format gather: one thread per output row. Locating an arbitrary row is a two-level
// search -- binary search the per-warp start-row anchors for the warp tile containing the row, then
// scan that tile's runs (at most rle_runs_per_warp) accumulating lengths. Mirrors the library's
// former gather_decode_rle so the timed comparison is unchanged.
__global__ void length_gather_kernel(void const* blob,
                                     SizeType const* row_indices,
                                     SizeType count,
                                     int64_t* out)
{
  SizeType const output_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (output_idx >= count) { return; }
  long long const row = row_indices[output_idx];

  unsigned int const num_runs = rle_num_runs(blob);
  unsigned int const num_warps =
    (num_runs + static_cast<unsigned int>(dbcompiler::rle_runs_per_warp) - 1) /
    static_cast<unsigned int>(dbcompiler::rle_runs_per_warp);

  // Largest tile `lo` with warp_start_row[lo] <= row; warp_start_row[num_warps] == num_rows acts as
  // the upper sentinel so the search never picks an out-of-range tile.
  unsigned int lo = 0;
  unsigned int hi = num_warps;
  while (hi - lo > 1) {
    unsigned int const mid = lo + (hi - lo) / 2;
    if (static_cast<long long>(length_warp_start_row(blob, mid)) <= row) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  long long cur        = static_cast<long long>(length_warp_start_row(blob, lo));
  unsigned int run_idx = lo * static_cast<unsigned int>(dbcompiler::rle_runs_per_warp);
  while (true) {
    long long const length = static_cast<long long>(length_run_length(blob, run_idx));
    if (row < cur + length) {
      out[output_idx] = static_cast<int64_t>(rle_run_value(blob, run_idx));
      return;
    }
    cur += length;
    ++run_idx;
  }
}

std::unique_ptr<rmm::device_buffer> length_gather(void const* blob,
                                                  SizeType const* row_indices,
                                                  SizeType count,
                                                  rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr)
{
  auto out = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(count) * sizeof(int64_t), stream, mr);
  if (count == 0) { return out; }
  SizeType const grid =
    dbcompiler::divide_round_up(count, static_cast<SizeType>(gather_block_size));
  length_gather_kernel<<<grid, gather_block_size, 0, stream.value()>>>(
    blob, row_indices, count, static_cast<int64_t*>(out->data()));
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
  return out;
}

// Per-row run-boundary marker: 1 if a new run starts at this row (row 0 never does), else 0. A row
// is a boundary with probability q = 1/mean_run_len, with the repo's xxhash32 turning the row index
// into the uniform draw, so the gaps between boundaries -- the run lengths -- are geometric with
// mean mean_run_len.
struct RunMarkerOp {
  unsigned int boundary_threshold;  // q * 2^32
  unsigned int seed;
  __device__ int64_t operator()(SizeType row_idx) const
  {
    bool const is_boundary =
      row_idx != 0 &&
      dbcompiler::xxhash32(static_cast<unsigned long long>(row_idx), seed) < boundary_threshold;
    return is_boundary ? int64_t{1} : int64_t{0};
  }
};

// Builds a synthetic length-format RLE blob whose run lengths are geometric with mean
// `mean_run_len`, using the local encode_rle_length. For int64 a mean run length above 1.5 keeps
// the blob smaller than the dense column.
std::unique_ptr<rmm::device_buffer> generate_synthetic_rle(SizeType num_rows,
                                                           double mean_run_len,
                                                           uint64_t seed,
                                                           rmm::cuda_stream_view stream,
                                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(num_rows > 0, "generate_synthetic_rle: num_rows must be positive");
  DBCOMPILER_EXPECTS(
    mean_run_len > 1.5,
    "generate_synthetic_rle: mean_run_len must be > 1.5 so the RLE blob is smaller than the dense "
    "column");

  // q * 2^32; q <= 1/1.5 < 0.667 keeps the product below 2^32, so the cast does not overflow.
  unsigned int const boundary_threshold =
    static_cast<unsigned int>((1.0 / mean_run_len) * 4294967296.0);

  // dense starts as a 1 at each run boundary (0 elsewhere); an in-place inclusive scan turns that
  // into the run index of each row, which is exactly the int64 value the encoder compresses.
  rmm::device_uvector<int64_t> dense(num_rows, stream, mr);
  thrust::tabulate(rmm::exec_policy(stream, mr),
                   dense.begin(),
                   dense.end(),
                   RunMarkerOp{boundary_threshold, static_cast<unsigned int>(seed)});
  thrust::inclusive_scan(rmm::exec_policy(stream, mr), dense.begin(), dense.end(), dense.begin());

  return encode_rle_length(dense.data(), num_rows, stream, mr);
}

// Whole-column ("full") RLE decode baseline, single fused pass: one block per warp tile. The
// length-format blob already stores each tile's absolute start row (the warp_start_row anchors), so
// a block only needs an in-shared-memory prefix sum over its (at most rle_runs_per_warp) run
// lengths to recover the per-run row boundaries, then it writes the expanded values straight into
// the tile's output row range. There is no per-row index array and no global scan, so the traffic
// is ~ read run lengths + read run values + write the dense column, close to the memory-bandwidth
// bound. Blob reads go through the local length accessors and the local header accessors above.
__global__ void fused_decode_kernel(void const* blob,
                                    SizeType num_runs,
                                    SizeType num_warps,
                                    int64_t* out)
{
  using BlockScan = cub::BlockScan<SizeType, decode_block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  // Exclusive run-start rows relative to the tile; index [tile_runs] holds the tile's total rows.
  __shared__ SizeType tile_run_offsets[dbcompiler::rle_runs_per_warp + 1];
  __shared__ int64_t tile_run_values[dbcompiler::rle_runs_per_warp];

  SizeType const tile = blockIdx.x;
  if (tile >= num_warps) { return; }

  SizeType const run_begin  = tile * static_cast<SizeType>(dbcompiler::rle_runs_per_warp);
  SizeType const runs_avail = num_runs - run_begin;
  SizeType const tile_runs  = runs_avail < static_cast<SizeType>(dbcompiler::rle_runs_per_warp)
                                ? runs_avail
                                : static_cast<SizeType>(dbcompiler::rle_runs_per_warp);
  SizeType const row_begin  = length_warp_start_row(blob, tile);
  SizeType const row_end    = length_warp_start_row(blob, tile + 1);

  // Exclusive prefix sum of this tile's run lengths -> each run's first row relative to row_begin.
  SizeType const my_length =
    threadIdx.x < tile_runs ? length_run_length(blob, run_begin + threadIdx.x) : SizeType{0};
  SizeType my_offset = 0;
  BlockScan(scan_storage).ExclusiveSum(my_length, my_offset);
  if (threadIdx.x <= tile_runs) { tile_run_offsets[threadIdx.x] = my_offset; }
  if (threadIdx.x < tile_runs) {
    tile_run_values[threadIdx.x] =
      static_cast<int64_t>(rle_run_value(blob, run_begin + threadIdx.x));
  }
  __syncthreads();

  // Each thread writes a strided subset of the tile's rows, locating its run by binary searching
  // the per-run offsets in shared memory (at most rle_runs_per_warp entries).
  SizeType const tile_rows = row_end - row_begin;
  for (SizeType row = threadIdx.x; row < tile_rows; row += blockDim.x) {
    SizeType lo = 0;          // invariant: tile_run_offsets[lo] <= row < tile_run_offsets[hi]
    SizeType hi = tile_runs;  // so lo converges to the run containing this row
    while (hi - lo > 1) {
      SizeType const mid = lo + (hi - lo) / 2;
      if (tile_run_offsets[mid] <= row) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    out[row_begin + row] = tile_run_values[lo];
  }
}

// Whole-column ("full") RLE decode baseline: expand the blob back to a dense int64 column in a
// single bandwidth-bound pass (see fused_decode_kernel).
std::unique_ptr<rmm::device_buffer> full_decode_rle(void const* blob,
                                                    SizeType num_runs,
                                                    SizeType num_rows,
                                                    rmm::cuda_stream_view stream,
                                                    rmm::device_async_resource_ref mr)
{
  auto out = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(num_rows) * sizeof(int64_t), stream, mr);
  SizeType const num_warps = dbcompiler::divide_round_up(num_runs, dbcompiler::rle_runs_per_warp);
  fused_decode_kernel<<<num_warps, decode_block_size, 0, stream.value()>>>(
    blob, num_runs, num_warps, static_cast<int64_t*>(out->data()));
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
  return out;
}

// Builds a standalone "offset format" RLE blob from the existing length-format one, so
// offset_gather reads exactly the memory an offset-format column would occupy -- nothing else
// competing for cache. The layout drops what the offset format makes redundant: each run's length
// is replaced by its absolute start row (run_offsets = exclusive prefix sum of the lengths,
// trailing sentinel = num_rows), and the warp_start_row anchors are not stored at all. run_values
// is copied verbatim.
//
//   [header: 3 x u32, padded to 16B] [run_values: int64 * num_runs] [run_offsets: u32 *
//   (num_runs+1)]
//
// The header reuses the local slot offsets so read_header_u32 with the same constants finds them:
// [0] = num_runs, [rle_run_values_offset_offset] = run_values byte offset, and header word 3
// [rle_run_offsets_offset] holds the run_offsets byte offset. This is one-time setup (the cost of
// having the column in offset form) and is excluded from every timed gather.
std::unique_ptr<rmm::device_buffer> build_offset_blob(void const* blob,
                                                      SizeType num_runs,
                                                      SizeType num_rows,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr)
{
  SizeType const src_run_values_offset =
    read_header_u32(blob, rle_run_values_offset_offset, stream);
  SizeType const src_run_lengths_offset =
    read_header_u32(blob, length_run_lengths_offset_offset, stream);
  int64_t const* const src_run_values = reinterpret_cast<int64_t const*>(
    static_cast<unsigned char const*>(blob) + src_run_values_offset);
  SizeType const* const src_run_lengths = reinterpret_cast<SizeType const*>(
    static_cast<unsigned char const*>(blob) + src_run_lengths_offset);

  // The header is 3 uint32 -- num_runs, the run_values byte offset, and the run_offsets byte offset
  // (no warp_start_row field; the offset format makes the anchors redundant). It is padded up so
  // the int64 run_values that follow stay 8-byte aligned.
  std::size_t const header_bytes   = dbcompiler::align_up(3 * sizeof(SizeType), alignof(int64_t));
  std::size_t const values_bytes   = static_cast<std::size_t>(num_runs) * sizeof(int64_t);
  std::size_t const offsets_bytes  = (static_cast<std::size_t>(num_runs) + 1) * sizeof(SizeType);
  std::size_t const values_offset  = header_bytes;
  std::size_t const offsets_offset = values_offset + values_bytes;
  std::size_t const blob_bytes     = offsets_offset + offsets_bytes;

  auto offset_blob          = std::make_unique<rmm::device_buffer>(blob_bytes, stream, mr);
  unsigned char* const base = static_cast<unsigned char*>(offset_blob->data());

  // Written contiguously the three fields land on byte offsets 0 / 4 / 8, i.e. the repo's num_runs,
  // run_values, and run_offsets header slots respectively.
  std::array<SizeType, 3> const header = {
    num_runs, static_cast<SizeType>(values_offset), static_cast<SizeType>(offsets_offset)};
  DBCOMPILER_CUDA_TRY(
    cudaMemcpyAsync(base, header.data(), sizeof(header), cudaMemcpyHostToDevice, stream.value()));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    base + values_offset, src_run_values, values_bytes, cudaMemcpyDeviceToDevice, stream.value()));

  // run_offsets = exclusive prefix sum of the source run lengths; trailing sentinel = num_rows (the
  // upper bound for the gather's binary search).
  SizeType* const dst_run_offsets = reinterpret_cast<SizeType*>(base + offsets_offset);
  thrust::exclusive_scan(
    rmm::exec_policy(stream, mr), src_run_lengths, src_run_lengths + num_runs, dst_run_offsets);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(dst_run_offsets + num_runs,
                                      &num_rows,
                                      sizeof(SizeType),
                                      cudaMemcpyHostToDevice,
                                      stream.value()));

  stream.synchronize();  // header/sentinel come from host stack vars; keep them alive until done
  return offset_blob;
}

// Offset-format gather: one thread per output row binary-searches the dense run_offsets to find the
// run containing the row, then reads that run's value. This is what the length gather becomes when
// the blob stores each run's absolute start row instead of its length -- the per-row in-tile linear
// run-length scan collapses to a single bounded binary search (run_offsets is monotonic).
__global__ void offset_gather_kernel(SizeType const* run_offsets,
                                     SizeType num_runs,
                                     int64_t const* run_values,
                                     SizeType const* row_indices,
                                     SizeType count,
                                     int64_t* out)
{
  SizeType const output_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (output_idx >= count) { return; }
  SizeType const row = row_indices[output_idx];

  // Largest lo with run_offsets[lo] <= row; run_offsets[num_runs] == num_rows is the upper
  // sentinel.
  SizeType lo = 0;
  SizeType hi = num_runs;
  while (hi - lo > 1) {
    SizeType const mid = lo + (hi - lo) / 2;
    if (run_offsets[mid] <= row) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  out[output_idx] = run_values[lo];
}

std::unique_ptr<rmm::device_buffer> offset_gather(SizeType const* run_offsets,
                                                  SizeType num_runs,
                                                  int64_t const* run_values,
                                                  SizeType const* row_indices,
                                                  SizeType count,
                                                  rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr)
{
  auto out = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(count) * sizeof(int64_t), stream, mr);
  if (count == 0) { return out; }
  SizeType const grid =
    dbcompiler::divide_round_up(count, static_cast<SizeType>(gather_block_size));
  offset_gather_kernel<<<grid, gather_block_size, 0, stream.value()>>>(
    run_offsets, num_runs, run_values, row_indices, count, static_cast<int64_t*>(out->data()));
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
  return out;
}

// Runs `op` a few times for warmup, then times it `reps` times with CUDA events and returns the
// fastest sample in milliseconds. `op` must enqueue all its work on `stream`.
template <typename Fn>
double time_op_min_ms(int warmup, int reps, rmm::cuda_stream_view stream, Fn&& op)
{
  cudaEvent_t start = nullptr;
  cudaEvent_t stop  = nullptr;
  DBCOMPILER_CUDA_TRY(cudaEventCreate(&start));
  DBCOMPILER_CUDA_TRY(cudaEventCreate(&stop));

  for (int warmup_idx = 0; warmup_idx < warmup; ++warmup_idx) {
    op();
  }
  stream.synchronize();

  double best_ms = std::numeric_limits<double>::infinity();
  for (int rep_idx = 0; rep_idx < reps; ++rep_idx) {
    DBCOMPILER_CUDA_TRY(cudaEventRecord(start, stream.value()));
    op();
    DBCOMPILER_CUDA_TRY(cudaEventRecord(stop, stream.value()));
    DBCOMPILER_CUDA_TRY(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    DBCOMPILER_CUDA_TRY(cudaEventElapsedTime(&elapsed_ms, start, stop));
    best_ms = std::min(best_ms, static_cast<double>(elapsed_ms));
  }

  DBCOMPILER_CUDA_TRY(cudaEventDestroy(start));
  DBCOMPILER_CUDA_TRY(cudaEventDestroy(stop));
  return best_ms;
}

// Sentinels for the crossover search: gather never loses (faster across the whole sweep), or gather
// already loses at the smallest swept selectivity.
constexpr double crossover_none      = -1.0;
constexpr double crossover_below_min = -2.0;

// Approximate selectivity at which `gather_ms` first reaches `full_ms` (linearly interpolated
// between the two bracketing swept points).
double crossover_selectivity(std::vector<double> const& gather_ms, double full_ms)
{
  for (std::size_t point_idx = 0; point_idx < gather_ms.size(); ++point_idx) {
    if (gather_ms[point_idx] >= full_ms) {
      if (point_idx == 0) { return crossover_below_min; }
      double const x0 = selectivities[point_idx - 1];
      double const x1 = selectivities[point_idx];
      double const y0 = gather_ms[point_idx - 1];
      double const y1 = gather_ms[point_idx];
      if (y1 == y0) { return x1; }
      double const fraction = (full_ms - y0) / (y1 - y0);
      return x0 + fraction * (x1 - x0);
    }
  }
  return crossover_none;
}

void print_crossover(char const* label, double crossover)
{
  if (crossover == crossover_none) {
    std::cout << label << ": no crossover up to 100% (gather always faster than full decode)\n";
  } else if (crossover == crossover_below_min) {
    std::cout << label
              << ": gather already slower than full decode at the smallest swept "
                 "selectivity\n";
  } else {
    std::printf("%s: ~%.4f%% of rows\n", label, crossover * 100.0);
  }
}

// Verifies a gather variant against the whole-column decode baseline on a small random sample: both
// must report the same value for the same rows. `gather(rows, count)` produces the gathered buffer
// for the variant under test.
template <typename GatherFn>
bool verify_decode(int64_t const* full_decoded,
                   SizeType num_rows,
                   uint64_t seed,
                   rmm::cuda_stream_view stream,
                   rmm::device_async_resource_ref mr,
                   GatherFn&& gather)
{
  SizeType const sample_count = std::min<SizeType>(num_rows, 8192);
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<SizeType> row_dist(0, num_rows - 1);
  std::vector<SizeType> sample_rows(sample_count);
  for (SizeType sample_idx = 0; sample_idx < sample_count; ++sample_idx) {
    sample_rows[sample_idx] = row_dist(rng);
  }

  rmm::device_uvector<SizeType> d_sample_rows(sample_count, stream, mr);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(d_sample_rows.data(),
                                      sample_rows.data(),
                                      static_cast<std::size_t>(sample_count) * sizeof(SizeType),
                                      cudaMemcpyHostToDevice,
                                      stream.value()));

  auto gathered = gather(d_sample_rows.data(), sample_count);

  rmm::device_uvector<int64_t> full_sample(sample_count, stream, mr);
  dbcompiler::detail::launch_gather<int64_t>(
    full_decoded, d_sample_rows.data(), full_sample.data(), sample_count, stream);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());

  std::vector<int64_t> host_gathered(sample_count);
  std::vector<int64_t> host_full(sample_count);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_gathered.data(),
                                      gathered->data(),
                                      static_cast<std::size_t>(sample_count) * sizeof(int64_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_full.data(),
                                      full_sample.data(),
                                      static_cast<std::size_t>(sample_count) * sizeof(int64_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();

  return host_gathered == host_full;
}

}  // namespace

int main(int argc, char** argv)
{
  bool const synthetic = argc >= 2 && argv[1] != nullptr && std::string(argv[1]) == "--synthetic";

  auto const print_usage = [&] {
    char const* prog = argc > 0 ? argv[0] : "rle_decode_benchmark";
    std::cerr << "usage: " << prog << " <lineitem.parquet> [seed]\n"
              << "       " << prog << " --synthetic <num_rows> <mean_run_len> [seed]\n";
  };

  std::string lineitem_path;
  SizeType synthetic_rows       = 0;
  double synthetic_mean_run_len = 0.0;
  uint64_t seed                 = 0xC0FFEEULL;

  if (synthetic) {
    if (argc < 4) {
      print_usage();
      return 1;
    }
    unsigned long long const rows_arg = std::stoull(argv[2]);
    DBCOMPILER_EXPECTS(rows_arg > 0 && rows_arg <= std::numeric_limits<SizeType>::max(),
                       "--synthetic num_rows is out of range for SizeType");
    synthetic_rows         = static_cast<SizeType>(rows_arg);
    synthetic_mean_run_len = std::stod(argv[3]);
    if (argc > 4) { seed = std::stoull(argv[4]); }
  } else {
    if (argc < 2 || argv[1] == nullptr) {
      print_usage();
      return 1;
    }
    lineitem_path = argv[1];
    if (argc > 2) { seed = std::stoull(argv[2]); }
  }

  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));

  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  rmm::mr::cuda_memory_resource cuda_mr;
  std::size_t free_bytes  = 0;
  std::size_t total_bytes = 0;
  DBCOMPILER_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  constexpr std::size_t pool_alignment = 256;
  std::size_t const pool_size          = dbcompiler::align_up(
    dbcompiler::divide_round_up(total_bytes * 9, std::size_t{10}), pool_alignment);
  rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource> pool_mr{&cuda_mr, pool_size};
  rmm::device_async_resource_ref mr{&pool_mr};

  using dbcompiler::Compression;
  using dbcompiler::DataType;

  // Resolve the length-format RLE blob from whichever source was requested. length_blob owns the
  // underlying memory for both paths and must outlive its use below.
  dbcompiler::Catalog catalog;
  std::unique_ptr<rmm::device_buffer> length_blob;
  void const* blob       = nullptr;
  SizeType num_rows      = 0;
  std::size_t blob_bytes = 0;

  if (synthetic) {
    length_blob = generate_synthetic_rle(synthetic_rows, synthetic_mean_run_len, seed, stream, mr);
    num_rows    = synthetic_rows;
  } else {
    // Load lineitem.l_orderkey dense (uncompressed), then length-encode it locally -- the library's
    // canonical RLE is the offset format now, so the length-format blob this benchmark compares
    // against is built here. A large soft row limit keeps the whole column in a single partition.
    catalog.register_table("lineitem",
                           {{"l_orderkey", DataType{DataType::INT64}, Compression::NONE}});
    dbcompiler::load_parquet_to_catalog(catalog,
                                        "lineitem",
                                        {lineitem_path},
                                        {"l_orderkey"},
                                        /*soft_row_limit=*/std::size_t{1} << 30,
                                        stream,
                                        mr,
                                        mr);

    auto const& partitions = catalog.get_partitions("lineitem");
    DBCOMPILER_EXPECTS(partitions.size() == 1, "expected lineitem to load as a single partition");
    dbcompiler::Column const* orderkey_column = partitions.front()->column(0);
    DBCOMPILER_EXPECTS(orderkey_column->data_compression() == Compression::NONE,
                       "expected l_orderkey to load uncompressed (dense)");
    num_rows = orderkey_column->num_rows();
    length_blob =
      encode_rle_length(static_cast<int64_t const*>(orderkey_column->data()), num_rows, stream, mr);
  }
  blob       = length_blob->data();
  blob_bytes = length_blob->size();

  SizeType const num_runs  = read_num_runs(blob, stream);
  double const avg_run_len = static_cast<double>(num_rows) / static_cast<double>(num_runs);

  if (synthetic) {
    std::printf(
      "synthetic geometric RLE decode microbenchmark (requested mean_run_len=%.3f, "
      "seed=%llu)\n",
      synthetic_mean_run_len,
      static_cast<unsigned long long>(seed));
  } else {
    std::cout << "lineitem.l_orderkey RLE decode microbenchmark\n";
  }
  std::printf(
    "rows=%u  runs=%u  avg_run_len=%.3f  blob=%.2f MiB  dense=%.2f MiB\n",
    num_rows,
    num_runs,
    avg_run_len,
    static_cast<double>(blob_bytes) / (1024.0 * 1024.0),
    static_cast<double>(static_cast<std::size_t>(num_rows) * sizeof(int64_t)) / (1024.0 * 1024.0));

  // Offset-format stand-in: build a standalone offset-format blob once (untimed) -- run_values plus
  // dense run_offsets, with the run_lengths array and warp_start_row anchors dropped -- so
  // offset_gather reads exactly the memory footprint an offset-format column would have (keeping
  // the cache/access comparison honest). The blob and its derived pointers must outlive the sweep.
  std::unique_ptr<rmm::device_buffer> offset_blob =
    build_offset_blob(blob, num_runs, num_rows, stream, mr);
  SizeType const offset_run_offsets_off =
    read_header_u32(offset_blob->data(), rle_run_offsets_offset, stream);
  SizeType const offset_run_values_off =
    read_header_u32(offset_blob->data(), rle_run_values_offset_offset, stream);
  SizeType const* const run_offsets = reinterpret_cast<SizeType const*>(
    static_cast<unsigned char const*>(offset_blob->data()) + offset_run_offsets_off);
  int64_t const* const run_values = reinterpret_cast<int64_t const*>(
    static_cast<unsigned char const*>(offset_blob->data()) + offset_run_values_off);

  constexpr int warmup_reps = 2;
  constexpr int timed_reps  = 7;

  // Whole-column decode baseline: time it, and keep the last decoded column alive to verify the
  // gather path against it.
  std::unique_ptr<rmm::device_buffer> full_decoded_buffer;
  double const full_decode_ms = time_op_min_ms(warmup_reps, timed_reps, stream, [&] {
    full_decoded_buffer = full_decode_rle(blob, num_runs, num_rows, stream, mr);
  });

  int64_t const* const full_decoded = static_cast<int64_t const*>(full_decoded_buffer->data());
  bool const verified               = verify_decode(
    full_decoded, num_rows, seed, stream, mr, [&](SizeType const* rows, SizeType count) {
      return length_gather(blob, rows, count, stream, mr);
    });
  bool const verified_offset = verify_decode(
    full_decoded, num_rows, seed, stream, mr, [&](SizeType const* rows, SizeType count) {
      return offset_gather(run_offsets, num_runs, run_values, rows, count, stream, mr);
    });
  full_decoded_buffer.reset();  // free ~num_rows * 8 bytes before the sweep
  std::cout << "verification (length gather vs full decode on a random sample): "
            << (verified ? "OK" : "FAILED") << "\n";
  std::cout << "verification (offset gather vs full decode on a random sample): "
            << (verified_offset ? "OK" : "FAILED") << "\n";
  DBCOMPILER_EXPECTS(verified, "whole-column decode disagrees with length gather");
  DBCOMPILER_EXPECTS(verified_offset, "whole-column decode disagrees with offset gather");

  std::printf("full_decode_ms (whole column, selectivity-independent) = %.4f\n\n", full_decode_ms);

  // One random permutation of [0, num_rows); each selectivity selects a prefix of it. Sequential =
  // that prefix sorted ascending, random = the prefix as permuted (same rows, different locality).
  std::vector<SizeType> permutation(num_rows);
  std::iota(permutation.begin(), permutation.end(), SizeType{0});
  std::shuffle(permutation.begin(), permutation.end(), std::mt19937_64(seed));

  // Differences are gather minus the constant whole-column decode time (printed once above):
  // negative means gather is faster than full decode, positive means slower (the crossover is where
  // it reaches 0).
  std::printf("%-14s %-14s %-16s %-16s %-16s %-16s %-16s %-16s\n",
              "selectivity(%)",
              "count",
              "gather_seq_ms",
              "seq-full_ms",
              "gather_strided_ms",
              "strided-full_ms",
              "gather_rand_ms",
              "rand-full_ms");

  std::vector<double> gather_seq_ms(selectivities.size());
  std::vector<double> gather_strided_ms(selectivities.size());
  std::vector<double> gather_rand_ms(selectivities.size());
  std::vector<double> offset_seq_ms(selectivities.size());
  std::vector<double> offset_strided_ms(selectivities.size());
  std::vector<double> offset_rand_ms(selectivities.size());

  for (std::size_t point_idx = 0; point_idx < selectivities.size(); ++point_idx) {
    double const selectivity = selectivities[point_idx];
    SizeType const count =
      std::max<SizeType>(1, static_cast<SizeType>(selectivity * static_cast<double>(num_rows)));

    rmm::device_uvector<SizeType> random_indices(count, stream, mr);
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(random_indices.data(),
                                        permutation.data(),
                                        static_cast<std::size_t>(count) * sizeof(SizeType),
                                        cudaMemcpyHostToDevice,
                                        stream.value()));

    rmm::device_uvector<SizeType> sequential_indices(count, stream, mr);
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(sequential_indices.data(),
                                        random_indices.data(),
                                        static_cast<std::size_t>(count) * sizeof(SizeType),
                                        cudaMemcpyDeviceToDevice,
                                        stream.value()));
    thrust::sort(
      rmm::exec_policy(stream, mr), sequential_indices.data(), sequential_indices.data() + count);

    // Strided: every stride-th row, so the same count of rows but with exactly uniform gaps.
    // (count - 1) * stride < num_rows keeps every index in range.
    rmm::device_uvector<SizeType> strided_indices(count, stream, mr);
    SizeType const stride = std::max<SizeType>(1, num_rows / count);
    thrust::sequence(rmm::exec_policy(stream, mr),
                     strided_indices.data(),
                     strided_indices.data() + count,
                     SizeType{0},
                     stride);

    double const seq_ms     = time_op_min_ms(warmup_reps, timed_reps, stream, [&] {
      auto decoded = length_gather(blob, sequential_indices.data(), count, stream, mr);
    });
    double const strided_ms = time_op_min_ms(warmup_reps, timed_reps, stream, [&] {
      auto decoded = length_gather(blob, strided_indices.data(), count, stream, mr);
    });
    double const rand_ms    = time_op_min_ms(warmup_reps, timed_reps, stream, [&] {
      auto decoded = length_gather(blob, random_indices.data(), count, stream, mr);
    });

    gather_seq_ms[point_idx]     = seq_ms;
    gather_strided_ms[point_idx] = strided_ms;
    gather_rand_ms[point_idx]    = rand_ms;

    double const offset_seq     = time_op_min_ms(warmup_reps, timed_reps, stream, [&] {
      auto decoded = offset_gather(
        run_offsets, num_runs, run_values, sequential_indices.data(), count, stream, mr);
    });
    double const offset_strided = time_op_min_ms(warmup_reps, timed_reps, stream, [&] {
      auto decoded =
        offset_gather(run_offsets, num_runs, run_values, strided_indices.data(), count, stream, mr);
    });
    double const offset_rand    = time_op_min_ms(warmup_reps, timed_reps, stream, [&] {
      auto decoded =
        offset_gather(run_offsets, num_runs, run_values, random_indices.data(), count, stream, mr);
    });

    offset_seq_ms[point_idx]     = offset_seq;
    offset_strided_ms[point_idx] = offset_strided;
    offset_rand_ms[point_idx]    = offset_rand;

    std::printf("%-14.3f %-14u %-16.4f %-+16.4f %-16.4f %-+16.4f %-16.4f %-+16.4f\n",
                selectivity * 100.0,
                count,
                seq_ms,
                seq_ms - full_decode_ms,
                strided_ms,
                strided_ms - full_decode_ms,
                rand_ms,
                rand_ms - full_decode_ms);
  }

  std::cout << "\n";
  print_crossover("crossover (sequential)", crossover_selectivity(gather_seq_ms, full_decode_ms));
  print_crossover("crossover (strided)   ",
                  crossover_selectivity(gather_strided_ms, full_decode_ms));
  print_crossover("crossover (random)    ", crossover_selectivity(gather_rand_ms, full_decode_ms));

  // Offset-format gather: same position lists and same full-decode baseline, but each row is
  // resolved by one binary search over the dense run_offsets (read from the faithful offset blob)
  // instead of the per-warp anchor search plus in-tile run-length scan. Differences are again
  // offset gather minus the constant full decode.
  std::printf("\n%-14s %-14s %-16s %-16s %-16s %-16s %-16s %-16s\n",
              "selectivity(%)",
              "count",
              "offset_seq_ms",
              "seq-full_ms",
              "offset_strided_ms",
              "strided-full_ms",
              "offset_rand_ms",
              "rand-full_ms");
  for (std::size_t point_idx = 0; point_idx < selectivities.size(); ++point_idx) {
    double const selectivity = selectivities[point_idx];
    SizeType const count =
      std::max<SizeType>(1, static_cast<SizeType>(selectivity * static_cast<double>(num_rows)));
    std::printf("%-14.3f %-14u %-16.4f %-+16.4f %-16.4f %-+16.4f %-16.4f %-+16.4f\n",
                selectivity * 100.0,
                count,
                offset_seq_ms[point_idx],
                offset_seq_ms[point_idx] - full_decode_ms,
                offset_strided_ms[point_idx],
                offset_strided_ms[point_idx] - full_decode_ms,
                offset_rand_ms[point_idx],
                offset_rand_ms[point_idx] - full_decode_ms);
  }

  std::cout << "\n";
  print_crossover("offset crossover (sequential)",
                  crossover_selectivity(offset_seq_ms, full_decode_ms));
  print_crossover("offset crossover (strided)   ",
                  crossover_selectivity(offset_strided_ms, full_decode_ms));
  print_crossover("offset crossover (random)    ",
                  crossover_selectivity(offset_rand_ms, full_decode_ms));

  return 0;
}
