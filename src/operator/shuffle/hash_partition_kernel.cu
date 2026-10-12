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

#include "../tma_preload.cuh"
#include "partition_metadata.hpp"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cub/block/block_radix_rank.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/barrier>
#include <cuda/ptx>

#include <cstddef>
#include <cstdint>

namespace dbcompiler {

extern "C" __device__ uint32_t row_hash(ColumnLayout const* cols,
                                        void const* shared_base,
                                        SizeType local_idx,
                                        SizeType global_idx);

namespace {

constexpr int rank_bits = 7;
// Reserve one bin for rows outside the current window, including the final batch's padding.
constexpr SizeType partitions_per_pass = (1U << rank_bits) - 1;

struct PartitionDigitExtractor {
  SizeType partition_begin;

  __device__ uint32_t Digit(SizeType partition) const
  { return min(partition - partition_begin, partitions_per_pass); }
};

}  // namespace

// Rank bounded windows of partition IDs without exchanging sorted keys or row IDs. Windows
// share the same batch-local row space and range list. Sparse gaps are skipped, so the histogram
// size is independent of the logical partition count.
extern "C" __global__ void hash_partition_kernel(__grid_constant__ const ColumnLayout columns,
                                                 SizeType num_rows,
                                                 SizeType preload_rows,
                                                 SizeType num_partitions,
                                                 SizeType* row_metadata,
                                                 BatchPartitionRange* batch_ranges,
                                                 SizeType* batch_partition_counts,
                                                 SizeType* partition_counts)
{
  constexpr SizeType warp_size     = 32;
  constexpr SizeType rows_per_warp = warp_size * hash_partition_rows_per_thread;
  static_assert(hash_partition_block_size % warp_size == 0);
  using BatchRank =
    cub::BlockRadixRankMatchEarlyCounts<hash_partition_block_size, rank_bits, false>;
  using BatchScan   = cub::BlockScan<int, hash_partition_block_size>;
  using BatchReduce = cub::BlockReduce<SizeType, hash_partition_block_size>;
  static_assert(BatchRank::BINS_TRACKED_PER_THREAD == 1);
  extern __shared__ __align__(16) std::byte tile_buffer[];
  __shared__ union {
    SizeType hashes[hash_partition_batch_rows];
    BatchRank::TempStorage rank;
    BatchScan::TempStorage scan;
    BatchReduce::TempStorage reduce;
  } shared;
  __shared__ SizeType pass_rows;
  __shared__ SizeType next_partition;
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
  if (threadIdx.x == 0) {
    init(&barrier, blockDim.x);
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }
  __syncthreads();

  SizeType const first_row   = (threadIdx.x / warp_size) * rows_per_warp + threadIdx.x % warp_size;
  SizeType const num_batches = divide_round_up(num_rows, hash_partition_batch_rows);
  SizeType const partition_capacity = batch_partition_capacity(num_partitions);
  for (SizeType batch_idx = blockIdx.x; batch_idx < num_batches; batch_idx += gridDim.x) {
    SizeType const batch_start = batch_idx * hash_partition_batch_rows;
    SizeType const batch_rows  = min(hash_partition_batch_rows, num_rows - batch_start);
    for (SizeType preload_start = 0; preload_start < batch_rows; preload_start += preload_rows) {
      SizeType const staged_rows = min(preload_rows, batch_rows - preload_start);
      barrier.wait(
        stage_tile(barrier, tile_buffer, columns, batch_start + preload_start, staged_rows));
      for (SizeType local_row = threadIdx.x; local_row < staged_rows; local_row += blockDim.x) {
        SizeType const batch_row = preload_start + local_row;
        uint32_t const hash = row_hash(&columns, tile_buffer, local_row, batch_start + batch_row);
        shared.hashes[batch_row] = static_cast<SizeType>(hash % num_partitions);
      }
      __syncthreads();
    }

    // Each warp owns consecutive rows, making hash loads and metadata writes coalesced.
    SizeType partitions[hash_partition_rows_per_thread];
#pragma unroll
    for (SizeType item_idx = 0; item_idx < hash_partition_rows_per_thread; ++item_idx) {
      SizeType const local_row = first_row + item_idx * warp_size;
      partitions[item_idx]     = local_row < batch_rows ? shared.hashes[local_row] : UINT32_MAX;
    }
    __syncthreads();

    BatchPartitionRange* const ranges =
      batch_ranges + static_cast<std::size_t>(batch_idx) * partition_capacity;
    SizeType partition_begin = 0;
    SizeType shared_begin    = 0;
    SizeType range_begin     = 0;
    while (partition_begin < num_partitions) {
      int shared_rows[hash_partition_rows_per_thread];
      int shared_starts[1];
      int count = 0;
      BatchRank{shared.rank}.RankKeys(partitions,
                                      shared_rows,
                                      PartitionDigitExtractor{partition_begin},
                                      shared_starts,
                                      [&] __device__(int (&bin_counts)[1]) {
                                        count =
                                          threadIdx.x < partitions_per_pass ? bin_counts[0] : 0;
                                      });
      // The sentinel bin starts immediately after the rows belonging to this window.
      if (threadIdx.x == partitions_per_pass) { pass_rows = shared_starts[0]; }
      __syncthreads();

      int range_idx = 0;
      int run_count = 0;
      BatchScan{shared.scan}.ExclusiveSum(static_cast<int>(count > 0), range_idx, run_count);
      if (count > 0) {
        SizeType const partition = partition_begin + threadIdx.x;
        SizeType const output_start =
          atomicAdd(partition_counts + partition, static_cast<SizeType>(count));
        ranges[range_begin + range_idx] = {shared_begin + static_cast<SizeType>(shared_starts[0]),
                                           output_start};
      }
#pragma unroll
      for (SizeType item_idx = 0; item_idx < hash_partition_rows_per_thread; ++item_idx) {
        SizeType const partition = partitions[item_idx];
        if (partition - partition_begin >= partitions_per_pass) { continue; }
        SizeType const local_row              = first_row + item_idx * warp_size;
        row_metadata[batch_start + local_row] = pack_partition_metadata(
          partition, shared_begin + static_cast<SizeType>(shared_rows[item_idx]));
      }
      shared_begin += pass_rows;
      range_begin += run_count;
      __syncthreads();
      if (shared_begin == batch_rows) { break; }

      // Jump to the smallest remaining partition instead of visiting empty windows. Small
      // partition counts finish above and never pay for this reduction.
      SizeType const partition_end = partition_begin + partitions_per_pass;
      SizeType thread_next         = UINT32_MAX;
#pragma unroll
      for (SizeType item_idx = 0; item_idx < hash_partition_rows_per_thread; ++item_idx) {
        if (partitions[item_idx] >= partition_end) {
          thread_next = min(thread_next, partitions[item_idx]);
        }
      }
      SizeType const block_next = BatchReduce{shared.reduce}.Reduce(
        thread_next, [] __device__(SizeType left, SizeType right) { return min(left, right); });
      if (threadIdx.x == 0) { next_partition = block_next; }
      __syncthreads();
      partition_begin = next_partition;
    }
    if (threadIdx.x == 0) { batch_partition_counts[batch_idx] = range_begin; }
    __syncthreads();
  }
}

}  // namespace dbcompiler
