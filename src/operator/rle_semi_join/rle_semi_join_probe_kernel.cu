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
#include <dbcompiler/nvrtc/table.cuh>
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cub/warp/warp_scan.cuh>

#include <cstdint>

namespace dbcompiler {

// Query-specific JIT seams, defined by the caller's NVRTC fragments and linked into this
// precompiled kernel via nvJitLink (see `RleSemiJoinBuildLeftProbeCodeContainer`). Keeping them out
// of the kernel is what makes the probe reusable: the kernel owns only the run-oriented, build-left
// semi-join skeleton, while each query supplies its own key hash and residual predicate.
//
//   * rle_probe_hash     hashes one int64 run/key value; must match the build-side hasher exactly
//                        (same function, same seed) so equal keys agree on the Bloom/slot protocol.
//   * rle_probe_residual the non-key match condition for one (build row, probe row) pair. The key
//                        equality is already checked in the kernel, so a pure semi join with no
//                        extra condition returns true; the probe column layout beyond column 0 (the
//                        RLE key blob) is known only to this fragment.
extern "C" __device__ unsigned int rle_probe_hash(long long run_value);
extern "C" __device__ bool rle_probe_residual(void const* const* build_columns,
                                              unsigned int build_row,
                                              void const* const* probe_columns,
                                              unsigned int probe_row);

namespace {

// One warp consumes `rle_runs_per_warp` runs (one per lane per item). The block is a whole number
// of warps so the per-warp WarpScan temp storage is laid out one slot per warp.
constexpr int warp_size        = rle_warp_size;
constexpr int items_per_thread = rle_items_per_thread;
constexpr int warps_per_block  = rle_probe_warps_per_block;

using RunScan = cub::WarpScan<int>;

}  // namespace

// Run-oriented build-left semi-join probe over an RLE-encoded int64 probe key. Each warp recovers
// `rle_runs_per_warp` consecutive runs: the per-warp start-row anchor gives the absolute first row
// of the tile, and a warp-striped exclusive sum of the run lengths reconstructs each run's first
// row. The warp then probes the build hash table once per run; on an int64 key match it scans the
// run's rows and, for the first one whose `rle_probe_residual` holds, marks the matched build row
// (EXISTS). The whole slot chain is walked (no early break on a key match) so duplicate build keys
// are all marked, matching the row-oriented build-left probe kernel. The key hash and residual are
// injected JIT seams, so the kernel is query-agnostic.
extern "C" __global__ void rle_semi_join_probe_kernel(void const* const* probe_columns,
                                                      hash_map::Slot const* slots,
                                                      SizeType capacity,
                                                      void const* const* const* build_chunk_columns,
                                                      uint8_t* const* chunk_mask_ptrs,
                                                      uint32_t const* bloom_filter,
                                                      SizeType bloom_num_words)
{
  __shared__ typename RunScan::TempStorage scan_storage[warps_per_block];

  // Column 0 is the RLE key blob; all other probe columns are reached only by rle_probe_residual.
  void const* const blob = column_data(probe_columns, 0);

  unsigned int const num_runs = rle_num_runs(blob);

  int const lane          = threadIdx.x % warp_size;
  int const warp_in_block = threadIdx.x / warp_size;
  unsigned int const global_warp =
    blockIdx.x * static_cast<unsigned int>(warps_per_block) + warp_in_block;

  // runs_per_warp is the fixed compile-time geometry the encoder stamped into the blob.
  unsigned int const tile_first_run = global_warp * static_cast<unsigned int>(rle_runs_per_warp);
  // tile_first_run depends only on the warp, so either the whole warp proceeds or it all returns;
  // the WarpScan below therefore always runs over a full warp.
  if (tile_first_run >= num_runs) { return; }

  // Absolute first row of this tile's first run (exclusive-scan anchor sampled by the encoder).
  long long running_row = rle_warp_start_row(blob, global_warp);

  // Reconstruct each lane's runs (value, length, and absolute start row) in warp-striped order.
  long long run_start_row[items_per_thread];
  int run_length[items_per_thread];
  long long run_value[items_per_thread];
  for (int item = 0; item < items_per_thread; ++item) {
    unsigned int const run_idx =
      tile_first_run + static_cast<unsigned int>(item) * warp_size + lane;
    bool const valid = run_idx < num_runs;
    int const length = valid ? rle_run_length(blob, run_idx) : 0;

    int prefix    = 0;
    int aggregate = 0;
    RunScan(scan_storage[warp_in_block]).ExclusiveSum(length, prefix, aggregate);

    run_start_row[item] = running_row + prefix;
    run_length[item]    = length;
    run_value[item]     = valid ? rle_run_value(blob, run_idx) : 0;
    running_row += aggregate;
  }

  // Probe the build hash table once per run.
  for (int item = 0; item < items_per_thread; ++item) {
    if (run_length[item] == 0) { continue; }
    long long const probe_key = run_value[item];
    uint32_t const hash       = rle_probe_hash(probe_key);
    // A negative Bloom answer means this run's key cannot be in the build, so skip the walk.
    if (bloom_filter != nullptr && !bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
      continue;
    }

    uint16_t const hash16 = static_cast<uint16_t>(hash);
    SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
    while (true) {
      hash_map::Slot const slot = slots[slot_idx];
      if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }  // empty slot: end of chain
      if (slot.hash_value == hash16) {
        void const* const* build_columns = build_chunk_columns[slot.chunk_idx];
        long long const build_key =
          static_cast<long long const*>(column_data(build_columns, 0))[slot.row_idx];
        if (build_key == probe_key) {
          // EXISTS: the build row is matched if any row of this run satisfies the residual.
          long long const start = run_start_row[item];
          long long const end   = start + run_length[item];
          for (long long row = start; row < end; ++row) {
            if (rle_probe_residual(
                  build_columns, slot.row_idx, probe_columns, static_cast<unsigned int>(row))) {
              chunk_mask_ptrs[slot.chunk_idx][slot.row_idx] = 1;
              break;
            }
          }
        }
      }
      slot_idx = (slot_idx + 1) % capacity;
    }
  }
}

}  // namespace dbcompiler
