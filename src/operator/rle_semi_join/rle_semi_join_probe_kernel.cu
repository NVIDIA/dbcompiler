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
#include <dbcompiler/nvrtc/table.cuh>
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cstdint>

namespace dbcompiler {

// Query-specific JIT seams (defined by the caller's NVRTC fragments and linked in via nvJitLink,
// see `RleSemiJoinBuildLeftProbeCodeContainer`) for the run-oriented build-left semi-join probe.
//
//   * rle_probe_hash     hashes one int64 run/key value; must match the build-side hasher exactly
//                        (same function, same seed) so equal keys agree on the Bloom/slot protocol.
//   * rle_probe_residual the non-key match condition for one (build row, probe row) pair.
extern "C" __device__ unsigned int rle_probe_hash(long long run_value);
extern "C" __device__ bool rle_probe_residual(void const* const* build_columns,
                                              unsigned int build_row,
                                              void const* const* probe_columns,
                                              unsigned int probe_row);

namespace {

// One warp consumes `rle_runs_per_warp` runs (one per lane per item).
constexpr int warp_size        = rle_warp_size;
constexpr int items_per_thread = rle_items_per_thread;

}  // namespace

// Run-oriented build-left semi-join probe over an int64 RLE probe key. Each warp covers
// `rle_runs_per_warp` consecutive runs (one per lane per item); each run's row span comes straight
// from the `run_offsets` section -- `[run_offsets[run_idx], run_offsets[run_idx + 1])`. The kernel
// runs in two phases per lane: a first pass batches each run's value and span into registers so the
// metadata loads overlap, then a second pass does the latency-bound hash probing off the critical
// path of those loads. The warp probes the build hash table once per run; on an int64 key match it
// scans the run's rows and, for the first one whose `rle_probe_residual` holds, marks the matched
// build row (EXISTS). The whole slot chain is walked (no early break on a key match) so duplicate
// build keys are all marked, matching the row-oriented build-left probe kernel. The key hash and
// residual are injected JIT seams, so the kernel is query-agnostic.
extern "C" __global__ void rle_semi_join_probe_kernel(__grid_constant__ const ColumnLayout cols,
                                                      hash_map::Slot const* slots,
                                                      SizeType capacity,
                                                      void const* const* const* build_chunk_columns,
                                                      uint8_t* const* chunk_mask_ptrs,
                                                      uint32_t const* bloom_filter,
                                                      SizeType bloom_num_words)
{
  int const lane          = threadIdx.x % warp_size;
  int const warp_in_block = threadIdx.x / warp_size;
  unsigned int const global_warp =
    blockIdx.x * static_cast<unsigned int>(rle_probe_warps_per_block) + warp_in_block;
  unsigned int const num_runs      = cols.comp_metadata[0].rle.num_runs;
  auto const* const blob_base      = static_cast<unsigned char const*>(cols.buffer_ptr[0]);
  long long const* run_values_base = reinterpret_cast<long long const*>(blob_base);
  SizeType const* run_offsets_base =
    reinterpret_cast<SizeType const*>(blob_base + rle_run_offsets_offset(num_runs));

  // runs_per_warp is the fixed compile-time geometry the encoder stamped into the blob.
  unsigned int const tile_first_run = global_warp * static_cast<unsigned int>(rle_runs_per_warp);
  if (tile_first_run >= num_runs) { return; }

  // Two-phase to keep the per-run metadata loads off the latency-bound probe's critical path: first
  // batch each run's value and [start, end) span into registers (the loads overlap), then probe.
  // run_offsets has num_runs + 1 entries, so run_idx + 1 <= num_runs stays in bounds; out-of-range
  // tail runs are zeroed to start == end so the probe loop skips them.
  long long run_value[items_per_thread];
  SizeType run_start[items_per_thread];
  SizeType run_end[items_per_thread];
  for (int item = 0; item < items_per_thread; ++item) {
    unsigned int const run_idx =
      tile_first_run + static_cast<unsigned int>(item) * warp_size + lane;
    bool const valid = run_idx < num_runs;
    run_value[item]  = valid ? run_values_base[run_idx] : 0;
    run_start[item]  = valid ? run_offsets_base[run_idx] : 0;
    run_end[item]    = valid ? run_offsets_base[run_idx + 1] : 0;
  }

  // Probe the build hash table once per run.
  for (int item = 0; item < items_per_thread; ++item) {
    // Real runs are non-empty; a zeroed tail run (start == end) or a malformed start >= end just
    // skips, so no separate validity flag is needed.
    if (run_start[item] >= run_end[item]) { continue; }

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
          for (SizeType row = run_start[item]; row < run_end[item]; ++row) {
            if (rle_probe_residual(build_columns, slot.row_idx, cols.buffer_ptr, row)) {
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
