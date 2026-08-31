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

#include "../rle_join_common/run_tile.cuh"

#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/nvrtc/table.cuh>
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cub/block/block_scan.cuh>

#include <cstdint>

namespace dbcompiler {

// Query-specific hash and residual functions linked into the run-oriented probe. They are the same
// two seams the run-oriented semi join uses, so one pair of generated fragments serves both.
extern "C" __device__ unsigned int rle_probe_hash(long long run_value);
extern "C" __device__ uint32_t rle_probe_residual(ColumnLayout const* build_cols,
                                                  unsigned int build_row,
                                                  ColumnLayout const* probe_cols,
                                                  unsigned int probe_row,
                                                  long long probe_key);

namespace {

// One warp consumes `rle_runs_per_warp` runs (one per lane per item).
constexpr int warp_size        = rle_warp_size;
constexpr int items_per_thread = rle_items_per_thread;

using BlockScan = cub::BlockScan<SizeType, rle_probe_block_size>;

/**
 * @brief Number of rows of `[run_start, run_end)` the join emits for a run that matched.
 *
 * Without a residual every row of the run pairs with the run's one build row, so the count is the
 * run length and no probe row is touched. With a residual each row has to be tested, because only
 * the rows it accepts are emitted.
 */
__device__ SizeType count_emitted_rows(ColumnLayout const& probe_cols,
                                       ColumnLayout const* build_cols,
                                       SizeType build_row,
                                       SizeType run_start,
                                       SizeType run_end,
                                       bool has_residual,
                                       long long probe_key)
{
  if (!has_residual) { return run_end - run_start; }
  SizeType num_emitted = 0;
  for (SizeType row = run_start; row < run_end; ++row) {
    if (rle_probe_residual(build_cols, build_row, &probe_cols, row, probe_key) != 0u) {
      ++num_emitted;
    }
  }
  return num_emitted;
}

/**
 * @brief Probes a unique-key build table once per RLE run and expands the matches into row pairs.
 *
 * Each run is hashed, Bloom-queried and walked through the hash table exactly once. Because the
 * build keys are unique, a run either misses or names exactly one build row, which is then repeated
 * for every emitted row of the run. The run value itself is never written out, so nothing decodes
 * the key column.
 *
 * Output slots are reserved with one block-wide scan of the per-thread emit counts plus one
 * `atomicAdd` per block, so the pairs land contiguously but in unspecified order. Reserving an
 * exact range is why a residual is evaluated twice per row: once to count, once to write. The
 * residual reads only column data, so both passes accept the same rows.
 */
template <CodecKind run_values_codec>
__device__ void rle_distinct_key_inner_join_probe(ColumnLayout const& probe_cols,
                                                  unsigned int probe_key_data_slot,
                                                  hash_map::Slot const* slots,
                                                  SizeType capacity,
                                                  ColumnLayout const* build_cols,
                                                  long long const* build_keys,
                                                  SizeType* out_probe_indices,
                                                  SizeType* out_build_indices,
                                                  SizeType* out_count,
                                                  uint32_t const* bloom_filter,
                                                  SizeType bloom_num_words,
                                                  bool has_residual)
{
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ SizeType block_offset;

  int const lane          = threadIdx.x % warp_size;
  int const warp_in_block = threadIdx.x / warp_size;
  unsigned int const global_warp =
    blockIdx.x * static_cast<unsigned int>(rle_probe_warps_per_block) + warp_in_block;
  unsigned int const num_runs =
    probe_cols.comp_metadata[probe_key_data_slot + rle_node_offset].rle.num_runs;

  // Runs past the last one come back empty rather than skipped, so a warp whose tile is wholly out
  // of range still reaches the block-wide scan below with all of its threads.
  unsigned int const tile_first_run = global_warp * static_cast<unsigned int>(rle_runs_per_warp);
  long long run_value[items_per_thread];
  SizeType run_start[items_per_thread];
  SizeType run_end[items_per_thread];
  rle_join::read_run_tile<run_values_codec>(
    probe_cols, probe_key_data_slot, tile_first_run, num_runs, lane, run_value, run_start, run_end);

  SizeType matched_build_row[items_per_thread];
  SizeType num_emitted[items_per_thread];
  SizeType thread_total = 0;
  for (int item = 0; item < items_per_thread; ++item) {
    matched_build_row[item] = 0;
    num_emitted[item]       = 0;
    if (run_start[item] >= run_end[item]) { continue; }

    long long const probe_key = run_value[item];
    uint32_t const hash       = rle_probe_hash(probe_key);
    if (bloom_filter != nullptr && !bloom_filter_query(bloom_filter, bloom_num_words, hash)) {
      continue;
    }

    uint16_t const hash16 = static_cast<uint16_t>(hash);
    SizeType slot_idx     = static_cast<SizeType>(hash % capacity);
    while (true) {
      hash_map::Slot const slot = slots[slot_idx];
      if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }  // empty slot: miss
      if (slot.hash_value == hash16 && build_keys[slot.row_idx] == probe_key) {
        matched_build_row[item] = slot.row_idx;
        num_emitted[item]       = count_emitted_rows(probe_cols,
                                                     build_cols,
                                                     slot.row_idx,
                                                     run_start[item],
                                                     run_end[item],
                                                     has_residual,
                                                     probe_key);
        break;  // unique build keys: at most one match
      }
      slot_idx = (slot_idx + 1) % capacity;
    }
    thread_total += num_emitted[item];
  }

  SizeType thread_prefix;
  SizeType block_aggregate;
  BlockScan(scan_storage).ExclusiveSum(thread_total, thread_prefix, block_aggregate);
  if (threadIdx.x == 0) { block_offset = atomicAdd(out_count, block_aggregate); }
  __syncthreads();

  SizeType output_idx = block_offset + thread_prefix;
  for (int item = 0; item < items_per_thread; ++item) {
    if (num_emitted[item] == 0) { continue; }
    SizeType const build_row  = matched_build_row[item];
    long long const probe_key = run_value[item];
    for (SizeType row = run_start[item]; row < run_end[item]; ++row) {
      if (has_residual &&
          rle_probe_residual(build_cols, build_row, &probe_cols, row, probe_key) == 0u) {
        continue;
      }
      out_probe_indices[output_idx] = row;
      out_build_indices[output_idx] = build_row;
      ++output_idx;
    }
  }
}

}  // namespace

extern "C" __global__ void rle_distinct_key_inner_join_probe_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  unsigned int probe_key_data_slot,
  hash_map::Slot const* slots,
  SizeType capacity,
  __grid_constant__ const ColumnLayout build_cols,
  long long const* build_keys,
  SizeType* out_probe_indices,
  SizeType* out_build_indices,
  SizeType* out_count,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words,
  SizeType has_residual)
{
  rle_distinct_key_inner_join_probe<CodecKind::plain>(probe_cols,
                                                      probe_key_data_slot,
                                                      slots,
                                                      capacity,
                                                      &build_cols,
                                                      build_keys,
                                                      out_probe_indices,
                                                      out_build_indices,
                                                      out_count,
                                                      bloom_filter,
                                                      bloom_num_words,
                                                      has_residual != 0);
}

extern "C" __global__ void rle_distinct_key_inner_join_probe_for_bitpack_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  unsigned int probe_key_data_slot,
  hash_map::Slot const* slots,
  SizeType capacity,
  __grid_constant__ const ColumnLayout build_cols,
  long long const* build_keys,
  SizeType* out_probe_indices,
  SizeType* out_build_indices,
  SizeType* out_count,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words,
  SizeType has_residual)
{
  rle_distinct_key_inner_join_probe<CodecKind::for_bitpack>(probe_cols,
                                                            probe_key_data_slot,
                                                            slots,
                                                            capacity,
                                                            &build_cols,
                                                            build_keys,
                                                            out_probe_indices,
                                                            out_build_indices,
                                                            out_count,
                                                            bloom_filter,
                                                            bloom_num_words,
                                                            has_residual != 0);
}

extern "C" __global__ void rle_distinct_key_inner_join_probe_linear_kernel(
  __grid_constant__ const ColumnLayout probe_cols,
  unsigned int probe_key_data_slot,
  hash_map::Slot const* slots,
  SizeType capacity,
  __grid_constant__ const ColumnLayout build_cols,
  long long const* build_keys,
  SizeType* out_probe_indices,
  SizeType* out_build_indices,
  SizeType* out_count,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words,
  SizeType has_residual)
{
  rle_distinct_key_inner_join_probe<CodecKind::linear>(probe_cols,
                                                       probe_key_data_slot,
                                                       slots,
                                                       capacity,
                                                       &build_cols,
                                                       build_keys,
                                                       out_probe_indices,
                                                       out_build_indices,
                                                       out_count,
                                                       bloom_filter,
                                                       bloom_num_words,
                                                       has_residual != 0);
}

}  // namespace dbcompiler
