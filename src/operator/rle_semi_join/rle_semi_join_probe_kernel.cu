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

#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/compression/linear_device.cuh>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/nvrtc/table.cuh>
#include <dbcompiler/primitive/bloom_filter.cuh>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/types.hpp>

#include <cstdint>

namespace dbcompiler {

// Query-specific hash and residual functions linked into the run-oriented probe.
extern "C" __device__ unsigned int rle_probe_hash(long long run_value);
extern "C" __device__ uint32_t rle_probe_residual(ColumnLayout const* build_cols,
                                                  unsigned int build_row,
                                                  ColumnLayout const* probe_cols,
                                                  unsigned int probe_row);

namespace {

// One warp consumes `rle_runs_per_warp` runs (one per lane per item).
constexpr int warp_size        = rle_warp_size;
constexpr int items_per_thread = rle_items_per_thread;

template <CodecKind codec>
__device__ void read_run_tile(ColumnLayout const& cols,
                              unsigned int probe_key_data_slot,
                              unsigned int tile_first_run,
                              unsigned int num_runs,
                              int lane,
                              long long (&run_values)[items_per_thread],
                              SizeType (&run_starts)[items_per_thread],
                              SizeType (&run_ends)[items_per_thread])
{
  static_assert(codec == CodecKind::plain || codec == CodecKind::for_bitpack ||
                codec == CodecKind::linear);
  unsigned int const run_values_slot = probe_key_data_slot + rle_run_values_offset;
  void const* const run_values_base  = slot_ptr(&cols, run_values_slot);
  CompressionMetadata const metadata = cols.comp_metadata[run_values_slot];
  auto const* const run_ends_base =
    static_cast<SizeType const*>(slot_ptr(&cols, probe_key_data_slot + rle_run_ends_offset));

  for (int item = 0; item < items_per_thread; ++item) {
    unsigned int const run_idx =
      tile_first_run + static_cast<unsigned int>(item) * warp_size + lane;
    if (run_idx >= num_runs) {
      run_values[item] = 0;
      run_starts[item] = 0;
      run_ends[item]   = 0;
      continue;
    }

    if constexpr (codec == CodecKind::plain) {
      run_values[item] = static_cast<long long const*>(run_values_base)[run_idx];
    } else if constexpr (codec == CodecKind::for_bitpack) {
      run_values[item] = decode_for_bitpack_i64(
        run_values_base, metadata.packed.min_val, metadata.packed.bit_width, run_idx);
    } else if constexpr (codec == CodecKind::linear) {
      run_values[item] = decode_linear_i64(run_values_base,
                                           metadata.linear.slope,
                                           metadata.linear.intercept,
                                           metadata.linear.bit_width,
                                           run_idx,
                                           run_idx);
    } 
    run_starts[item] = run_ends_base[run_idx];
    run_ends[item]   = run_ends_base[run_idx + 1];
  }
}

// Probes the build hash table once per RLE run and marks every matching build row whose residual
// holds for at least one row in that run.
template <CodecKind run_values_codec>
__device__ void rle_semi_join_probe(ColumnLayout const& cols,
                                    unsigned int probe_key_data_slot,
                                    hash_map::Slot const* slots,
                                    SizeType capacity,
                                    ColumnLayout const* build_chunk_layouts,
                                    long long const* const* build_key_ptrs,
                                    uint8_t* const* chunk_mask_ptrs,
                                    uint32_t const* bloom_filter,
                                    SizeType bloom_num_words)
{
  int const lane          = threadIdx.x % warp_size;
  int const warp_in_block = threadIdx.x / warp_size;
  unsigned int const global_warp =
    blockIdx.x * static_cast<unsigned int>(rle_probe_warps_per_block) + warp_in_block;
  unsigned int const num_runs =
    cols.comp_metadata[probe_key_data_slot + rle_node_offset].rle.num_runs;

  unsigned int const tile_first_run = global_warp * static_cast<unsigned int>(rle_runs_per_warp);
  if (tile_first_run >= num_runs) { return; }

  long long run_value[items_per_thread];
  SizeType run_start[items_per_thread];
  SizeType run_end[items_per_thread];
  read_run_tile<run_values_codec>(
    cols, probe_key_data_slot, tile_first_run, num_runs, lane, run_value, run_start, run_end);

  for (int item = 0; item < items_per_thread; ++item) {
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
      if (slot.row_idx == hash_map::empty_slot.row_idx) { break; }
      if (slot.hash_value == hash16) {
        ColumnLayout const* build_cols = &build_chunk_layouts[slot.chunk_idx];
        long long const build_key      = build_key_ptrs[slot.chunk_idx][slot.row_idx];
        if (build_key == probe_key) {
          for (SizeType row = run_start[item]; row < run_end[item]; ++row) {
            if (rle_probe_residual(build_cols, slot.row_idx, &cols, row) != 0u) {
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

}  // namespace

extern "C" __global__ void rle_semi_join_probe_kernel(__grid_constant__ const ColumnLayout cols,
                                                      unsigned int probe_key_data_slot,
                                                      hash_map::Slot const* slots,
                                                      SizeType capacity,
                                                      ColumnLayout const* build_chunk_layouts,
                                                      long long const* const* build_key_ptrs,
                                                      uint8_t* const* chunk_mask_ptrs,
                                                      uint32_t const* bloom_filter,
                                                      SizeType bloom_num_words)
{
  rle_semi_join_probe<CodecKind::plain>(cols,
                                        probe_key_data_slot,
                                        slots,
                                        capacity,
                                        build_chunk_layouts,
                                        build_key_ptrs,
                                        chunk_mask_ptrs,
                                        bloom_filter,
                                        bloom_num_words);
}

extern "C" __global__ void rle_semi_join_probe_for_bitpack_kernel(
  __grid_constant__ const ColumnLayout cols,
  unsigned int probe_key_data_slot,
  hash_map::Slot const* slots,
  SizeType capacity,
  ColumnLayout const* build_chunk_layouts,
  long long const* const* build_key_ptrs,
  uint8_t* const* chunk_mask_ptrs,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words)
{
  rle_semi_join_probe<CodecKind::for_bitpack>(cols,
                                              probe_key_data_slot,
                                              slots,
                                              capacity,
                                              build_chunk_layouts,
                                              build_key_ptrs,
                                              chunk_mask_ptrs,
                                              bloom_filter,
                                              bloom_num_words);
}

extern "C" __global__ void rle_semi_join_probe_linear_kernel(
  __grid_constant__ const ColumnLayout cols,
  unsigned int probe_key_data_slot,
  hash_map::Slot const* slots,
  SizeType capacity,
  ColumnLayout const* build_chunk_layouts,
  long long const* const* build_key_ptrs,
  uint8_t* const* chunk_mask_ptrs,
  uint32_t const* bloom_filter,
  SizeType bloom_num_words)
{
  rle_semi_join_probe<CodecKind::linear>(cols,
                                         probe_key_data_slot,
                                         slots,
                                         capacity,
                                         build_chunk_layouts,
                                         build_key_ptrs,
                                         chunk_mask_ptrs,
                                         bloom_filter,
                                         bloom_num_words);
}

}  // namespace dbcompiler
