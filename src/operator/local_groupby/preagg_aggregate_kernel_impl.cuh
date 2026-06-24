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

#pragma once

#include "../tma_preload.cuh"

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda/barrier>

#include <cstddef>
#include <cstdint>
#include <utility>

#ifndef DBCOMPILER_PREAGG_WITH_FILTER
#error "DBCOMPILER_PREAGG_WITH_FILTER must be defined before including this file"
#endif

namespace dbcompiler {

// JIT-linked fragments.
extern "C" __device__ void aggregate_init(void* state);
extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            SizeType local_idx,
                                            SizeType global_idx);
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             SizeType input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             SizeType output_row_idx,
                                             uint16_t chunk_idx);

constexpr uint8_t invalid_mapping_index = 0xFFu;

/**
 * @brief Builds block-local partial aggregate states from the mapping kernel output.
 *
 * The block walks the same tiles as the mapping kernel (identical grid and tile walk), bulk-copying
 * the aggregate preload columns into the shared tile buffer before folding each row into the
 * block-local group ids stored in `mapping_index`. To reduce shared-memory atomic contention inside
 * generated aggregate code, each logical group may have several independent aggregate states. This
 * kernel emits all of those copies as partial results; downstream aggregation combines rows with
 * the same keys.
 *
 * Dynamic shared-memory size is fixed when the kernel is launched, before the per-block cardinality
 * is known inside this kernel. The launch therefore reserves capacity for the worst allowed case,
 * `max_agg_locations`, while each block only initializes and emits the active states it actually
 * needs: `num_agg_locations = cardinality * multiplication_factor`.
 *
 * @param[in]  cols                    Input table columns descriptor.
 * @param[in]  num_cols                Number of input columns.
 * @param[in]  num_rows                Number of input rows.
 * @param[in]  tile_rows               Rows per processing tile (positive multiple of 128).
 * @param[in]  tile_buffer_bytes       Shared-memory bytes reserved for the staged tile (may be 0).
 * @param[in]  mapping_index           Per-row block-local group index from the mapping kernel. The
 *                                     caller caps `cardinality_threshold` so every non-spilled
 *                                     group id fits in uint8_t; in the filtered kernel, the
 *                                     invalid sentinel marks rows that failed the predicate.
 * @param[in]  block_cardinality       Number of local groups found by each non-spilled block.
 * @param[in]  rep_rows_global         Representative input rows for each block-local group.
 * @param[out] output_columns          Output columns that receive keys and partial states.
 * @param[out] output_count            Global counter used to reserve output rows.
 * @param[in]  agg_state_size          Size in bytes of one generated aggregate state.
 * @param[in]  cardinality_threshold   Per-block stride used to index into `rep_rows_global`.
 * @param[in]  max_agg_locations       Maximum aggregate states available in shared memory.
 */
extern "C" __global__ void preagg_aggregate_kernel(__grid_constant__ const ColumnLayout cols,
                                                   SizeType num_cols,
                                                   SizeType num_rows,
                                                   SizeType tile_rows,
                                                   SizeType tile_buffer_bytes,
                                                   uint8_t const* mapping_index,
                                                   SizeType const* block_cardinality,
                                                   SizeType const* rep_rows_global,
                                                   void** output_columns,
                                                   SizeType* output_count,
                                                   SizeType agg_state_size,
                                                   SizeType cardinality_threshold,
                                                   SizeType max_agg_locations)
{
  // Dynamic shared memory layout: [tile_buffer | agg_states]. The 16B-aligned tile buffer comes
  // first; the aggregate-state array follows.
  extern __shared__ __align__(16) char shared_mem[];
  auto* tile_buffer = reinterpret_cast<std::byte*>(shared_mem);
  auto* agg_states  = reinterpret_cast<std::byte*>(shared_mem + tile_buffer_bytes);

  __shared__ SizeType block_offset;
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;  // per-tile bulk-copy completion barrier

  SizeType const cardinality = block_cardinality[blockIdx.x];
  // This kernel is only launched when no mapping block spilled; otherwise the caller uses the
  // fallback groupby path. A zero cardinality here means this block mapped no rows, for example
  // because all rows assigned to it were filtered out.
  if (cardinality == 0) { return; }

  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
    // Order the generic-proxy barrier init before the async-proxy cp.async.bulk that consumes it.
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }

  // Compute a multiplication factor that spreads threads across independent copies of each
  // aggregate state, reducing shared-memory atomic contention in the update function.
  // Target at least min_agg_locations active states while respecting the launch-time shared-memory
  // capacity and the number of threads that can feed distinct copies.
  constexpr SizeType min_agg_locations = 32;
  SizeType multiplication_factor       = divide_round_up(min_agg_locations, cardinality);
  if (multiplication_factor > max_agg_locations / cardinality) {
    multiplication_factor = max_agg_locations / cardinality;
  }
  if (multiplication_factor > blockDim.x) {
    multiplication_factor = static_cast<SizeType>(blockDim.x);
  }
  if (multiplication_factor < 1) { multiplication_factor = 1; }

  SizeType const num_agg_locations = multiplication_factor * cardinality;
  // Select the copy of the aggregate-state array this thread updates; `group_idx` is added below.
  SizeType const agg_location_offset =
    multiplication_factor > 1 ? (threadIdx.x % multiplication_factor) * cardinality : 0;

  // Initialize all aggregate locations.
  for (SizeType loc = threadIdx.x; loc < num_agg_locations; loc += blockDim.x) {
    aggregate_init(agg_states + static_cast<std::size_t>(loc) * agg_state_size);
  }
  __syncthreads();

  // Aggregate with multi-copy distribution, one staged tile of rows at a time.
  SizeType const num_tiles = divide_round_up(num_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);

    // Stage this tile's aggregate-column slices into shared, then wait for the bulk copies to land.
    cuda::barrier<cuda::thread_scope_block>::arrival_token token =
      stage_tile(bar, tile_buffer, cols, num_cols, tile_start_row, tile_num_rows);
    bar.wait(std::move(token));

    for (SizeType local_row = threadIdx.x; local_row < tile_num_rows; local_row += blockDim.x) {
      SizeType const global_row = tile_start_row + local_row;
      uint8_t const mapping_idx = mapping_index[global_row];
#if DBCOMPILER_PREAGG_WITH_FILTER
      if (mapping_idx == invalid_mapping_index) { continue; }
#endif
      SizeType const group_idx = static_cast<SizeType>(mapping_idx);
      SizeType const loc       = agg_location_offset + group_idx;
      aggregate_update(agg_states + static_cast<std::size_t>(loc) * agg_state_size,
                       &cols,
                       tile_buffer,
                       local_row,
                       global_row);
    }
    __syncthreads();  // finish reading the tile buffer before the next tile reuses it
  }

  // Reserve output space and extract all copies.
  //
  // Copies for the same block-local group use the same representative row, so they carry the same
  // key values. They are intentionally emitted as separate partial results rather than merged here.

  if (threadIdx.x == 0) { block_offset = atomicAdd(output_count, num_agg_locations); }
  __syncthreads();

  SizeType const* block_rep_rows =
    rep_rows_global + static_cast<std::size_t>(blockIdx.x) * cardinality_threshold;
  for (SizeType loc = threadIdx.x; loc < num_agg_locations; loc += blockDim.x) {
    SizeType const group_idx = loc % cardinality;
    aggregate_extract(&cols,
                      block_rep_rows[group_idx],
                      agg_states + static_cast<std::size_t>(loc) * agg_state_size,
                      output_columns,
                      block_offset + loc,
                      0);
  }
}

}  // namespace dbcompiler
