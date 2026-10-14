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
#include "dict_preagg_types.hpp"

#include <dbcompiler/compression/for_bitpack_decode.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda/barrier>

#include <cstddef>
#include <cstdint>
#include <limits>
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
#if DBCOMPILER_PREAGG_WITH_FILTER
extern "C" __device__ uint32_t filter_predicate(ColumnLayout const* cols,
                                                void const* shared_base,
                                                SizeType local_idx,
                                                SizeType global_idx);
#endif
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             SizeType input_global_idx,
                                             void const* state,
                                             void* const* output_cols,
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
 * @param[in]  num_rows                Number of input rows.
 * @param[in]  tile_rows               Rows per processing tile (positive multiple of 128).
 * @param[in]  tile_buffer_bytes       Shared-memory bytes reserved for the staged tile (may be 0).
 * @param[out] output_cols             Output buffers, indexed by slot, receiving keys and partial
 * states.
 * @param[out] output_count            Global counter used to reserve output rows.
 * @param[in]  agg_state_size          Size in bytes of one generated aggregate state.
 * @param[in]  max_agg_locations       Maximum aggregate states available in shared memory.
 * @param[in]  dict_key_cols           Key position-list slots for the dict-encoding preagg path.
 */
extern "C" __global__ void preagg_dict_aggregate_kernel(__grid_constant__ const ColumnLayout cols,
                                                        SizeType num_rows,
                                                        SizeType tile_rows,
                                                        SizeType tile_buffer_bytes,
                                                        void* const* output_cols,
                                                        SizeType* output_count,
                                                        SizeType agg_state_size,
                                                        SizeType max_agg_locations,
                                                        __grid_constant__ const DictKeyColumns
                                                          dict_key_cols)
{
  // Compute dict cardinality from the per-key cardinalities stored in dict_key_cols.
  SizeType cardinality = 1;
  for (unsigned int key_idx = 0; key_idx < dict_key_cols.num_keys; ++key_idx) {
    cardinality *= static_cast<SizeType>(dict_key_cols.cardinalities[key_idx]);
  }

  // Dynamic shared memory layout: [tile_buffer | agg_states | rep_rows].
  // The 16B-aligned tile buffer comes first; the aggregate-state array follows (sized by
  // max_agg_locations to allow multiplication_factor > 1); then a SizeType array holding the
  // first global row seen for each group (sentinel = SizeType max means no row seen yet).
  extern __shared__ __align__(16) char shared_mem[];
  auto* tile_buffer  = reinterpret_cast<std::byte*>(shared_mem);
  auto* agg_states   = reinterpret_cast<std::byte*>(shared_mem + tile_buffer_bytes);
  SizeType* rep_rows = reinterpret_cast<SizeType*>(
    agg_states + static_cast<std::size_t>(max_agg_locations) * agg_state_size);

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;  // per-tile bulk-copy completion barrier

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
  // Layout: agg_states[copy * cardinality + group_idx].
  SizeType const agg_copy_offset =
    multiplication_factor > 1 ? (threadIdx.x % multiplication_factor) * cardinality : 0;

  // Initialize all aggregate locations and rep_rows sentinel.
  constexpr SizeType empty_sentinel = std::numeric_limits<SizeType>::max();
  for (SizeType loc = threadIdx.x; loc < num_agg_locations; loc += blockDim.x) {
    aggregate_init(agg_states + static_cast<std::size_t>(loc) * agg_state_size);
  }
  for (SizeType g = threadIdx.x; g < cardinality; g += blockDim.x) {
    rep_rows[g] = empty_sentinel;
  }
  __syncthreads();

  // Aggregate with multi-copy distribution, one staged tile of rows at a time.
  SizeType const num_tiles = divide_round_up(num_rows, tile_rows);
  for (SizeType tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
    SizeType const tile_start_row = tile_idx * tile_rows;
    SizeType const tile_num_rows  = min(tile_rows, num_rows - tile_start_row);

    // Stage this tile's aggregate-column slices into shared, then wait for the bulk copies to land.
    cuda::barrier<cuda::thread_scope_block>::arrival_token token =
      stage_tile(bar, tile_buffer, cols, tile_start_row, tile_num_rows);
    bar.wait(std::move(token));

    for (SizeType local_row = threadIdx.x; local_row < tile_num_rows; local_row += blockDim.x) {
      SizeType const global_row = tile_start_row + local_row;

      unsigned int row_group_id = 0;
      unsigned int stride       = 1;
      for (unsigned int key_idx = dict_key_cols.num_keys; key_idx-- > 0;) {
        unsigned int const slot = dict_key_cols.pos_list_slots[key_idx];
        unsigned int const card = dict_key_cols.cardinalities[key_idx];
        // The codes are FOR-bitpacked in either place; only the base differs.
        void const* const codes_base = slot_is_preloaded(&cols, slot)
                                         ? preload_slot_ptr(&cols, tile_buffer, slot)
                                         : slot_ptr(&cols, slot);
        unsigned int const code_row  = slot_is_preloaded(&cols, slot) ? local_row : global_row;
        unsigned int const code =
          static_cast<unsigned int>(decode_for_bitpack_slot_i32(&cols, codes_base, slot, code_row));
        row_group_id += code * stride;
        stride *= card;
      }
      SizeType const group_idx = static_cast<SizeType>(row_group_id);
#if DBCOMPILER_PREAGG_WITH_FILTER
      if (!filter_predicate(&cols, tile_buffer, local_row, global_row)) { continue; }
#endif
      if (rep_rows[group_idx] == empty_sentinel) { atomicMin(&rep_rows[group_idx], global_row); }
      SizeType const loc = agg_copy_offset + group_idx;
      aggregate_update(agg_states + static_cast<std::size_t>(loc) * agg_state_size,
                       &cols,
                       tile_buffer,
                       local_row,
                       global_row);
    }
    __syncthreads();  // finish reading the tile buffer before the next tile reuses it
  }

  // Extract active groups. Skip groups with no rows (rep_rows still at sentinel).
  // Each active (group, copy) pair reserves one output row via a global atomic.
  for (SizeType loc = threadIdx.x; loc < num_agg_locations; loc += blockDim.x) {
    SizeType const group_idx = loc % cardinality;
    SizeType const rep_row   = rep_rows[group_idx];
    if (rep_row == empty_sentinel) { continue; }
    SizeType const copy    = loc / cardinality;
    SizeType const agg_idx = copy * cardinality + group_idx;
    SizeType const out_row = atomicAdd(output_count, static_cast<SizeType>(1));
    aggregate_extract(&cols,
                      rep_row,
                      agg_states + static_cast<std::size_t>(agg_idx) * agg_state_size,
                      output_cols,
                      out_row,
                      0);
  }
}

}  // namespace dbcompiler
