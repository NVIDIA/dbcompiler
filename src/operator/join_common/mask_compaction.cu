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

#include "mask_compaction.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cub/block/block_scan.cuh>

#include <algorithm>

// TODO: This looks similar to the filter kernel, but worse. Could we leverage the filter kernel
// somehow?

namespace dbcompiler::join_common {

namespace {

constexpr SizeType block_size    = 128;
constexpr SizeType max_grid_size = 10000;

template <bool merge_masks>
__global__ void compact_mask_kernel(uint8_t const* __restrict__ mask,
                                    uint8_t const* const* masks,
                                    SizeType num_masks,
                                    SizeType row_offset,
                                    SizeType num_rows,
                                    bool select_set,
                                    SizeType* __restrict__ out_indices,
                                    SizeType* __restrict__ out_count)
{
  using BlockScan = cub::BlockScan<SizeType, block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ SizeType block_offset;

  for (SizeType base_idx = blockIdx.x * blockDim.x; base_idx < num_rows;
       base_idx += gridDim.x * blockDim.x) {
    SizeType const row_idx = base_idx + threadIdx.x;
    bool selected          = false;
    if (row_idx < num_rows) {
      bool is_set = false;
      if constexpr (merge_masks) {
        for (SizeType mask_idx = 0; mask_idx < num_masks; ++mask_idx) {
          if (masks[mask_idx] != nullptr) { is_set |= masks[mask_idx][row_idx] != 0; }
        }
      } else {
        is_set = mask[row_idx] != 0;
      }
      selected = select_set ? is_set : !is_set;
    }

    SizeType thread_prefix;
    SizeType block_aggregate;
    BlockScan(scan_storage)
      .ExclusiveSum(static_cast<SizeType>(selected), thread_prefix, block_aggregate);

    if (threadIdx.x == 0) {
      block_offset = block_aggregate == 0 ? 0 : atomicAdd(out_count, block_aggregate);
    }
    __syncthreads();

    if (selected) { out_indices[block_offset + thread_prefix] = row_offset + row_idx; }
    __syncthreads();
  }
}

}  // namespace

void launch_compact_mask(uint8_t const* mask,
                         SizeType num_rows,
                         SizeType* out_indices,
                         SizeType* out_count,
                         MaskPolarity polarity,
                         rmm::cuda_stream_view stream)
{
  if (num_rows == 0 || mask == nullptr) { return; }
  SizeType const grid_size = std::min(divide_round_up(num_rows, block_size), max_grid_size);
  compact_mask_kernel<false><<<grid_size, block_size, 0, stream.value()>>>(
    mask, nullptr, 0, 0, num_rows, polarity == MaskPolarity::match, out_indices, out_count);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

void launch_compact_merged_masks(uint8_t const* const* masks,
                                 SizeType num_masks,
                                 SizeType num_rows,
                                 SizeType row_offset,
                                 SizeType* out_indices,
                                 SizeType* out_count,
                                 MaskPolarity polarity,
                                 rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }
  SizeType const grid_size = std::min(divide_round_up(num_rows, block_size), max_grid_size);
  compact_mask_kernel<true>
    <<<grid_size, block_size, 0, stream.value()>>>(nullptr,
                                                   masks,
                                                   num_masks,
                                                   row_offset,
                                                   num_rows,
                                                   polarity == MaskPolarity::match,
                                                   out_indices,
                                                   out_count);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

}  // namespace dbcompiler::join_common
