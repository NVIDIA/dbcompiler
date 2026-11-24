/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "helper.hpp"
#include "sort_config.hpp"

#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda/stream_ref>

namespace dbcompiler {

/// Initializes a padded index buffer: positions [0, num_rows) get the identity permutation,
/// positions [num_rows, pad_n_rows) get a sentinel value >= num_rows so the bitonic
/// comparator's padding guard sorts them last.
extern "C" __global__ void sort_init_indices(SizeType* indices,
                                             SizeType num_rows,
                                             SizeType pad_n_rows,
                                             SizeType sentinel)
{
  SizeType const idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pad_n_rows) { return; }
  indices[idx] = (idx < num_rows) ? idx : sentinel;
}

void launch_init_indices(SizeType* indices,
                         SizeType num_rows,
                         SizeType pad_n_rows,
                         SizeType sentinel,
                         cuda::stream_ref stream)
{
  auto const init_grid = 
    divide_round_up(pad_n_rows, static_cast<SizeType>(sort_internal::block_size));
  sort_init_indices<<<init_grid, sort_internal::block_size, 0, stream.get()>>>(
    indices, num_rows, pad_n_rows, sentinel);
}

}  // namespace dbcompiler
