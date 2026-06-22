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

// TMA (cp.async.bulk) preload helpers used by operator kernels. Stage `tile_rows` slices of their
// preloaded input columns into a shared-memory buffer. The staging is codec-independent: it
// copies `bit_width` bits per value and never decodes (It's the JIT fragments' responsibility to
// decode).

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda/barrier>
#include <cuda/ptx>

#include <cstddef>
#include <utility>

namespace dbcompiler {

/// Number of bytes one preloaded column needs, padded to cp.async.bulk's 16B granularity.
/// `bit_width` is the bits per stored value (the FOR packed width, or `8 * elem_size` for an
/// uncompressed column).
__device__ __forceinline__ unsigned preload_tile_bytes(unsigned bit_width, SizeType tile_num_rows)
{
  unsigned const num_bytes = static_cast<unsigned>(
    divide_round_up(static_cast<unsigned long long>(tile_num_rows) * bit_width, 8ull));
  return (num_bytes + 15u) & ~15u;
}

/// Preloads this tile's column slices from global memory into the shared-memory buffer: thread 0
/// issues one cp.async.bulk per staged column and registers the total transaction bytes on `bar`
/// (other threads just arrive), returning the token to wait on. The over-read stays inside the
/// >=256B-aligned source allocation and the tile buffer's +16B slack.
__device__ __forceinline__ cuda::barrier<cuda::thread_scope_block>::arrival_token stage_tile(
  cuda::barrier<cuda::thread_scope_block>& bar,
  std::byte* tile_buffer,
  ColumnLayout const& cols,
  SizeType num_cols,
  SizeType tile_start_row,
  SizeType tile_num_rows)
{
  if (threadIdx.x != 0) { return bar.arrive(); }

  // The barrier needs the total padded transaction bytes before any copy is issued.
  unsigned total_bytes = 0;
  for (SizeType col = 0; col < num_cols; ++col) {
    if (cols.shared_offset[4 * col] == column_layout_not_preloaded) { continue; }
    total_bytes += preload_tile_bytes(cols.comp_metadata[4 * col].bit_width, tile_num_rows);
  }
  cuda::barrier<cuda::thread_scope_block>::arrival_token token =
    cuda::device::barrier_arrive_tx(bar, 1, total_bytes);

  // Issue one bulk copy per staged column into its slot in the shared-memory buffer.
  for (SizeType col = 0; col < num_cols; ++col) {
    if (cols.shared_offset[4 * col] == column_layout_not_preloaded) { continue; }
    unsigned const bit_width  = cols.comp_metadata[4 * col].bit_width;
    unsigned const bulk_bytes = preload_tile_bytes(bit_width, tile_num_rows);
    if (bulk_bytes == 0) { continue; }
    void const* src = static_cast<std::byte const*>(cols.buffer_ptr[4 * col]) +
                      static_cast<std::size_t>(tile_start_row) * bit_width / 8;
    cuda::ptx::cp_async_bulk(cuda::ptx::space_shared,
                             cuda::ptx::space_global,
                             tile_buffer + cols.shared_offset[4 * col],
                             src,
                             bulk_bytes,
                             cuda::device::barrier_native_handle(bar));
  }
  return token;
}

}  // namespace dbcompiler
