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
// input buffers into a shared memory tile buffer. Staging is per buffer, so a column may stage its
// fixed-width data or its position list independently. Slots aliasing one buffer (e.g. columns
// sharing a position list) carry the owning slot's offset tagged with `column_layout_alias_flag`,
// so only the owner issues the copy. Staging never decodes -- that is the JIT fragments' job -- it
// only copies the payload bytes the tile's rows live in, which is what `preload_slice` works out.

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda/barrier>
#include <cuda/ptx>

#include <cstddef>
#include <utility>

namespace dbcompiler {

/// What one slot's tile copy reads: where in the slot's payload it starts and how many bytes it
/// takes, padded to cp.async.bulk's 16B granularity.
struct PreloadSlice {
  std::size_t src_offset;
  unsigned num_bytes;
};

/// Sizes a preloaded slot's contiguous bitstream slice at `bit_width` bits per row.
__device__ __forceinline__ PreloadSlice preload_slice(CompressionMetadata const& metadata,
                                                      SizeType tile_start_row,
                                                      SizeType tile_num_rows)
{
  unsigned const bit_width = metadata.packed.bit_width;
  unsigned const num_bytes = static_cast<unsigned>(
    divide_round_up(static_cast<unsigned long long>(tile_num_rows) * bit_width, 8ull));
  return {static_cast<std::size_t>(tile_start_row) * bit_width / 8, (num_bytes + 15u) & ~15u};
}

/// Preloads a tile's global memory buffers into the shared-memory and returns the token to wait on.
/// The over-read stays inside the >=256B-aligned source allocation and the tile buffer's +16B
/// slack.
__device__ __forceinline__ cuda::barrier<cuda::thread_scope_block>::arrival_token stage_tile(
  cuda::barrier<cuda::thread_scope_block>& bar,
  std::byte* tile_buffer,
  ColumnLayout const& cols,
  SizeType tile_start_row,
  SizeType tile_num_rows)
{
  if (threadIdx.x != 0) { return bar.arrive(); }

  // The barrier needs the total padded transaction bytes before any copy is issued.
  // A slot issues a copy iff its alias flag is clear: the not-preloaded sentinel and alias slots
  // (columns sharing an already-staged buffer) both carry the flag bit.
  unsigned total_bytes = 0;
  for (unsigned int slot = 0; slot < cols.num_slots; ++slot) {
    if (cols.shared_offset[slot] & column_layout_alias_flag) { continue; }
    total_bytes += preload_slice(cols.comp_metadata[slot], tile_start_row, tile_num_rows).num_bytes;
  }
  cuda::barrier<cuda::thread_scope_block>::arrival_token token =
    cuda::device::barrier_arrive_tx(bar, 1, total_bytes);

  // Issue one bulk copy per owned slice of the shared-memory buffer.
  for (unsigned int slot = 0; slot < cols.num_slots; ++slot) {
    if (cols.shared_offset[slot] & column_layout_alias_flag) { continue; }
    PreloadSlice const slice =
      preload_slice(cols.comp_metadata[slot], tile_start_row, tile_num_rows);
    if (slice.num_bytes == 0) { continue; }
    void const* src = static_cast<std::byte const*>(cols.buffer_ptr[slot]) + slice.src_offset;
    cuda::ptx::cp_async_bulk(
      cuda::ptx::space_shared,
      cuda::ptx::space_global,
      // Owner offsets have the flag bit clear, so they are used without masking.
      tile_buffer + cols.shared_offset[slot],
      src,
      slice.num_bytes,
      cuda::device::barrier_native_handle(bar));
  }
  return token;
}

}  // namespace dbcompiler
