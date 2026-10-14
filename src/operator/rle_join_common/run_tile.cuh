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

#include <dbcompiler/compression/for_bitpack_decode.hpp>
#include <dbcompiler/compression/linear_decode.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

// The run-oriented probe kernels all begin the same way: one warp claims `rle_runs_per_warp`
// consecutive runs of a whole-column RLE key and recovers each run's value and row span. Only what
// the warp does with those runs afterwards differs, so the recovery lives here and is shared.

namespace dbcompiler::rle_join {

/**
 * @brief Recovers one warp's tile of runs from a searchable whole-column RLE key.
 *
 * Lane `lane` takes run `tile_first_run + item * rle_warp_size + lane` for each item, so a warp
 * covers `rle_runs_per_warp` runs with coalesced reads. Runs past `num_runs` come back empty
 * (`run_starts[item] == run_ends[item] == 0`), which lets a caller keep every thread in the block
 * alive for a block-wide scan instead of returning early.
 *
 * A run's value is decoded from its own index rather than from a decompressed buffer, so the value
 * stream stays compressed; `codec` names the encoding it is read as. The row span comes straight
 * from the run-boundary stream, which must already be plain (that is what `AccessClass::searchable`
 * guarantees).
 *
 * @param[in]  cols                Layout of the chunk holding the key.
 * @param[in]  probe_key_data_slot Slot where the key's RLE tree starts (its interior node).
 * @param[in]  tile_first_run      Index of the first run this warp claims.
 * @param[in]  num_runs            Total runs in the key.
 * @param[in]  lane               This thread's lane within its warp.
 * @param[out] run_values          Each claimed run's value.
 * @param[out] run_starts          Each claimed run's first row.
 * @param[out] run_ends            Each claimed run's exclusive last row.
 */
template <CodecKind codec>
__device__ void read_run_tile(ColumnLayout const& cols,
                              unsigned int probe_key_data_slot,
                              unsigned int tile_first_run,
                              unsigned int num_runs,
                              int lane,
                              long long (&run_values)[rle_items_per_thread],
                              SizeType (&run_starts)[rle_items_per_thread],
                              SizeType (&run_ends)[rle_items_per_thread])
{
  static_assert(codec == CodecKind::plain || codec == CodecKind::for_bitpack ||
                codec == CodecKind::linear);
  unsigned int const run_values_slot = probe_key_data_slot + rle_run_values_offset;
  void const* const run_values_base  = slot_ptr(&cols, run_values_slot);
  CompressionMetadata const metadata = cols.comp_metadata[run_values_slot];
  auto const* const run_ends_base =
    static_cast<SizeType const*>(slot_ptr(&cols, probe_key_data_slot + rle_run_ends_offset));

  for (int item = 0; item < rle_items_per_thread; ++item) {
    unsigned int const run_idx =
      tile_first_run + static_cast<unsigned int>(item) * rle_warp_size + lane;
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

}  // namespace dbcompiler::rle_join
