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
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/utilities/helper.hpp>

namespace dbcompiler {

// LINEAR applies `slope * row + intercept` to the shared bit-packed residual layout. Staged
// payloads use a tile-local residual index while the reference continues to use the global row.

/// Computes the reference at `row_idx` with fixed-width wraparound.
DBCOMPILER_HOST_DEVICE inline unsigned long long linear_reference(long long slope,
                                                                  long long intercept,
                                                                  unsigned int row_idx)
{
  return static_cast<unsigned long long>(slope) * static_cast<unsigned long long>(row_idx) +
         static_cast<unsigned long long>(intercept);
}

DBCOMPILER_HOST_DEVICE inline int decode_linear_i32(void const* payload_base,
                                                    long long slope,
                                                    long long intercept,
                                                    unsigned int bit_width,
                                                    unsigned int residual_idx,
                                                    unsigned int row_idx)
{
  unsigned int const residual =
    unpack_bitpacked_residual_i32(payload_base, bit_width, residual_idx);
  unsigned int const reference =
    static_cast<unsigned int>(linear_reference(slope, intercept, row_idx));
  return static_cast<int>(reference + residual);
}

DBCOMPILER_HOST_DEVICE inline long long decode_linear_i64(void const* payload_base,
                                                          long long slope,
                                                          long long intercept,
                                                          unsigned int bit_width,
                                                          unsigned int residual_idx,
                                                          unsigned int row_idx)
{
  unsigned long long const residual =
    unpack_bitpacked_residual_i64(payload_base, bit_width, residual_idx);
  return static_cast<long long>(linear_reference(slope, intercept, row_idx) + residual);
}

/// Decodes a 32-bit LINEAR value.
DBCOMPILER_HOST_DEVICE inline int decode_linear_slot_i32(ColumnLayout const* cols,
                                                         void const* payload_base,
                                                         unsigned int slot_idx,
                                                         unsigned int residual_idx,
                                                         unsigned int row_idx)
{
  LinearMetadata const line = cols->comp_metadata[slot_idx].linear;
  return decode_linear_i32(
    payload_base, line.slope, line.intercept, line.bit_width, residual_idx, row_idx);
}

/// Decodes a 64-bit LINEAR value.
DBCOMPILER_HOST_DEVICE inline long long decode_linear_slot_i64(ColumnLayout const* cols,
                                                               void const* payload_base,
                                                               unsigned int slot_idx,
                                                               unsigned int residual_idx,
                                                               unsigned int row_idx)
{
  LinearMetadata const line = cols->comp_metadata[slot_idx].linear;
  return decode_linear_i64(
    payload_base, line.slope, line.intercept, line.bit_width, residual_idx, row_idx);
}

}  // namespace dbcompiler
