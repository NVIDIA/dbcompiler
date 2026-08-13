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

#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/table.cuh>

namespace dbcompiler {

// Decodes one row of a LINEAR payload: unpack the residual at `idx`, then add the line's value
// there. The payload is residuals only, so `payload_base` is where the bitstream starts and the
// whole reference comes from `(slope, intercept)`. Unsigned arithmetic throughout, so a line that
// runs above some of the column's values wraps back to the right answer.

__device__ inline int decode_linear_i32(void const* payload_base,
                                        long long slope,
                                        long long intercept,
                                        unsigned int bit_width,
                                        unsigned int idx)
{
  unsigned int const residual = for_bitpack_unpack_delta_i32(payload_base, bit_width, idx);
  long long const reference   = slope * static_cast<long long>(idx) + intercept;
  return static_cast<int>(static_cast<unsigned int>(static_cast<int>(reference)) + residual);
}

__device__ inline long long decode_linear_i64(void const* payload_base,
                                              long long slope,
                                              long long intercept,
                                              unsigned int bit_width,
                                              unsigned int idx)
{
  unsigned long long const residual = for_bitpack_unpack_delta_i64(payload_base, bit_width, idx);
  unsigned long long const reference =
    static_cast<unsigned long long>(slope) * static_cast<unsigned long long>(idx) +
    static_cast<unsigned long long>(intercept);
  return static_cast<long long>(reference + residual);
}

__device__ inline int decode_linear_slot_i32(ColumnLayout const* cols,
                                             void const* payload_base,
                                             unsigned int slot_idx,
                                             unsigned int idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[slot_idx];
  return decode_linear_i32(
    payload_base, metadata.linear.slope, metadata.linear.intercept, metadata.linear.bit_width, idx);
}

__device__ inline long long decode_linear_slot_i64(ColumnLayout const* cols,
                                                   void const* payload_base,
                                                   unsigned int slot_idx,
                                                   unsigned int idx)
{
  CompressionMetadata const metadata = cols->comp_metadata[slot_idx];
  return decode_linear_i64(
    payload_base, metadata.linear.slope, metadata.linear.intercept, metadata.linear.bit_width, idx);
}

}  // namespace dbcompiler
