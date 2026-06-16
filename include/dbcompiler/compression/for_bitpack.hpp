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

#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>

namespace dbcompiler {

// Self-describing whole-column FOR + bit-packing blob layout (little-endian). The decode side lives
// in the NVRTC-includable `compression/for_bitpack_device.cuh`; the constants below must stay in
// sync. The whole column shares one reference and bit width (no frames), so the header carries them
// directly and both the 32- and 64-bit codecs use the same layout (`min` is sign-extended into the
// int64 field):
//
//   Header (16 B): uint32 num_rows, uint32 bit_width, int64 min.
//   Packed region: uint32 words holding LSB-first `value - min` deltas, starting at byte 16 (the
//   header is exactly 16B, so the region is already 16B aligned). `bit_width == 0` means every
//   value equals `min` and the region occupies no words.

/// Header size in bytes; the packed region begins immediately after it (16B aligned).
constexpr std::size_t for_bitpack_header_bytes = 16;

/// Byte offset of the `bit_width` field within the header.
constexpr std::size_t for_bitpack_bit_width_offset = 4;

/// Byte offset of the (sign-extended int64) `min` field within the header.
constexpr std::size_t for_bitpack_min_val_offset = 8;

/// Byte offset of the packed delta words (right after the header, already 16B aligned).
constexpr std::size_t for_bitpack_packed_byte_offset = for_bitpack_header_bytes;

/**
 * @brief Encodes a device-resident fixed-width column into a whole-column FOR + bit-packing blob on
 * the device.
 *
 * All work runs on `stream` with no device-to-host transfer of the data itself (only the column
 * min/max are read back to size the allocation). `T` is `int32_t` (covers INT32/DATE) or `int64_t`
 * (covers INT64/DECIMAL64). The whole column is encoded against a single `(min, bit_width)`.
 *
 * @param[in] d_values  Device pointer to `num_rows` values of type `T`.
 * @param[in] num_rows  Number of values; must be positive.
 * @param[in] stream    CUDA stream for all work.
 * @param[in] mr        Device memory resource for the blob and scratch.
 *
 * @return Owning device buffer holding the self-describing blob.
 */
template <typename T>
std::unique_ptr<rmm::device_buffer> encode_for_bitpack(T const* d_values,
                                                       SizeType num_rows,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
