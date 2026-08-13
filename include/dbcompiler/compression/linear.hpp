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

#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>

namespace dbcompiler {

// Whole-column linear-reference + bit-packing payload (little-endian); decode side in
// `compression/linear_device.cuh`. Where FOR_BITPACK references every value against one constant,
// this references row `i` against the line `slope * i + intercept` and packs the residual. A column
// that follows a linear trend then pays only the width of its deviation from that line rather than
// the width of its whole range, and a point decode stays O(1) because the reference is computed
// from the row index instead of loaded.
//
// The blob is byte-for-byte a FOR_BITPACK payload: uint32 words of LSB-first residuals from byte 0,
// plus a 16 B tail pad so the 64-bit unpack's 3-word read of the last value stays in bounds. The
// line itself is not in the payload -- `(slope, intercept, bit_width)` live on the host in the
// leaf's `EncodedSlot::metadata`. `bit_width == 0` means the column is exactly the line and the
// packed region is empty.

/// @brief Bytes a LINEAR payload needs for `num_rows` residuals of `bit_width` bits each.
[[nodiscard]] constexpr std::size_t linear_payload_bytes(SizeType num_rows, unsigned int bit_width)
{
  unsigned long long const packed_bits = static_cast<unsigned long long>(num_rows) * bit_width;
  std::size_t const packed_words       = static_cast<std::size_t>((packed_bits + 31ull) / 32ull);
  return packed_words * 4 + 16;
}

/**
 * @brief Encodes a device-resident fixed-width column against a whole-column line on the device.
 *
 * The line is chosen to minimize the packed width, and the search always includes a zero slope, so
 * the result is never wider than whole-column FOR would be. A slope whose line would leave the
 * int64 range is rejected rather than encoded wrapped.
 *
 * All work runs on `stream`. `T` is `int32_t` (covers INT32/DATE) or `int64_t` (covers
 * INT64/DECIMAL64).
 *
 * @param[in] d_values  Device pointer to `num_rows` values of type `T`.
 * @param[in] num_rows  Number of values; must be positive.
 * @param[in] stream    CUDA stream for all work.
 * @param[in] mr        Device memory resource for the blob and scratch.
 *
 * @return An owning single-node `linear` sequence holding the payload-only blob, with its
 *         `CompressionMetadata{.linear = {intercept, bit_width, slope}}` in the leaf's slot.
 */
template <typename T>
EncodedSequence encode_linear(T const* d_values,
                              SizeType num_rows,
                              rmm::cuda_stream_view stream,
                              rmm::device_async_resource_ref mr);

/**
 * @brief Decodes a whole LINEAR payload into a dense device buffer.
 *
 * Every row is decoded from its own row index, so this needs no index stream. Prefer
 * `launch_gather_decode_linear_data` when a position list already selects the rows worth decoding;
 * this is for a dense column, where there is no position list to gather through.
 *
 * `T` must match the type used during encoding. Decoding is enqueued on `stream` without
 * synchronization, so the payload must stay valid until that work completes.
 *
 * @throw LogicError if `payload` is null, `num_rows` is zero, or `metadata.bit_width` exceeds the
 *        width of `T`.
 *
 * @tparam T           Original element type; `int32_t` or `int64_t`.
 * @param[in] payload  Device pointer to the encoded payload.
 * @param[in] metadata Line and residual width recorded by the encoder.
 * @param[in] num_rows Number of encoded values; must be positive.
 * @param[in] stream   CUDA stream for the decode.
 * @param[in] mr       Device memory resource for the decoded values.
 *
 * @return An owning buffer of `num_rows` decoded elements.
 */
template <typename T>
[[nodiscard]] Buffer decode_linear(void const* payload,
                                   LinearMetadata metadata,
                                   SizeType num_rows,
                                   rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr);

/**
 * @brief Decodes a whole LINEAR payload using a runtime element type.
 *
 * INT32 and DATE payloads decode as `int32_t`; INT64 and DECIMAL64 payloads decode as `int64_t`.
 *
 * @throw NotImplementedError if `type` is not one the codec encodes.
 * @throw LogicError if `payload` is null, `num_rows` is zero, or `metadata.bit_width` exceeds the
 *        selected element width.
 *
 * @param[in] payload  Device pointer to the encoded payload.
 * @param[in] metadata Line and residual width recorded by the encoder.
 * @param[in] type     Runtime type of the encoded values.
 * @param[in] num_rows Number of encoded values; must be positive.
 * @param[in] stream   CUDA stream for the decode.
 * @param[in] mr       Device memory resource for the decoded values.
 *
 * @return An owning buffer of `num_rows` decoded elements.
 */
[[nodiscard]] Buffer decode_linear(void const* payload,
                                   LinearMetadata metadata,
                                   DataType type,
                                   SizeType num_rows,
                                   rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
