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

namespace dbcompiler {

// Whole-column FOR + bit-packing payload (little-endian); decode side in
// `compression/for_bitpack_device.cuh`. The blob is payload only: uint32 words of LSB-first
// `value - min` deltas from byte 0, plus a 16 B tail pad so the 64-bit unpack's 3-word read of the
// last value stays in bounds. The (min_val, bit_width) live on the host in the leaf's
// `EncodedSlot::metadata`. `bit_width == 0` means every value equals `min` and the region is
// empty.

/**
 * @brief Encodes a device-resident fixed-width column into a whole-column FOR + bit-packing payload
 * on the device.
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
 * @return An owning single-node `for_bitpack` sequence holding the payload-only blob, with its
 *         `CompressionMetadata{.packed = {min_val, bit_width}}` in the leaf's slot.
 */
template <typename T>
EncodedSequence encode_for_bitpack(T const* d_values,
                                   SizeType num_rows,
                                   rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr);

/**
 * @brief Decodes a whole-column FOR + bit-packing payload into a dense device buffer.
 *
 * Use `launch_gather_decode_bitpacked_data` instead when a position list selects the rows to
 * decode. `T` must match the encoded type. Work is asynchronous, so `payload` must remain valid
 * until the stream reaches the decode.
 *
 * @throw LogicError if `payload` is null, `num_rows` is zero, or `metadata.bit_width` exceeds the
 *        width of `T`.
 *
 * @tparam T           Original element type; `int32_t` or `int64_t`.
 * @param[in] payload  Device pointer to the encoded payload.
 * @param[in] metadata Reference value and delta width recorded by the encoder.
 * @param[in] num_rows Number of encoded values; must be positive.
 * @param[in] stream   CUDA stream for the decode.
 * @param[in] mr       Device memory resource for the decoded values.
 *
 * @return An owning buffer of `num_rows` decoded elements.
 */
template <typename T>
[[nodiscard]] Buffer decode_for_bitpack(void const* payload,
                                        FixedWidthMetadata metadata,
                                        SizeType num_rows,
                                        rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr);

/**
 * @brief Decodes a whole-column FOR + bit-packing payload using a runtime element type.
 *
 * INT32 and DATE use `int32_t`; INT64 and DECIMAL64 use `int64_t`.
 *
 * @throw NotImplementedError if `type` is not one the codec encodes.
 * @throw LogicError if `payload` is null, `num_rows` is zero, or `metadata.bit_width` exceeds the
 *        selected element width.
 *
 * @param[in] payload  Device pointer to the encoded payload.
 * @param[in] metadata Reference value and delta width recorded by the encoder.
 * @param[in] type     Runtime type of the encoded values.
 * @param[in] num_rows Number of encoded values; must be positive.
 * @param[in] stream   CUDA stream for the decode.
 * @param[in] mr       Device memory resource for the decoded values.
 *
 * @return An owning buffer of `num_rows` decoded elements.
 */
[[nodiscard]] Buffer decode_for_bitpack(void const* payload,
                                        FixedWidthMetadata metadata,
                                        DataType type,
                                        SizeType num_rows,
                                        rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
