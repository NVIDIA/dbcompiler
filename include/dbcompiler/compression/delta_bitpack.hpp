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
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>

namespace dbcompiler {

// Delta bit packing represents a non-empty sequence as its first value followed by the differences
// between adjacent values. Reconstructing element `i` requires a prefix sum through delta `i - 1`,
// so the encoding is sequential: consumers must decode the complete sequence before accessing
// arbitrary elements.
//
// The payload is an array of little-endian `uint32_t` words. It contains `count - 1` fields of
// `bit_width` bits, concatenated least-significant bit first. Field `i` stores
// `values[i + 1] - values[i]` at bit offset `i * bit_width`. The allocation ends with a zeroed
// 16-byte pad so the decoder can read a full unpacking window around the last field without a
// bounds check. The first value, field width, and element count are not stored in the payload:
// `base_value_bits` and `bit_width` are slot metadata, while the caller supplies `count`.
//
// The element type determines how fields are interpreted. Signed integer sequences use the
// narrowest two's-complement field that represents every delta; unsigned `SizeType` sequences use
// unsigned fields, avoiding a redundant sign bit for monotonic streams such as RLE boundaries.
// Delta calculation and reconstruction use unsigned modular arithmetic, which preserves all input
// bit patterns without signed overflow. A zero-width field represents a constant sequence or a
// single-element sequence and leaves only the tail pad in the payload.

/// Bytes reserved after the packed fields for the decoder's final unpacking window.
constexpr std::size_t delta_bitpack_tail_pad = 16;

/**
 * @brief Returns the required payload allocation size, including tail padding.
 *
 * Packed fields are rounded up to a whole `uint32_t` word before
 * `delta_bitpack_tail_pad` is added.
 *
 * @param[in] count     Number of elements; must be positive.
 * @param[in] bit_width Bits per packed delta.
 *
 * @return Number of payload bytes required for the given encoding parameters.
 */
[[nodiscard]] constexpr std::size_t delta_bitpack_payload_bytes(SizeType count,
                                                                unsigned int bit_width)
{
  std::size_t const packed_bits = static_cast<std::size_t>(count - 1) * bit_width;
  return (packed_bits + 31) / 32 * 4 + delta_bitpack_tail_pad;
}

/**
 * @brief Encodes a non-empty device sequence with whole-sequence delta bit packing.
 *
 * The encoder chooses one field width large enough for every adjacent delta and stores the first
 * element and selected width in the leaf metadata. `T` must be `int32_t`, `int64_t`, or `SizeType`;
 * these represent INT32/DATE values, INT64/DECIMAL64 values, and index streams respectively.
 *
 * The operation runs on `stream` and synchronizes it before returning because the selected width
 * and base value must be transferred to the host.
 *
 * @throw LogicError if `count` is zero.
 *
 * @tparam T        Element type and signedness of the packed deltas.
 * @param[in] d_values Device pointer to at least `count` elements of type `T`.
 * @param[in] count    Number of elements; must be positive.
 * @param[in] stream   CUDA stream used for encoding.
 * @param[in] mr       Device memory resource used for the payload.
 *
 * @return An owning, single-leaf `delta_bitpack` sequence.
 */
template <typename T>
[[nodiscard]] EncodedSequence encode_delta_bitpack(T const* d_values,
                                                   SizeType count,
                                                   rmm::cuda_stream_view stream,
                                                   rmm::device_async_resource_ref mr);

/**
 * @brief Decodes a delta-bitpacked payload into a dense device buffer.
 *
 * `T` must match the type used during encoding. The decoder interprets `base_value_bits` in that
 * type and reconstructs the sequence with an inclusive prefix sum. It does not modify any
 * containing `EncodedSequence`; callers replacing a leaf must do so separately.
 *
 * Decoding is enqueued on `stream` without synchronization. The payload must remain valid until
 * that work completes. The returned allocation contains `count * sizeof(T)` bytes of decoded
 * elements followed by `delta_bitpack_tail_pad` bytes reserved for safe vectorized over-reads.
 *
 * @throw LogicError if `payload` is null, `count` is zero, or `metadata.bit_width` exceeds the
 *        width of `T`.
 *
 * @tparam T          Original element type; must be `int32_t`, `int64_t`, or `SizeType`.
 * @param[in] payload Device pointer to a payload of at least
 *                    `delta_bitpack_payload_bytes(count, metadata.bit_width)` bytes.
 * @param[in] metadata Base value and field width recorded by the encoder.
 * @param[in] count    Number of encoded elements; must be positive.
 * @param[in] stream   CUDA stream used for decoding.
 * @param[in] mr       Device memory resource used for the output and temporary storage.
 *
 * @return An owning buffer containing the decoded elements and tail padding.
 */
template <typename T>
[[nodiscard]] Buffer decode_delta_bitpack(void const* payload,
                                          DeltaBitpackMetadata metadata,
                                          SizeType count,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr);

/**
 * @brief Decodes a delta-bitpacked payload using a runtime element type.
 *
 * INT32 and DATE payloads are decoded as `int32_t`; INT64 and DECIMAL64 payloads are decoded as
 * `int64_t`. Use the templated overload for `SizeType` streams.
 *
 * @throw NotImplementedError if `type` is not one the codec encodes.
 * @throw LogicError if `payload` is null, `count` is zero, or `metadata.bit_width` exceeds the
 *        selected element width.
 *
 * @param[in] payload  Device pointer to the encoded payload.
 * @param[in] metadata Base value and field width recorded by the encoder.
 * @param[in] type     Runtime type of the encoded elements.
 * @param[in] count    Number of encoded elements; must be positive.
 * @param[in] stream   CUDA stream used for decoding.
 * @param[in] mr       Device memory resource used for the output and temporary storage.
 *
 * @return An owning buffer containing the decoded elements and tail padding.
 */
[[nodiscard]] Buffer decode_delta_bitpack(void const* payload,
                                          DeltaBitpackMetadata metadata,
                                          DataType type,
                                          SizeType count,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
