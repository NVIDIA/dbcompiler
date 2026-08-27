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

#include <dbcompiler/compression/decode.hpp>
#include <dbcompiler/compression/delta_bitpack.hpp>
#include <dbcompiler/compression/for_bitpack.hpp>
#include <dbcompiler/compression/linear.hpp>
#include <dbcompiler/error.hpp>

namespace dbcompiler {

template <typename T>
Buffer decode_full_stream(CodecKind kind,
                          EncodedSlot const& encoded,
                          SizeType count,
                          rmm::cuda_stream_view stream,
                          rmm::device_async_resource_ref mr)
{
  switch (kind) {
    case CodecKind::for_bitpack:
      return decode_for_bitpack<T>(
        encoded.buffer.data(), encoded.metadata.packed, count, stream, mr);
    case CodecKind::delta_bitpack: {
      DeltaBitpackMetadata const params = encoded.metadata.delta_bitpack;
      DBCOMPILER_EXPECTS(
        encoded.buffer.size() >= delta_bitpack_payload_bytes(count, params.bit_width),
        "decode_full_stream: the delta-bitpacked payload is smaller than the element count needs");
      return decode_delta_bitpack<T>(encoded.buffer.data(), params, count, stream, mr);
    }
    case CodecKind::linear:
      return decode_linear<T>(encoded.buffer.data(), encoded.metadata.linear, count, stream, mr);
    case CodecKind::plain:
    case CodecKind::rle: break;
  }
  throw NotImplementedError{"decode_full_stream: codec has no whole-stream decoder for this type"};
}

template Buffer decode_full_stream<int32_t>(
  CodecKind, EncodedSlot const&, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);
template Buffer decode_full_stream<int64_t>(
  CodecKind, EncodedSlot const&, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);
template Buffer decode_full_stream<SizeType>(
  CodecKind, EncodedSlot const&, SizeType, rmm::cuda_stream_view, rmm::device_async_resource_ref);

Buffer decode_full_stream(CodecKind kind,
                          EncodedSlot const& encoded,
                          DataType type,
                          SizeType count,
                          rmm::cuda_stream_view stream,
                          rmm::device_async_resource_ref mr)
{
  switch (type.type_id()) {
    case DataType::INT32:
    case DataType::DATE: return decode_full_stream<int32_t>(kind, encoded, count, stream, mr);
    case DataType::INT64:
    case DataType::DECIMAL64: return decode_full_stream<int64_t>(kind, encoded, count, stream, mr);
    default: throw NotImplementedError{"decode_full_stream: unsupported encoded column type"};
  }
}

}  // namespace dbcompiler
