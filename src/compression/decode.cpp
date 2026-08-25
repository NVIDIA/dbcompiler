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

bool supports_full_stream_decode(CodecKind kind)
{
  switch (kind) {
    case CodecKind::for_bitpack:
    case CodecKind::delta_bitpack:
    case CodecKind::linear: return true;
    case CodecKind::plain:
    case CodecKind::rle: return false;
  }
  throw LogicError{"supports_full_stream_decode: unhandled codec"};
}

Buffer decode_full_stream(CodecKind kind,
                          EncodedSlot const& encoded,
                          DataType type,
                          SizeType count,
                          rmm::cuda_stream_view stream,
                          rmm::device_async_resource_ref mr)
{
  switch (kind) {
    case CodecKind::for_bitpack:
      return decode_for_bitpack(
        encoded.buffer.data(), encoded.metadata.packed, type, count, stream, mr);
    case CodecKind::delta_bitpack: {
      DeltaBitpackMetadata const params = encoded.metadata.delta_bitpack;
      DBCOMPILER_EXPECTS(
        encoded.buffer.size() >= delta_bitpack_payload_bytes(count, params.bit_width),
        "decode_full_stream: the delta-bitpacked payload is smaller than the element count needs");
      return decode_delta_bitpack(encoded.buffer.data(), params, type, count, stream, mr);
    }
    case CodecKind::linear:
      return decode_linear(encoded.buffer.data(), encoded.metadata.linear, type, count, stream, mr);
    case CodecKind::plain:
    case CodecKind::rle:
      throw NotImplementedError{"decode_full_stream: codec has no whole-stream decoder"};
  }
  throw LogicError{"decode_full_stream: unhandled codec"};
}

}  // namespace dbcompiler
