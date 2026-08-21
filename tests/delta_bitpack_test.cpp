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

#include "test_utils.hpp"

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/delta_bitpack.hpp>
#include <dbcompiler/error.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace {

using dbcompiler::Buffer;
using dbcompiler::delta_bitpack_payload_bytes;
using dbcompiler::DeltaBitpackMetadata;
using dbcompiler::EncodedSequence;
using dbcompiler::SizeType;

class DeltaBitpackTest : public dbcompiler::test::TestWithRmm {};

template <typename T>
EncodedSequence encode(std::vector<T> const& values,
                       rmm::cuda_stream_view stream,
                       rmm::device_async_resource_ref mr)
{
  std::unique_ptr<rmm::device_buffer> device_values =
    dbcompiler::test::copy_host_to_device(values, stream);
  stream.synchronize();
  return dbcompiler::encode_delta_bitpack<T>(
    static_cast<T const*>(device_values->data()), static_cast<SizeType>(values.size()), stream, mr);
}

/// Encodes `values` and decodes the payload back on the device. Returns the parameters the encoder
/// chose so a case can additionally assert what it picked.
template <typename T>
DeltaBitpackMetadata round_trip(std::vector<T> const& values,
                                rmm::cuda_stream_view stream,
                                rmm::device_async_resource_ref mr)
{
  SizeType const count          = static_cast<SizeType>(values.size());
  EncodedSequence const encoded = encode(values, stream, mr);
  EXPECT_EQ(encoded.spec().serialize(), "delta_bitpack");
  EXPECT_EQ(encoded.num_slots(), 1u);

  DeltaBitpackMetadata const params = encoded.slot(0).metadata.delta_bitpack;
  // The base is the first element's bit pattern, and the payload is one field per delta plus the
  // tail pad the unpack over-reads into.
  EXPECT_EQ(static_cast<T>(params.base_value_bits), values.front());
  EXPECT_EQ(encoded.slot(0).buffer.size(), delta_bitpack_payload_bytes(count, params.bit_width));
  EXPECT_EQ(params.num_values, count);

  Buffer const decoded =
    dbcompiler::decode_delta_bitpack<T>(encoded.slot(0).buffer.data(), params, count, stream, mr);
  std::vector<T> host(count);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    host.data(), decoded.data(), count * sizeof(T), cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();
  EXPECT_EQ(host, values);
  return params;
}

TEST_F(DeltaBitpackTest, DecodesNarrowSignedDeltasThatStraddleWords)
{
  // Deltas alternate -7 and +9, so every field needs a sign bit and the 5-bit fields cross a word
  // boundary every 32 bits.
  std::vector<int32_t> values{1000};
  for (int idx = 0; idx < 500; ++idx) {
    values.push_back(values.back() + (idx % 2 == 0 ? -7 : 9));
  }
  DeltaBitpackMetadata const params = round_trip(values, stream(), mr());
  EXPECT_EQ(params.bit_width, 5u);
}

TEST_F(DeltaBitpackTest, DecodesDeltasAsWideAsTheElementItself)
{
  // 0 to INT64_MIN is a delta whose magnitude needs 63 bits, so the field takes the element's full
  // 64 and a read of it spans three payload words.
  std::vector<int64_t> const values = {0,
                                       std::numeric_limits<int64_t>::min(),
                                       std::numeric_limits<int64_t>::max(),
                                       -1,
                                       1,
                                       -9876543210LL,
                                       9876543210LL,
                                       std::numeric_limits<int64_t>::min()};
  DeltaBitpackMetadata const params = round_trip(values, stream(), mr());
  EXPECT_EQ(params.bit_width, 64u);
}

TEST_F(DeltaBitpackTest, MonotonicRunBoundariesPayNoSignBit)
{
  // The shape of an RLE run-boundary stream: 0, each run's first row, then the row count. The
  // largest gap is 200, which an unsigned field holds in 8 bits where a signed one would need 9.
  std::vector<SizeType> values{0};
  for (SizeType run_idx = 1; run_idx <= 999; ++run_idx) {
    values.push_back(values.back() + 1 + (run_idx * 37) % 200);
  }
  values.push_back(values.back() + 5);
  DeltaBitpackMetadata const params = round_trip(values, stream(), mr());
  EXPECT_EQ(params.bit_width, 8u);
}

TEST_F(DeltaBitpackTest, ASequenceWithNothingToDeltaPacksNoBitsAtAll)
{
  // A constant sequence's deltas are all zero and a lone element has none, so both keep their value
  // in the metadata alone and their payload is the tail pad.
  DeltaBitpackMetadata const constant_params =
    round_trip(std::vector<int64_t>(300, -42), stream(), mr());
  EXPECT_EQ(constant_params.bit_width, 0u);

  DeltaBitpackMetadata const single_params = round_trip(std::vector<int32_t>{-7}, stream(), mr());
  EXPECT_EQ(single_params.bit_width, 0u);
  EXPECT_EQ(delta_bitpack_payload_bytes(1, 0), dbcompiler::delta_bitpack_tail_pad);
}

TEST_F(DeltaBitpackTest, RejectsAnEmptySequence)
{
  std::vector<int32_t> const values;
  EXPECT_THROW(encode(values, stream(), mr()), dbcompiler::LogicError);
}

}  // namespace
