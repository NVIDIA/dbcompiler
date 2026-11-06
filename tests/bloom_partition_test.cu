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

#include "../src/operator/join_build/bloom_partition.hpp"
#include "test_utils.hpp"

#include <dbcompiler/primitive/bloom_filter.cuh>

#include <algorithm>

namespace {

using dbcompiler::SizeType;

__global__ void insert_unsorted(uint32_t const* hashes,
                                SizeType num_rows,
                                uint32_t* filter,
                                SizeType num_words)
{
  SizeType const row_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (row_idx < num_rows) { dbcompiler::bloom_filter_insert(filter, num_words, hashes[row_idx]); }
}

class BloomPartitionTest : public dbcompiler::test::TestWithRmm {};

TEST_F(BloomPartitionTest, MatchesUnsortedInsertionAndPreservesInput)
{
  SizeType constexpr num_rows = 100003;
  std::vector<uint32_t> hashes(num_rows);
  uint32_t state = 0x12345678u;
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    state           = state * 1664525u + 1013904223u;
    hashes[row_idx] = row_idx % 7 == 0 ? 0xffffffffu : state;
  }
  rmm::device_buffer input(hashes.data(), hashes.size() * sizeof(uint32_t), stream(), mr());
  for (SizeType num_words : {1u, 127u, 65537u}) {
    std::vector<uint32_t> initial(num_words, 0x01010101u);
    std::size_t const filter_bytes = initial.size() * sizeof(uint32_t);
    rmm::device_buffer expected(initial.data(), filter_bytes, stream(), mr());
    rmm::device_buffer actual(initial.data(), filter_bytes, stream(), mr());
    insert_unsorted<<<(num_rows + 255) / 256, 256, 0, stream().get()>>>(
      static_cast<uint32_t const*>(input.data()),
      num_rows,
      static_cast<uint32_t*>(expected.data()),
      num_words);
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
    dbcompiler::build_partitioned_bloom_filter(static_cast<uint32_t const*>(input.data()),
                                               num_rows,
                                               static_cast<uint32_t*>(actual.data()),
                                               num_words,
                                               stream(),
                                               mr());
    std::vector<uint32_t> expected_host(num_words);
    std::vector<uint32_t> actual_host(num_words);
    std::vector<uint32_t> input_host(num_rows);
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      expected_host.data(), expected.data(), filter_bytes, cudaMemcpyDeviceToHost, stream().get()));
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      actual_host.data(), actual.data(), filter_bytes, cudaMemcpyDeviceToHost, stream().get()));
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      input_host.data(), input.data(), input.size(), cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
    EXPECT_EQ(actual_host, expected_host) << "num_words=" << num_words;
    EXPECT_EQ(input_host, hashes);
  }
}

TEST_F(BloomPartitionTest, EmptyInputNeedsNoBuffers)
{
  EXPECT_NO_THROW(
    dbcompiler::build_partitioned_bloom_filter(nullptr, 0, nullptr, 0, stream(), mr()));
  stream().sync();
}

}  // namespace
