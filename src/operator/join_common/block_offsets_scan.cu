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

#include "block_offsets_scan.hpp"

#include <dbcompiler/error.hpp>

#include <rmm/device_buffer.hpp>

#include <cub/device/device_scan.cuh>

#include <cstddef>

namespace dbcompiler::join_common {

void launch_block_offsets_scan(uint64_t const* block_output_counts,
                               SizeType num_blocks,
                               uint64_t* block_output_offsets,
                               rmm::cuda_stream_view stream,
                               rmm::device_async_resource_ref mr)
{
  // Zero the leading entry, then write the inclusive sum of the counts into the trailing entries
  // [1, num_blocks]. The result is an exclusive prefix sum in entries [0, num_blocks) with the
  // grand total in entry num_blocks.
  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(block_output_offsets, 0, sizeof(uint64_t), stream.value()));

  std::size_t temp_storage_bytes = 0;
  DBCOMPILER_CUDA_TRY(cub::DeviceScan::InclusiveSum(nullptr,
                                                    temp_storage_bytes,
                                                    block_output_counts,
                                                    block_output_offsets + 1,
                                                    num_blocks,
                                                    stream.value()));
  rmm::device_buffer temp_storage(temp_storage_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cub::DeviceScan::InclusiveSum(temp_storage.data(),
                                                    temp_storage_bytes,
                                                    block_output_counts,
                                                    block_output_offsets + 1,
                                                    num_blocks,
                                                    stream.value()));
}

}  // namespace dbcompiler::join_common
