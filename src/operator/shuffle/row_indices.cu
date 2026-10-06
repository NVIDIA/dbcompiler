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

#include "row_indices.hpp"

#include <dbcompiler/error.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>

#include <bit>
#include <cstddef>
#include <utility>

namespace dbcompiler {

PartitionedRowIndices stable_partition_row_indices(rmm::device_uvector<SizeType> partition_ids,
                                                   rmm::device_uvector<SizeType> row_indices,
                                                   SizeType num_partitions,
                                                   rmm::cuda_stream_view stream,
                                                   rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(num_partitions > 0, "Hash partition count must be positive");
  DBCOMPILER_EXPECTS(partition_ids.size() == row_indices.size(),
                     "Partition IDs and row indices must have equal lengths");
  SizeType const num_rows = static_cast<SizeType>(row_indices.size());
  if (num_rows == 0) {
    return {std::move(row_indices), std::vector<SizeType>(num_partitions + 1, 0)};
  }
  if (num_partitions == 1) { return {std::move(row_indices), std::vector<SizeType>{0, num_rows}}; }

  rmm::device_uvector<SizeType> sorted_partition_ids(num_rows, stream, mr);
  rmm::device_uvector<SizeType> sorted_row_indices(num_rows, stream, mr);
  int const end_bit           = static_cast<int>(std::bit_width(num_partitions - 1));
  std::size_t temporary_bytes = 0;
  DBCOMPILER_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                      temporary_bytes,
                                                      partition_ids.data(),
                                                      sorted_partition_ids.data(),
                                                      row_indices.data(),
                                                      sorted_row_indices.data(),
                                                      num_rows,
                                                      0,
                                                      end_bit,
                                                      stream.value()));
  rmm::device_buffer temporary(temporary_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cub::DeviceRadixSort::SortPairs(temporary.data(),
                                                      temporary_bytes,
                                                      partition_ids.data(),
                                                      sorted_partition_ids.data(),
                                                      row_indices.data(),
                                                      sorted_row_indices.data(),
                                                      num_rows,
                                                      0,
                                                      end_bit,
                                                      stream.value()));

  rmm::device_uvector<SizeType> device_offsets(num_partitions + 1, stream, mr);
  auto const first_partition = thrust::make_counting_iterator<SizeType>(0);
  thrust::lower_bound(rmm::exec_policy(stream, mr),
                      sorted_partition_ids.begin(),
                      sorted_partition_ids.end(),
                      first_partition,
                      first_partition + num_partitions + 1,
                      device_offsets.begin());

  std::vector<SizeType> offsets(num_partitions + 1);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(offsets.data(),
                                      device_offsets.data(),
                                      offsets.size() * sizeof(SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();
  return {std::move(sorted_row_indices), std::move(offsets)};
}

rmm::device_uvector<SizeType> make_contiguous_row_indices(SizeType start,
                                                          SizeType count,
                                                          rmm::cuda_stream_view stream,
                                                          rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<SizeType> indices(count, stream, mr);
  thrust::sequence(rmm::exec_policy(stream, mr), indices.begin(), indices.end(), start);
  return indices;
}

}  // namespace dbcompiler
