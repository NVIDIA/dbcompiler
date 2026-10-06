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
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <vector>

namespace dbcompiler {

struct PartitionedRowIndices {
  rmm::device_uvector<SizeType> row_indices;
  /// One host offset per partition boundary, including the final row count.
  std::vector<SizeType> offsets;
};

[[nodiscard]] PartitionedRowIndices stable_partition_row_indices(
  rmm::device_uvector<SizeType> partition_ids,
  rmm::device_uvector<SizeType> row_indices,
  SizeType num_partitions,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

[[nodiscard]] rmm::device_uvector<SizeType> make_contiguous_row_indices(
  SizeType start, SizeType count, rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
