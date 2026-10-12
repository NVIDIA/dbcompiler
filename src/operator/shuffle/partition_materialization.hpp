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

#include "partition_metadata.hpp"

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <span>
#include <vector>

namespace dbcompiler {

class Table;

/// Prepares value streams and shared position lists for random reads without changing row layout.
/// Whole-stream decoding and RLE resolution can be reused across all output partitions.
/// Random-access codecs stay compressed. Shared position-list descriptors keep their encoding.
void prepare_partition_input(Table& input,
                             rmm::cuda_stream_view stream,
                             rmm::device_async_resource_ref mr);

/// Materializes dense, owning partitions from packed row routing and per-batch output ranges.
/// Routing must use the batch layout defined in partition_metadata.hpp. Empty partitions are null,
/// and row order within each partition is unspecified.
[[nodiscard]] std::vector<std::unique_ptr<Table>> materialize_partitions(
  Table& input,
  rmm::device_uvector<SizeType> row_metadata,
  rmm::device_uvector<BatchPartitionRange> batch_ranges,
  rmm::device_uvector<SizeType> batch_partition_counts,
  rmm::device_uvector<SizeType> partition_counts,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/// Creates a dense output partition from a nonempty logical row range prepared for random reads.
/// Listed columns borrow plain, dense input ranges. Their source storage must outlive the output.
/// Other columns own their materialized data, including compacted string storage.
[[nodiscard]] std::unique_ptr<Table> make_split_partition(
  Table const& input,
  SizeType start,
  SizeType count,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr,
  std::span<SizeType const> borrowed_columns = {});

}  // namespace dbcompiler
