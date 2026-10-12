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
#include <dbcompiler/utilities/helper.hpp>

#include <cassert>
#include <cstdint>

namespace dbcompiler {

inline constexpr SizeType hash_partition_block_size      = 128;
inline constexpr SizeType hash_partition_rows_per_thread = 8;
inline constexpr SizeType hash_partition_batch_rows =
  hash_partition_block_size * hash_partition_rows_per_thread;
inline constexpr SizeType hash_partition_max_grid_size = 80000;

// One range per partition present in a batch, in shared-memory row order. Global partition IDs
// stay in the packed row metadata. These ranges only locate each batch's contribution to an output.
struct BatchPartitionRange {
  SizeType shared_start;
  SizeType output_start;
};

DBCOMPILER_HOST_DEVICE constexpr SizeType batch_partition_capacity(SizeType num_partitions)
{ return num_partitions < hash_partition_batch_rows ? num_partitions : hash_partition_batch_rows; }

// Each row stores a 16-bit global partition ID and a 16-bit absolute SMEM row position.
// Callers reject configurations exceeding either field before launching a kernel.
constexpr bool partition_metadata_fits(SizeType num_partitions, SizeType batch_rows)
{ return num_partitions <= UINT16_MAX + 1U && batch_rows <= UINT16_MAX + 1U; }

DBCOMPILER_HOST_DEVICE constexpr SizeType pack_partition_metadata(SizeType partition,
                                                                  SizeType shared_offset)
{
  assert(partition <= UINT16_MAX);
  assert(shared_offset <= UINT16_MAX);
  return (partition << 16) | shared_offset;
}

DBCOMPILER_HOST_DEVICE constexpr SizeType unpack_partition(SizeType packed) { return packed >> 16; }

DBCOMPILER_HOST_DEVICE constexpr SizeType unpack_shared_offset(SizeType packed)
{ return packed & UINT16_MAX; }

}  // namespace dbcompiler
