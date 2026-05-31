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

#include "slot.hpp"

#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <memory>
#include <string>
#include <vector>

namespace dbcompiler::groupby {

/**
 * @brief Validates that the mapped key input column indices are in range and type-compatible.
 *
 * Throws `LogicError` (prefixed with `operator_name`) when an index is out of range for `input`,
 * or when a mapped input column's type does not match the corresponding output key column type.
 *
 * @param key_input_column_indices  Index into `input` for each grouping-key column.
 * @param key_column_types          Expected output types of the grouping-key columns.
 * @param input                     Input table the indices refer to.
 * @param operator_name             Operator name used to prefix thrown error messages.
 */
void validate_key_input_column_indices(std::vector<SizeType> const& key_input_column_indices,
                                       std::vector<DataType> const& key_column_types,
                                       Table const& input,
                                       std::string const& operator_name);

/**
 * @brief Allocates an output table with one column per key and aggregate type.
 *
 * Key columns are appended first, followed by the aggregate columns. Each column owns a data
 * buffer sized for `num_rows`, plus a validity buffer when its type is nullable. The contents are
 * left uninitialized; the extract kernel fills them in.
 *
 * @param key_column_types         Types of the grouping-key columns, emitted first.
 * @param output_agg_column_types  Types of the aggregate-result columns, emitted after the keys.
 * @param num_rows                 Number of rows to allocate for every column.
 * @param stream                   Stream used for the allocations.
 * @param mr                       Device memory resource used for the allocations.
 * @return The allocated output table.
 */
std::unique_ptr<Table> make_output_table(std::vector<DataType> const& key_column_types,
                                         std::vector<DataType> const& output_agg_column_types,
                                         SizeType num_rows,
                                         rmm::cuda_stream_view stream,
                                         rmm::device_async_resource_ref mr);

/**
 * @brief Allocates the open-addressed hash table and initializes every slot to `empty_slot`.
 *
 * @param capacity  Number of slots to allocate.
 * @param stream    Stream used for the allocation and memset.
 * @param mr        Device memory resource used for the allocation.
 * @return The slot array with all slots set to empty.
 */
std::unique_ptr<rmm::device_uvector<Slot>> alloc_init_hash_map(SizeType capacity,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr);

/**
 * @brief Allocates per-slot aggregate states and runs the init kernel to initialize them.
 *
 * @param init_kernel     Compiled `groupby_init_kernel` launched over the aggregate states.
 * @param capacity        Number of aggregate-state slots (matches the hash-table capacity).
 * @param agg_state_size  Byte stride between consecutive aggregate states.
 * @param stream          Stream used for the allocation and kernel launch.
 * @param mr              Device memory resource used for the allocation.
 * @return The initialized aggregate-state buffer.
 */
std::unique_ptr<rmm::device_buffer> alloc_init_agg_states(CUfunction init_kernel,
                                                          SizeType capacity,
                                                          SizeType agg_state_size,
                                                          rmm::cuda_stream_view stream,
                                                          rmm::device_async_resource_ref mr);

}  // namespace dbcompiler::groupby
