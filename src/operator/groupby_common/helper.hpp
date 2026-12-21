/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>
#include <cuda/stream_ref>

#include <memory>
#include <string>
#include <vector>

namespace dbcompiler::groupby {

/**
 * @brief Checks the key mapping once when a groupby operator is constructed.
 *
 * Each key needs one mapping. Only derived keys may repeat the `no_key_input_column` marker.
 */
void validate_key_mapping(std::vector<SizeType> const& key_input_column_indices,
                          std::vector<DataType> const& key_column_types,
                          std::string const& operator_name);

/**
 * @brief Checks the alignment of an aggregate state once when a groupby operator is constructed.
 *
 * A state is aligned to 8 bytes, or to 16 bytes when it holds a 128-bit value. The size of a
 * 16-byte aligned state must be a multiple of 16, so that the states of an array are all aligned.
 */
void validate_state_alignment(SizeType agg_state_size,
                              SizeType agg_state_alignment,
                              std::string const& operator_name);

/**
 * @brief Validates that the mapped key input column indices are in range and type-compatible.
 *
 * `no_key_input_column` is accepted for a derived fixed-width key. Throws `LogicError` (prefixed
 * with `operator_name`) when an ordinary index is out of range for `input`, when its mapped input
 * column's type does not match the corresponding output key column type, or when a STRING key has
 * no backing input column.
 *
 * @param key_input_column_indices  Backing input column or `no_key_input_column` for each key.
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
                                         cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr);

/**
 * @brief Allocates per-slot aggregate states and runs the init kernel to initialize them.
 *
 * @param init_kernel          Compiled `groupby_init_kernel` launched over the aggregate states.
 * @param capacity             Number of aggregate-state slots (matches the hash-table capacity).
 * @param agg_state_size       Byte stride between consecutive aggregate states.
 * @param agg_state_alignment  Alignment in bytes that the address of every state must have.
 * @param stream               Stream used for the allocation and kernel launch.
 * @param mr                   Device memory resource used for the allocation.
 * @return The initialized aggregate-state buffer.
 */
std::unique_ptr<rmm::device_buffer> alloc_init_agg_states(CUfunction init_kernel,
                                                          SizeType capacity,
                                                          SizeType agg_state_size,
                                                          SizeType agg_state_alignment,
                                                          cuda::stream_ref stream,
                                                          rmm::device_async_resource_ref mr);

}  // namespace dbcompiler::groupby
