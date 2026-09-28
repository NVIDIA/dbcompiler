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

#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <optional>

namespace dbcompiler {

class GPURuntime;

/**
 * @brief Maps a dbcompiler `DataType` to the cudf `data_type` that `from_cudf`/`to_cudf` use as the
 * canonical equivalent.
 *
 * Decimal scale is negated (cudf stores the base-10 exponent, dbcompiler stores its negation).
 * `DATE` maps to `cudf::type_id::TIMESTAMP_DAYS`, `STRING` to `cudf::type_id::STRING`, and the
 * remaining types map to their identically named cudf counterparts.
 *
 * @throw NotImplementedError if `type` is not one of the supported `DataType::TypeId` values.
 */
[[nodiscard]] cudf::data_type dbcompiler_type_to_cudf(DataType type);

/**
 * @brief Maps a cudf `data_type` to the dbcompiler `DataType` that `from_cudf` would assign to a
 * column with that cudf type and nullability.
 *
 * Inverse of `dbcompiler_type_to_cudf` (including the decimal scale negation). The `nullable`
 * flag is carried through unchanged.
 *
 * @throw NotImplementedError if `cudf_type` is not one of the supported cudf type ids.
 */
[[nodiscard]] DataType cudf_type_to_dbcompiler(cudf::data_type cudf_type, bool nullable);

/**
 * @brief Converts a cudf STRING column into a dbcompiler ColumnContents.
 *
 * cudf stores strings as an offsets child column (int32_t) plus a chars child column. This
 * function converts that representation into dbcompiler's 8-byte StringView words plus a varlen
 * buffer using a two-pass GPU kernel (plan + scatter).
 *
 * @param[in] column The cudf STRING column to convert (ownership is taken)
 * @param[in] stream CUDA stream for kernel launches and allocations
 * @param[in] mr     Device memory resource for allocations
 * @return ColumnContents with data (StringView words) and varlen (long string payload)
 */
ColumnContents convert_cudf_string_column(std::unique_ptr<cudf::column> column,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr);

/**
 * @brief Converts a dbcompiler string column back to a cudf STRING column.
 *
 * Dbcompiler stores strings as 8-byte StringView words (one per row) plus a varlen buffer for
 * long strings. This function converts that representation back into cudf's offsets + chars
 * format using a two-pass GPU kernel (lengths + scatter).
 *
 * @param[in] num_rows   Number of rows in the column
 * @param[in] data       Device buffer of StringView words (8 bytes per row, ownership taken)
 * @param[in] varlen     Device buffer of long-string payload (ownership taken, may be null)
 * @param[in] null_mask  Packed bitmask for null rows (ownership taken, may be null)
 * @param[in] null_count Number of null rows (0 if non-nullable)
 * @param[in] stream     CUDA stream for kernel launches and allocations
 * @param[in] mr         Device memory resource for allocations
 * @return A new cudf STRING column
 */
std::unique_ptr<cudf::column> convert_dbcompiler_string_to_cudf_column(
  SizeType num_rows,
  std::unique_ptr<rmm::device_buffer> data,
  std::unique_ptr<rmm::device_buffer> varlen,
  std::unique_ptr<rmm::device_buffer> null_mask,
  cudf::size_type null_count,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Converts a cudf table into a dbcompiler Table.
 *
 * Takes ownership of the cudf table. Fixed-width columns move their device buffers into
 * dbcompiler Columns; STRING columns are converted to dbcompiler's StringView layout. For
 * nullable columns the cudf bitmask is unpacked into a byte-per-row validity mask and null rows
 * in the data buffer are overwritten with the type's sentinel value.
 *
 * Type mapping:
 *   - cudf::INT32          <-> DataType::INT32
 *   - cudf::INT64          <-> DataType::INT64
 *   - cudf::FLOAT32        <-> DataType::FLOAT32
 *   - cudf::FLOAT64        <-> DataType::FLOAT64
 *   - cudf::TIMESTAMP_DAYS <-> DataType::DATE
 *   - cudf::DECIMAL64      <-> DataType::DECIMAL64 (scale is negated to match dbcompiler's
 *                            convention: value = underlying * 10^-scale)
 *   - cudf::STRING         <-> DataType::STRING
 *
 * @throw NotImplementedError if the table contains an unsupported column type or a column with
 *        a non-zero offset.
 *
 * @param[in] cudf_table The cudf table to convert
 * @param[in] stream     CUDA stream for kernel launches and allocations
 * @param[in] mr         Device memory resource for allocations
 * @return A new dbcompiler Table
 */
std::unique_ptr<Table> from_cudf(std::unique_ptr<cudf::table> cudf_table,
                                 rmm::cuda_stream_view stream,
                                 rmm::device_async_resource_ref mr);

/**
 * @brief Converts a dbcompiler Table back to a cudf table.
 *
 * Consumes the table by moving column buffers out. After this call the table is in a moved-from
 * state. Each output column's cudf type is derived from the corresponding dbcompiler column type.
 *
 * Validity is packed from byte-per-row into a cudf-style LSB bitmask and the null count is
 * counted on the GPU. STRING columns are re-emitted in cudf's offsets + chars layout. Owning
 * buffers are moved into the cudf output, while non-owning buffers are copied using `stream` and
 * `mr`.
 *
 * @param[in] table  The dbcompiler Table to convert (ownership is taken)
 * @param[in] stream CUDA stream for kernel launches and allocations
 * @param[in] mr     Device memory resource for allocations
 * @param[in] row_limit Optional maximum number of leading rows to convert
 * @return A new cudf table
 */
std::unique_ptr<cudf::table> to_cudf(std::unique_ptr<Table> table,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr,
                                     std::optional<SizeType> row_limit = std::nullopt);

/**
 * @brief Converts on the producing runtime and returns a ready cudf table.
 *
 * The result is ready on return. Both conversion and its eventual release select the runtime's
 * device and restore the caller's selection. The runtime must outlive the returned table and any
 * columns moved out of it.
 */
std::shared_ptr<cudf::table> to_cudf(std::unique_ptr<Table> table,
                                     GPURuntime& runtime,
                                     std::optional<SizeType> row_limit = std::nullopt);

}  // namespace dbcompiler
