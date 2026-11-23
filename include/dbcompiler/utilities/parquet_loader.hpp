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

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/runtime/memory_location.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace dbcompiler {

class ClusterControlPlane;

/**
 * @brief Loads one or more Parquet files into a preconfigured catalog table.
 *
 * The catalog must already have `table_name` registered with a schema of N columns. `column_names`
 * is a Parquet-side projection list of the same length N: `column_names[i]` is the column to
 * project from each Parquet file, and its read result is placed at slot `i` of the appended
 * partition (matched positionally to `schema[i]`). The Parquet-side and catalog-side names are
 * independent; only the count and positional order must agree.
 *
 * For each column whose Parquet-native cudf type differs from the catalog's declared `DataType`,
 * the loader applies `cudf::cast` after reading. The set of allowed casts is whatever cudf itself
 * supports (see `cudf::is_supported_cast`); unsupported casts are rejected up front with
 * `LogicError` before any GPU work happens.
 *
 * Nullability is reconciled per column after casting so that the parquet file's REQUIRED/OPTIONAL
 * annotation does not need to match the catalog's `nullable` flag exactly. If the catalog
 * declares a column nullable but the parquet column was read as non-nullable, the appended
 * partition's column carries the catalog's nullable `DataType` and no validity mask (a legal
 * DBCompiler state). If the catalog declares the column non-nullable and the parquet column has a
 * null mask but no actual nulls, the mask is stripped. If the catalog declares the column
 * non-nullable and the parquet column has at least one actual null, `LogicError` is thrown.
 *
 * Partitioning is greedy and crosses file boundaries: row groups are packed in file order until
 * the next row group would push the chunk's row count above `soft_row_limit`, then the chunk is
 * emitted, converted to a `Table`, and appended to the catalog. A single row group whose row
 * count already exceeds the budget is emitted alone. The very last partition may be smaller.
 *
 * Any partitions previously appended to `table_name` are preserved; new partitions are appended
 * to the existing list.
 *
 * Loading uses two resources: `scratch_mr` for all transient work (the cudf parquet read, casts,
 * and compression temporaries) and `storage_mr` for the final, persistent column buffers. When the
 * two differ, each finished partition's buffers are copied from `scratch_mr` into `storage_mr` and
 * the device scratch is freed, so the catalog holds the table in `storage_mr` while scratch stays
 * on the device. Passing the same resource for both skips the copy.
 *
 * @param[in,out] catalog        Catalog containing the registered table; must outlive the call.
 * @param[in]     table_name     Name of the registered catalog table.
 * @param[in]     parquet_paths  Parquet files to load, in order.
 * @param[in]     column_names   Parquet-side column names to project, positionally aligned with
 *                               the catalog's registered schema.
 * @param[in]     soft_row_limit Soft upper bound on rows per emitted partition; a single row
 *                               group exceeding this value is emitted alone.
 * @param[in]     stream         CUDA stream used for device operations.
 * @param[in]     scratch_mr     Device memory resource for transient load work (cudf read, casts,
 *                               compression scratch).
 * @param[in]     storage_mr     Memory resource for the persistent partition buffers. Pass the same
 *                               resource as `scratch_mr` to keep the table where it was built.
 *
 * @throw LogicError if `table_name` is not registered, `column_names.size()` differs from the
 *        registered schema's column count, `parquet_paths` or `column_names` is empty, a name in
 *        `column_names` is missing from any file, a required cast is not supported by cudf, or a
 *        parquet column has actual nulls but the catalog declares the column non-nullable.
 * @throw NotImplementedError if any projected column has nested children (LIST/STRUCT/etc.).
 */
void load_parquet_to_catalog(Catalog& catalog,
                             std::string const& table_name,
                             std::vector<std::string> const& parquet_paths,
                             std::vector<std::string> const& column_names,
                             std::size_t soft_row_limit,
                             cuda::stream_ref stream,
                             rmm::device_async_resource_ref scratch_mr,
                             rmm::device_async_resource_ref storage_mr);

/// One destination in the loader's round-robin rotation. Storage may be device or node-bound host
/// memory. The caller owns resources and excludes concurrent executions on these runtimes.
struct ParquetLoadDestination {
  GPUDeviceId device;
  cuda::stream_ref stream;
  rmm::device_async_resource_ref scratch_mr;
  rmm::device_async_resource_ref storage_mr;
};

/**
 * @brief Loads partitions round-robin over destinations, continuing the catalog partition count.
 *
 * With a non-null shard_cluster, every rank must call with the same ordered files, schema,
 * projection and soft row limit. Row groups are numbered across files within this call, and each
 * rank loads one consecutive run of them, so data stored in key order keeps contiguous keys on
 * every rank. The runs are balanced by row count. A rank with no rows appends nothing. Input
 * metadata is compared collectively before reading data. Failures abort the cluster. Without
 * shard_cluster, all row groups are loaded as before. Each partition is synchronized before
 * publication. The calling CUDA device is restored.
 */
void load_parquet_to_catalog(Catalog& catalog,
                             std::string const& table_name,
                             std::vector<std::string> const& parquet_paths,
                             std::vector<std::string> const& column_names,
                             std::size_t soft_row_limit,
                             std::span<ParquetLoadDestination const> destinations,
                             ClusterControlPlane* shard_cluster = nullptr);

}  // namespace dbcompiler
