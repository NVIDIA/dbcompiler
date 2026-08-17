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

#include "helper.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dbcompiler::queries {

/**
 * @brief One column's ingest encoding: the `CatalogColumnSchema` fields a caller chooses.
 *
 * The name and type come from the TPC-H schema, so this is the rest of it. Dictionary encoding is
 * `has_pos_list` with whatever `pos_list_spec` the codes should carry, which is why "dictionary"
 * and "dictionary with FOR-bitpacked codes" are not two different things to name.
 */
struct ColumnEncoding {
  std::shared_ptr<CodecSpec const> value_spec    = plain_spec();
  bool has_pos_list                              = false;
  std::shared_ptr<CodecSpec const> pos_list_spec = plain_spec();
};

/// Device/default encoding with an optional host-resident override.
struct ColumnEncodingPolicy {
  ColumnEncoding device;
  /// Unset means to use `device`.
  std::optional<ColumnEncoding> host = std::nullopt;
};

/**
 * @brief Resolves a policy before registration. Only host input selects the override; device and
 * eager-loaded file input use the device encoding.
 */
[[nodiscard]] ColumnEncoding resolve_column_encoding(ColumnEncodingPolicy const& policy,
                                                     InputLocation input_location);

/**
 * @brief Registers a TPC-H table on `catalog` with the dbcompiler types prescribed by the TPC-H
 * spec, then loads the listed parquet files into it.
 *
 * The helper owns the table-name -> column-name -> DataType mapping for every TPC-H table. The
 * `column_names` projection picks the subset of columns to register; only those columns are read
 * out of the parquet files. The parquet projection list is taken from `column_names` verbatim, so
 * the parquet schemas must use the canonical TPC-H names. Every TPC-H column is declared
 * non-nullable.
 *
 * @param[in,out] catalog          Catalog to register/load into; must outlive the call.
 * @param[in]     table_name       Canonical TPC-H table name.
 * @param[in]     column_names     Canonical TPC-H column names to project.
 * @param[in]     parquet_paths    Parquet files to load, in order.
 * @param[in]     encodings        Per-column encoding intent applied by the loader while
 *                                 ingesting (see `CatalogColumnSchema`), one entry per name in
 *                                 `column_names`.
 * @param[in]     soft_row_limit   Soft upper bound on rows per emitted partition.
 * @param[in]     identifier_type  Width to use for identifier columns (l_orderkey, l_partkey,
 *                                 l_suppkey). Must be `DataType::INT32` or `DataType::INT64`.
 *                                 Non-identifier integer columns (e.g. l_linenumber) are always
 *                                 INT32 regardless.
 * @param[in]     stream           CUDA stream used for device operations.
 * @param[in]     scratch_mr       Device memory resource for transient load work (cudf read, casts,
 *                                 compression scratch).
 * @param[in]     storage_mr       Memory resource for the persistent partition buffers. Pass the
 *                                 same resource as `scratch_mr` to keep the table on the device;
 *                                 pass a host resource to stage the loaded table in host memory.
 *
 * @throw LogicError if `catalog` is null, `table_name` is not a supported TPC-H table, any name
 *        in `column_names` is not part of that table's schema, `encodings` does not have one
 *        entry per column name, or `identifier_type` is not INT32 or INT64.
 */
void register_and_load_tpch(Catalog* catalog,
                            std::string const& table_name,
                            std::vector<std::string> const& column_names,
                            std::vector<std::string> const& parquet_paths,
                            std::vector<ColumnEncoding> const& encodings,
                            std::size_t soft_row_limit,
                            DataType::TypeId identifier_type,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref scratch_mr,
                            rmm::device_async_resource_ref storage_mr);

/**
 * @brief Registers a TPC-H table, dispatching on `input_location`: file-backed over
 * NVCOMP-parquet files, or loaded into catalog partitions with dense columns
 * (`register_and_load_tpch`).
 *
 * `soft_row_limit`, `stream`, and the memory resources only apply to the loading path. Queries
 * that apply an encoding intent keep calling `register_and_load_tpch` directly.
 */
void register_tpch_table(Catalog* catalog,
                         std::string const& table_name,
                         std::vector<std::string> const& column_names,
                         std::vector<std::string> const& parquet_paths,
                         InputLocation input_location,
                         std::size_t soft_row_limit,
                         DataType::TypeId identifier_type,
                         rmm::cuda_stream_view stream,
                         rmm::device_async_resource_ref scratch_mr,
                         rmm::device_async_resource_ref storage_mr);

/**
 * @brief Creates the scan source for a registered TPC-H table: a `ParquetScanOperator` when the
 * table is file-backed, a `TableScanOperator` over the loaded partitions otherwise.
 *
 * Both scans emit one chunk per storage unit -- a catalog partition or a parquet row group -- so
 * the scan granularity is fixed by how the table was loaded or written, not chosen here.
 * `staging` (`MemoryResources::staging`) may be empty for in-memory tables; a file-backed table
 * with an empty `staging` throws LogicError. The catalog must outlive the returned operator.
 */
[[nodiscard]] std::unique_ptr<Operator> make_tpch_scan(
  Catalog const* catalog,
  std::string const& table_name,
  std::vector<SizeType> projection,
  std::optional<rmm::host_device_async_resource_ref> const& staging);

}  // namespace dbcompiler::queries
