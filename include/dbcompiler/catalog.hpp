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

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/column_encoding.hpp>
#include <dbcompiler/io/nvcomp_parquet.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace dbcompiler {

struct ParquetLoadDestination;

/**
 * @brief Schema entry: a column name, its data type, and how its data is encoded.
 *
 * The encoding is declared before any data exists: the parquet loader applies it while ingesting,
 * `append_partition` refuses partitions in a different shape, and plan lowering passes it on as the
 * column's `ColumnDescriptor`.
 */
struct CatalogColumnSchema {
  std::string name;
  DataType type;
  ColumnEncoding encoding;
  /// Set by maintenance when all partition dictionaries in this catalog use the same IDs. Each
  /// process maintains its own catalog, so ranks of a cluster can assign different IDs.
  bool dict_is_global = false;
};

/**
 * @brief Memory usage attributed to one in-memory catalog column.
 *
 * Value bytes include every payload slot in the value codec tree. Position-list bytes likewise
 * include every slot in the position-list codec tree. The counts include decoder-required padding
 * but not allocator rounding.
 */
struct CatalogColumnStorageStats {
  std::string name;
  std::uint64_t value_bytes         = 0;
  std::uint64_t varlen_bytes        = 0;
  std::uint64_t position_list_bytes = 0;
  std::uint64_t validity_bytes      = 0;

  /// @brief Returns all payload bytes attributed to this column.
  [[nodiscard]] std::uint64_t total_bytes() const
  { return value_bytes + varlen_bytes + position_list_bytes + validity_bytes; }
};

/**
 * @brief Retained payload statistics for one in-memory catalog table.
 *
 * A buffer shared by multiple columns is attributed to every column that references it. Loaded
 * input columns do not share buffers, so summing `columns[i].total_bytes()` gives their retained
 * table size.
 */
struct CatalogTableStorageStats {
  std::uint64_t num_rows       = 0;
  std::uint64_t num_partitions = 0;
  std::vector<CatalogColumnStorageStats> columns;
};

/// Physical storage needed by an input partition. Mixed host/device buffers are allowed when
/// the execution GPU is near the host home. Unknown host placement is rejected by NUMA-local scans.
struct CatalogPartitionPlacement {
  std::optional<CpuNumaNodeId> host_node;
  std::optional<GPUDeviceId> device;
  bool has_unknown_host = false;
};

/**
 * @brief Registry of input tables.
 *
 * A table is backed either by memory or by files. In-memory tables are declared up front with
 * `register_table(table_name, schema)` and populated by appending one or more partitions
 * (device- or host-resident `Table` instances) via `append_partition(table_name, partition)`.
 * Every appended partition is validated against the registered schema.
 *
 * File-backed tables are declared with `register_file_table(table_name, schema, file_paths)`,
 * which parses and validates the NVCOMP-parquet footers once at registration; the data stays on
 * disk and is read during query execution by `ParquetScanOperator`. File-backed tables have no
 * partitions.
 *
 * The catalog itself is not thread-safe for concurrent mutation at the moment.
 */
class Catalog {
 public:
  Catalog() = default;

  /// Globalizes supported local string dictionaries within the cardinality limit.
  /// Unsupported and over-limit columns stay unchanged. Errors propagate; columns already
  /// converted remain global.
  void maintain_dictionaries(std::vector<ParquetLoadDestination> const& devices,
                             SizeType max_cardinality = 65536);

  Catalog(Catalog const&)            = delete;
  Catalog& operator=(Catalog const&) = delete;
  Catalog(Catalog&&)                 = default;
  Catalog& operator=(Catalog&&)      = default;

  /**
   * @brief Declares a table under the given table name with the given schema.
   *
   * Creates the entry with zero partitions.
   *
   * @param[in] table_name Table name.
   * @param[in] schema One `CatalogColumnSchema` per column.
   *
   * @throw LogicError if `table_name` is already registered, `schema` is empty, any column
   *        name is empty, or column names are duplicated.
   */
  void register_table(std::string table_name, std::vector<CatalogColumnSchema> schema);

  /**
   * @brief Declares a file-backed table under the given table name.
   *
   * Parses the footer of every listed NVCOMP-parquet file once and validates each projected
   * column against the schema (see `io::read_file_table_metadata`). `schema[i].name` is used as
   * the parquet column name to project, so the files must use the catalog's column names. The
   * table data stays on disk; no partitions can be appended.
   *
   * @param[in] table_name Table name.
   * @param[in] schema     One `CatalogColumnSchema` per projected column.
   * @param[in] file_paths NVCOMP-parquet files backing the table, in row-group order.
   *
   * @throw LogicError if `table_name` is already registered, the schema is invalid (see
   *        `register_table`), `file_paths` is empty, or a file fails footer validation.
   * @throw NotImplementedError if any column declares an encoding (the streaming scan emits dense
   *        columns only) or a file feature is unsupported.
   */
  void register_file_table(std::string table_name,
                           std::vector<CatalogColumnSchema> schema,
                           std::vector<std::string> file_paths);

  /**
   * @brief Removes a registered table and releases the storage it owns.
   *
   * References returned by this catalog and non-owning table views over the table become invalid.
   * The caller must ensure they and asynchronous work over the table are no longer in use. A query
   * compiled against a removed schema must be recompiled before it executes against a changed
   * replacement schema.
   *
   * @param[in] table_name Table name.
   *
   * @throw LogicError if `table_name` is not registered.
   */
  void unregister_table(std::string const& table_name);

  /**
   * @brief Appends an in-memory partition under the given table name.
   *
   * The partition's column count, and every column's `DataType` and `ColumnEncoding`, must match
   * the registered schema, which is what queries over this table are compiled against.
   *
   * @param[in] table_name Table name.
   * @param[in] partition Device-, host-, or mixed-resident partition to append.
   *
   * @throw LogicError if `table_name` is not registered or is file-backed, `partition` is null,
   *        `partition` has zero rows, or the schema check fails.
   */
  void append_partition(std::string const& table_name, std::unique_ptr<Table> partition);

  /**
   * @brief Returns the registered schema for `table_name`.
   *
   * @throw LogicError if `table_name` is not registered.
   */
  [[nodiscard]] std::vector<CatalogColumnSchema> const& get_schema(
    std::string const& table_name) const;

  /**
   * @brief Returns the vector of partitions registered under `table_name`.
   *
   * The returned vector may be empty if no partitions have been appended. The reference is
   * valid for the lifetime of the Catalog.
   *
   * @throw LogicError if `table_name` is not registered or is file-backed.
   */
  [[nodiscard]] std::vector<std::unique_ptr<Table const>> const& get_partitions(
    std::string const& table_name) const;

  /// Placement recorded when each in-memory partition was appended, in partition order.
  [[nodiscard]] std::vector<CatalogPartitionPlacement> const& get_partition_placements(
    std::string const& table_name) const;

  /**
   * @brief Returns the total number of rows in a table.
   *
   * The count includes every currently registered partition or every backing file. An empty
   * registered table has zero rows.
   *
   * @throw LogicError if `table_name` is not registered, stored file metadata contains a negative
   *        row count, or the total row count exceeds `uint64_t`.
   */
  [[nodiscard]] std::uint64_t num_rows(std::string const& table_name) const;

  /**
   * @brief Returns the memory usage of an in-memory table and each of its columns.
   *
   * The result includes all currently registered partitions. An empty registered table reports
   * zero rows and bytes while still returning one column entry per schema field.
   *
   * @throw LogicError if `table_name` is not registered, is file-backed, or a counter overflows
   *        `uint64_t`.
   */
  [[nodiscard]] CatalogTableStorageStats storage_stats(std::string const& table_name) const;

  /**
   * @brief Returns whether the table registered under `table_name` is file-backed.
   *
   * @throw LogicError if `table_name` is not registered.
   */
  [[nodiscard]] bool is_file_backed(std::string const& table_name) const;

  /**
   * @brief Returns the parsed footer metadata of the file-backed table `table_name`.
   *
   * The reference is valid for the lifetime of the Catalog.
   *
   * @throw LogicError if `table_name` is not registered or is not file-backed.
   */
  [[nodiscard]] io::FileTableMetadata const& get_file_metadata(std::string const& table_name) const;

  /**
   * @brief Returns whether the catalog has a table registered under `table_name`.
   *
   * Returns true regardless of partition count.
   */
  [[nodiscard]] bool has_table(std::string const& table_name) const;

 private:
  struct Entry {
    std::vector<CatalogColumnSchema> schema;
    /// Only present for in-memory tables.
    std::vector<std::unique_ptr<Table const>> partitions;
    /// Only present for file-backed tables.
    std::optional<io::FileTableMetadata> file_metadata;
    std::vector<CatalogPartitionPlacement> placements;
  };
  // Called for supported local dictionary columns. Over-limit columns remain unchanged.
  void try_globalize_dictionary(Entry& entry,
                                SizeType column_idx,
                                std::vector<ParquetLoadDestination> const& devices,
                                SizeType max_cardinality);
  std::unordered_map<std::string, Entry> tables_;
};

}  // namespace dbcompiler
