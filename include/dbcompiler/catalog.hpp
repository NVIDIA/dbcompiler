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

/**
 * @brief Schema entry: a column name, its data type, and how its data is encoded.
 *
 * The encoding is the intent recorded at `register_table` time, before any buffer exists; the
 * parquet loader applies it on the device while ingesting, and it is what the column's descriptor
 * says once loaded. Dictionary encoding is spelled as `has_pos_list`: the values become the
 * distinct set and the rows reach them through a position list of codes, whose own encoding is
 * `pos_list_spec`. That composition is why there is no dictionary codec and no
 * dictionary-plus-bitpacking codec -- "dictionary with FOR-bitpacked codes" is two independent
 * fields rather than a third enumerator.
 */
struct CatalogColumnSchema {
  std::string name;
  DataType type;
  /// Encoding of the value stream; the dictionary's values when `has_pos_list`.
  std::shared_ptr<CodecSpec const> value_spec = plain_spec();
  /// Dictionary-encode the column: distinct values plus a position list of codes.
  bool has_pos_list = false;
  /// Encoding of the codes; meaningful only when `has_pos_list`.
  std::shared_ptr<CodecSpec const> pos_list_spec = plain_spec();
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
   * @brief Appends a device-resident partition under the given table name.
   *
   * Validates the partition against the registered schema: `partition->num_columns()` must equal
   * the schema's column count, and each column's `DataType` must equal `schema[i].type`.
   *
   * @param[in] table_name Table name.
   * @param[in] partition Device-resident partition to append.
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
  };
  std::unordered_map<std::string, Entry> tables_;
};

}  // namespace dbcompiler
