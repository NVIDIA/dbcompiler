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

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace dbcompiler {

/**
 * @brief Schema entry: a column name, its data type, and how its data is compressed/encoded.
 *
 * `compression_format` is the encoding intent recorded at `register_table` time (before any Buffer
 * exists); the parquet loader applies it on the device while ingesting. `NONE` keeps the column
 * dense; `FOR_BITPACK` encodes the whole column with a single reference and bit width; `DICT`
 * dictionary-encodes it (a dictionary plus a position list of codes); `DICT_FOR_BITPACK`
 * additionally FOR-bitpacks the codes.
 */
struct CatalogColumnSchema {
  std::string name;
  DataType type;
  Compression compression_format = Compression::NONE;
};

/**
 * @brief Registry of input tables.
 *
 * Tables are declared up front with `register_table(table_name, schema)` and populated by
 * appending one or more partitions (device-resident `Table` instances) via
 * `append_partition(table_name, partition)`. Every appended partition is validated against the
 * registered schema. Only the device-memory backing is supported currently; host-memory
 * and file-backed additions are tracked as future work.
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
   * @brief Appends a device-resident partition under the given table name.
   *
   * Validates the partition against the registered schema: `partition->num_columns()` must equal
   * the schema's column count, and each column's `DataType` must equal `schema[i].type`.
   *
   * @param[in] table_name Table name.
   * @param[in] partition Device-resident partition to append.
   *
   * @throw LogicError if `table_name` is not registered, `partition` is null, `partition` has
   *        zero rows, or the schema check fails.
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
   * @throw LogicError if `table_name` is not registered.
   */
  [[nodiscard]] std::vector<std::unique_ptr<Table const>> const& get_partitions(
    std::string const& table_name) const;

  /**
   * @brief Returns whether the catalog has a table registered under `table_name`.
   *
   * Returns true regardless of partition count.
   */
  [[nodiscard]] bool has_table(std::string const& table_name) const;

 private:
  struct Entry {
    std::vector<CatalogColumnSchema> schema;
    std::vector<std::unique_ptr<Table const>> partitions;
  };
  std::unordered_map<std::string, Entry> tables_;
};

}  // namespace dbcompiler
