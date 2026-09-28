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

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/compression/column_encoding.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>

#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

// Shared schema validation for register_table and register_file_table.
void validate_schema(std::vector<CatalogColumnSchema> const& schema)
{
  DBCOMPILER_EXPECTS(!schema.empty(), "Catalog::register_table: schema must be non-empty");

  std::unordered_set<std::string> seen_names;
  seen_names.reserve(schema.size());
  for (auto const& col : schema) {
    DBCOMPILER_EXPECTS(!col.name.empty(),
                       "Catalog::register_table: column names must be non-empty");
    auto const [_, inserted] = seen_names.insert(col.name);
    DBCOMPILER_EXPECTS(inserted, "Catalog::register_table: duplicate column name");
    validate_column_encoding(col.encoding, "Catalog::register_table, column '" + col.name + "'");
  }
}

void add_bytes(std::uint64_t& total, std::size_t bytes)
{
  DBCOMPILER_EXPECTS(bytes <= std::numeric_limits<std::uint64_t>::max() - total,
                     "Catalog::storage_stats: byte count overflows uint64_t");
  total += static_cast<std::uint64_t>(bytes);
}

}  // namespace

void Catalog::register_table(std::string table_name, std::vector<CatalogColumnSchema> schema)
{
  validate_schema(schema);
  auto const [_, inserted] =
    tables_.emplace(std::move(table_name), Entry{std::move(schema), {}, std::nullopt, {}});
  DBCOMPILER_EXPECTS(inserted, "Catalog::register_table: table name already registered");
}

void Catalog::register_file_table(std::string table_name,
                                  std::vector<CatalogColumnSchema> schema,
                                  std::vector<std::string> file_paths)
{
#ifndef DBCOMPILER_ENABLE_PARQUET
  throw NotImplementedError{
    "Catalog::register_file_table: this build does not include the NVCOMP-parquet streaming "
    "scan; reconfigure with -DDBCOMPILER_ENABLE_PARQUET=ON"};
#else
  validate_schema(schema);

  std::vector<std::string> column_names;
  std::vector<DataType> column_types;
  column_names.reserve(schema.size());
  column_types.reserve(schema.size());
  for (auto const& col : schema) {
    DBCOMPILER_EXPECTS(!col.encoding.is_encoded(),
                       "Catalog::register_file_table: file-backed columns must be unencoded; the "
                       "streaming scan emits dense columns only",
                       NotImplementedError);
    column_names.push_back(col.name);
    column_types.push_back(col.type);
  }

  io::FileTableMetadata metadata =
    io::read_file_table_metadata(std::move(file_paths), column_names, column_types);

  auto const [_, inserted] =
    tables_.emplace(std::move(table_name), Entry{std::move(schema), {}, std::move(metadata), {}});
  DBCOMPILER_EXPECTS(inserted, "Catalog::register_file_table: table name already registered");
#endif
}

void Catalog::unregister_table(std::string const& table_name)
{
  std::size_t const num_erased = tables_.erase(table_name);
  DBCOMPILER_EXPECTS(num_erased == 1, "Catalog::unregister_table: table name is not registered");
}

void Catalog::append_partition(std::string const& table_name, std::unique_ptr<Table> partition)
{
  auto entry_it = tables_.find(table_name);
  DBCOMPILER_EXPECTS(entry_it != tables_.end(),
                     "Catalog::append_partition: table name is not registered");
  DBCOMPILER_EXPECTS(!entry_it->second.file_metadata.has_value(),
                     "Catalog::append_partition: cannot append partitions to a file-backed table");
  DBCOMPILER_EXPECTS(partition != nullptr, "Catalog::append_partition: partition must not be null");
  DBCOMPILER_EXPECTS(partition->num_rows() > 0,
                     "Catalog::append_partition: partition must have a positive row count");

  auto const& schema = entry_it->second.schema;
  DBCOMPILER_EXPECTS(
    static_cast<std::size_t>(partition->num_columns()) == schema.size(),
    "Catalog::append_partition: partition column count does not match registered schema");
  // Queries are compiled against the registered encoding, so a partition in a different shape would
  // only surface later as generated code reading its buffers the wrong way.
  std::vector<ColumnDescriptor> const descriptors = partition->column_descriptors();
  for (SizeType col_idx = 0; col_idx < partition->num_columns(); ++col_idx) {
    CatalogColumnSchema const& column_schema = schema[col_idx];
    ColumnDescriptor const& descriptor       = descriptors[col_idx];
    DBCOMPILER_EXPECTS(descriptor.type == column_schema.type,
                       "Catalog::append_partition: partition column type does not match "
                       "registered schema, in table '" +
                         table_name + "' column '" + column_schema.name + "'");
    DBCOMPILER_EXPECTS(
      descriptor.encoding() == column_schema.encoding,
      "Catalog::append_partition: partition column holds " + descriptor.encoding().describe() +
        " where the registered schema declares " + column_schema.encoding.describe() +
        ", in table '" + table_name + "' column '" + column_schema.name + "'");
  }

  CatalogPartitionPlacement placement;
  auto const record = [&](MemoryLocation location) {
    if (location.kind() == MemoryLocation::Kind::host) {
      auto const node = location.numa_node_id();
      if (!node.has_value()) {
        placement.has_unknown_host = true;
        return;
      }
      DBCOMPILER_EXPECTS(!placement.host_node.has_value() || placement.host_node == node,
                         "An input partition spans several CPU NUMA nodes",
                         NotImplementedError);
      placement.host_node = node;
    }
    if (auto const device = location.device_id()) {
      DBCOMPILER_EXPECTS(!placement.device.has_value() || placement.device == device,
                         "An input partition spans several GPUs",
                         NotImplementedError);
      placement.device = device;
    }
  };
  for (SizeType column_idx = 0; column_idx < partition->num_columns(); ++column_idx) {
    Column const& column = *partition->column(column_idx);
    for (EncodedSlot const& slot : column.data_sequence().slots()) {
      record(slot.buffer.location());
    }
    record(column.varlen_location());
    record(column.validity_location());
    if (column.pos_list() != nullptr) {
      for (EncodedSlot const& slot : column.pos_list()->sequence().slots()) {
        record(slot.buffer.location());
      }
    }
  }
  entry_it->second.placements.push_back(placement);
  try {
    entry_it->second.partitions.push_back(std::move(partition));
  } catch (...) {
    entry_it->second.placements.pop_back();
    throw;
  }
}

std::vector<CatalogPartitionPlacement> const& Catalog::get_partition_placements(
  std::string const& table_name) const
{
  static_cast<void>(get_partitions(table_name));
  return tables_.at(table_name).placements;
}

std::vector<CatalogColumnSchema> const& Catalog::get_schema(std::string const& table_name) const
{
  auto entry_it = tables_.find(table_name);
  DBCOMPILER_EXPECTS(entry_it != tables_.end(),
                     "Catalog::get_schema: table name is not registered");
  return entry_it->second.schema;
}

std::vector<std::unique_ptr<Table const>> const& Catalog::get_partitions(
  std::string const& table_name) const
{
  auto entry_it = tables_.find(table_name);
  DBCOMPILER_EXPECTS(entry_it != tables_.end(),
                     "Catalog::get_partitions: table name is not registered");
  DBCOMPILER_EXPECTS(!entry_it->second.file_metadata.has_value(),
                     "Catalog::get_partitions: table is file-backed and has no partitions");
  return entry_it->second.partitions;
}

std::uint64_t Catalog::num_rows(std::string const& table_name) const
{
  auto entry_it = tables_.find(table_name);
  DBCOMPILER_EXPECTS(entry_it != tables_.end(), "Catalog::num_rows: table name is not registered");

  Entry const& entry = entry_it->second;
  if (entry.file_metadata.has_value()) {
    std::int64_t const metadata_row_count = entry.file_metadata->num_rows;
    DBCOMPILER_EXPECTS(metadata_row_count >= 0,
                       "Catalog::num_rows: file metadata contains a negative row count");
    return static_cast<std::uint64_t>(metadata_row_count);
  }

  std::uint64_t row_count = 0;
  for (auto const& partition : entry.partitions) {
    std::uint64_t const partition_row_count = partition->num_rows();
    DBCOMPILER_EXPECTS(row_count <= std::numeric_limits<std::uint64_t>::max() - partition_row_count,
                       "Catalog::num_rows: total row count overflows uint64_t");
    row_count += partition_row_count;
  }
  return row_count;
}

CatalogTableStorageStats Catalog::storage_stats(std::string const& table_name) const
{
  auto entry_it = tables_.find(table_name);
  DBCOMPILER_EXPECTS(entry_it != tables_.end(),
                     "Catalog::storage_stats: table name is not registered");
  Entry const& entry = entry_it->second;
  DBCOMPILER_EXPECTS(!entry.file_metadata.has_value(),
                     "Catalog::storage_stats: file-backed tables retain no catalog payloads");

  CatalogTableStorageStats stats;
  stats.num_partitions = entry.partitions.size();
  stats.columns.reserve(entry.schema.size());
  for (CatalogColumnSchema const& schema_column : entry.schema) {
    stats.columns.push_back(CatalogColumnStorageStats{.name = schema_column.name});
  }

  for (std::unique_ptr<Table const> const& partition : entry.partitions) {
    std::uint64_t const partition_rows = partition->num_rows();
    DBCOMPILER_EXPECTS(stats.num_rows <= std::numeric_limits<std::uint64_t>::max() - partition_rows,
                       "Catalog::storage_stats: row count overflows uint64_t");
    stats.num_rows += partition_rows;

    for (SizeType column_idx = 0; column_idx < partition->num_columns(); ++column_idx) {
      Column const* column                    = partition->column(column_idx);
      CatalogColumnStorageStats& column_stats = stats.columns[column_idx];
      for (EncodedSlot const& slot : column->data_sequence().slots()) {
        add_bytes(column_stats.value_bytes, slot.buffer.size());
      }
      add_bytes(column_stats.varlen_bytes, column->varlen_size());
      if (std::shared_ptr<PositionList> const& position_list = column->pos_list()) {
        for (EncodedSlot const& slot : position_list->sequence().slots()) {
          add_bytes(column_stats.position_list_bytes, slot.buffer.size());
        }
      }
      add_bytes(column_stats.validity_bytes, column->validity_size());
    }
  }
  return stats;
}

bool Catalog::is_file_backed(std::string const& table_name) const
{
  auto entry_it = tables_.find(table_name);
  DBCOMPILER_EXPECTS(entry_it != tables_.end(),
                     "Catalog::is_file_backed: table name is not registered");
  return entry_it->second.file_metadata.has_value();
}

io::FileTableMetadata const& Catalog::get_file_metadata(std::string const& table_name) const
{
  auto entry_it = tables_.find(table_name);
  DBCOMPILER_EXPECTS(entry_it != tables_.end(),
                     "Catalog::get_file_metadata: table name is not registered");
  DBCOMPILER_EXPECTS(entry_it->second.file_metadata.has_value(),
                     "Catalog::get_file_metadata: table is not file-backed");
  return *entry_it->second.file_metadata;
}

bool Catalog::has_table(std::string const& table_name) const
{ return tables_.contains(table_name); }

}  // namespace dbcompiler
