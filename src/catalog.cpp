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
#include <dbcompiler/primitive/global_dictionary.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <algorithm>
#include <limits>
#include <map>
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
  for (CatalogColumnSchema& column : schema) {
    column.dict_is_global = false;
  }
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
  for (CatalogColumnSchema& column : schema) {
    column.dict_is_global = false;
  }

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
  // A new partition may use different dictionary IDs. Existing physical dictionaries stay valid.
  for (CatalogColumnSchema& column : entry_it->second.schema) {
    column.dict_is_global = false;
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

void Catalog::maintain_dictionaries(std::vector<ParquetLoadDestination> const& devices,
                                    SizeType max_cardinality)
{
  DBCOMPILER_EXPECTS(max_cardinality > 0, "Maintenance cardinality limit must be positive");
  for (auto& [table_name, entry] : tables_) {
    if (entry.file_metadata || entry.partitions.empty()) { continue; }
    for (SizeType column_idx = 0; column_idx < entry.schema.size(); ++column_idx) {
      CatalogColumnSchema const& column = entry.schema[column_idx];
      if (column.type != DataType{DataType::STRING} || !column.encoding.has_pos_list ||
          column.dict_is_global) {
        continue;
      }
      if (!column.encoding.value_spec->is_plain() ||
          (column.encoding.pos_list_spec->kind() != CodecKind::plain &&
           column.encoding.pos_list_spec->kind() != CodecKind::for_bitpack)) {
        continue;
      }
      try_globalize_dictionary(entry, column_idx, devices, max_cardinality);
    }
  }
}

void Catalog::try_globalize_dictionary(Entry& entry,
                                       SizeType column_idx,
                                       std::vector<ParquetLoadDestination> const& devices,
                                       SizeType max_cardinality)
{
  DBCOMPILER_EXPECTS(!devices.empty(), "Dictionary maintenance needs an execution GPU");
  auto destination = [&](SizeType partition_idx) -> ParquetLoadDestination const& {
    auto const device = entry.placements[partition_idx].device;
    if (!device) { return devices.front(); }
    auto found = std::find_if(devices.begin(), devices.end(), [&](auto const& context) {
      return context.device == *device;
    });
    DBCOMPILER_EXPECTS(found != devices.end(), "Partition GPU is not enabled for maintenance");
    return *found;
  };
  std::vector<std::vector<std::string>> local_values;
  std::map<std::string, SizeType> unique_values;
  for (SizeType partition_idx = 0; partition_idx < entry.partitions.size(); ++partition_idx) {
    auto const& context = destination(partition_idx);
    CUDADeviceGuard const guard{context.device};
    Column const& source = *entry.partitions[partition_idx]->column(column_idx);
    if (source.data_size() / sizeof(uint64_t) > max_cardinality) { return; }
    local_values.push_back(read_string_dictionary(source, context.stream, context.scratch_mr));
    for (std::string const& value : local_values.back()) {
      unique_values.emplace(value, 0);
      if (unique_values.size() > max_cardinality ||
          unique_values.size() > std::numeric_limits<int32_t>::max()) {
        return;
      }
    }
  }
  std::vector<std::string> values;
  for (auto& [value, code] : unique_values) {
    code = values.size();
    values.push_back(value);
  }
  // Build the physical dictionary once. Each partition receives its own copy.
  auto const& dictionary_context = destination(0);
  CUDADeviceGuard const dictionary_guard{dictionary_context.device};
  auto dictionary =
    make_string_dictionary(values, dictionary_context.stream, dictionary_context.scratch_mr);
  std::vector<std::unique_ptr<Column>> replacements;
  for (SizeType partition_idx = 0; partition_idx < entry.partitions.size(); ++partition_idx) {
    auto const& context = destination(partition_idx);
    CUDADeviceGuard const guard{context.device};
    Column const& source = *entry.partitions[partition_idx]->column(column_idx);
    std::vector<SizeType> mapping;
    for (std::string const& value : local_values[partition_idx]) {
      mapping.push_back(unique_values.at(value));
    }
    auto rewritten =
      remap_string_dictionary(source, *dictionary, mapping, context.stream, context.scratch_mr);
    ColumnContents contents = rewritten->release();
    if (contents.data.slot(0).buffer.memory_resource() != source.data_memory_resource()) {
      contents.data = contents.data.copy(context.stream, source.data_memory_resource());
    }
    rmm::device_async_resource_ref const varlen_mr =
      source.varlen_size() ? source.varlen_memory_resource() : source.data_memory_resource();
    if (!contents.varlen.empty() && contents.varlen.memory_resource() != varlen_mr) {
      contents.varlen = contents.varlen.copy(context.stream, varlen_mr);
    }
    if (contents.pos_list->memory_resource() != source.pos_list()->memory_resource()) {
      contents.pos_list =
        contents.pos_list->copy(context.stream, source.pos_list()->memory_resource());
    }
    context.stream.synchronize();
    replacements.push_back(std::make_unique<Column>(std::move(contents)));
  }
  // All allocations and remapping complete before publishing the new dictionaries.
  for (SizeType partition_idx = 0; partition_idx < entry.partitions.size(); ++partition_idx) {
    auto const& context = destination(partition_idx);
    CUDADeviceGuard const guard{context.device};
    // Tables were appended as mutable allocations and are exposed as const to query readers.
    Table* partition = const_cast<Table*>(entry.partitions[partition_idx].get());
    // Preserve the codes allocation when it is exclusively owned and large enough. The new
    // dictionary can change FOR parameters, so overwrite also updates the encoding metadata.
    auto const& original_codes  = partition->column(column_idx)->pos_list();
    auto const& rewritten_codes = replacements[partition_idx]->pos_list();
    if (original_codes.use_count() == 1 && original_codes->owns() &&
        original_codes->byte_size() >= rewritten_codes->byte_size()) {
      original_codes->overwrite(*rewritten_codes, context.stream);
      replacements[partition_idx]->reindex(original_codes);
    }
    auto columns        = partition->release();
    columns[column_idx] = std::move(replacements[partition_idx]);
    *partition          = Table{partition->num_rows(), std::move(columns)};
  }
  entry.schema[column_idx].dict_is_global = true;
}

bool Catalog::has_table(std::string const& table_name) const
{ return tables_.contains(table_name); }

}  // namespace dbcompiler
