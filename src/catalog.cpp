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
#include <dbcompiler/error.hpp>

#include <unordered_set>
#include <utility>

namespace dbcompiler {

void Catalog::register_table(std::string table_name, std::vector<CatalogColumnSchema> schema)
{
  DBCOMPILER_EXPECTS(!schema.empty(), "Catalog::register_table: schema must be non-empty");

  std::unordered_set<std::string> seen_names;
  seen_names.reserve(schema.size());
  for (auto const& col : schema) {
    DBCOMPILER_EXPECTS(!col.name.empty(),
                       "Catalog::register_table: column names must be non-empty");
    auto const [_, inserted] = seen_names.insert(col.name);
    DBCOMPILER_EXPECTS(inserted, "Catalog::register_table: duplicate column name");
  }

  auto const [_, inserted] = tables_.emplace(std::move(table_name), Entry{std::move(schema), {}});
  DBCOMPILER_EXPECTS(inserted, "Catalog::register_table: table name already registered");
}

void Catalog::append_partition(std::string const& table_name, std::unique_ptr<Table> partition)
{
  auto entry_it = tables_.find(table_name);
  DBCOMPILER_EXPECTS(entry_it != tables_.end(),
                     "Catalog::append_partition: table name is not registered");
  DBCOMPILER_EXPECTS(partition != nullptr, "Catalog::append_partition: partition must not be null");
  DBCOMPILER_EXPECTS(partition->num_rows() > 0,
                     "Catalog::append_partition: partition must have a positive row count");

  auto const& schema = entry_it->second.schema;
  DBCOMPILER_EXPECTS(
    static_cast<std::size_t>(partition->num_columns()) == schema.size(),
    "Catalog::append_partition: partition column count does not match registered schema");
  for (SizeType col_idx = 0; col_idx < partition->num_columns(); ++col_idx) {
    DBCOMPILER_EXPECTS(partition->column(col_idx)->type() == schema[col_idx].type,
                       "Catalog::append_partition: partition column type does not match "
                       "registered schema");
  }

  entry_it->second.partitions.push_back(std::move(partition));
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
  return entry_it->second.partitions;
}

bool Catalog::has_table(std::string const& table_name) const
{ return tables_.contains(table_name); }

}  // namespace dbcompiler
