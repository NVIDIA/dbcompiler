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

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/base.hpp>
#include <dbcompiler/table/column.hpp>

#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dbcompiler {

/**
 * @brief Source node that scans a table in the catalog with the specified columns.
 */
class TableScanNode : public PlanNode {
 public:
  /// Cache preference for one projected column.
  struct CachedColumn {
    std::string name;                  ///< Projected column name.
    BufferMask buffers = all_buffers;  ///< Buffers to keep on the device.
  };

  /**
   * @brief Constructs a table scan over the named table in the catalog.
   *
   * `cached_columns` is a performance hint. It has no effect without a cache, and failed cache
   * admissions fall back to the column's existing storage.
   *
   * @param[in] table_name     Name of the table to scan.
   * @param[in] column_names   Columns to scan.
   * @param[in] cached_columns Columns to prefer device-resident, each with the buffers to keep.
   *
   * @throw LogicError if the table name or projection is empty, projected or cached names repeat,
   *        a cached name is not projected, or a cached column has an empty buffer mask.
   */
  TableScanNode(std::string table_name,
                std::vector<std::string> column_names,
                std::vector<CachedColumn> cached_columns = {})
    : table_name_{std::move(table_name)},
      column_names_{std::move(column_names)},
      cached_columns_{std::move(cached_columns)}
  {
    DBCOMPILER_EXPECTS(!table_name_.empty(), "TableScanNode table name must not be empty");
    DBCOMPILER_EXPECTS(!column_names_.empty(), "TableScanNode projection must not be empty");
    std::unordered_set<std::string> unique_names{column_names_.begin(), column_names_.end()};
    DBCOMPILER_EXPECTS(unique_names.size() == column_names_.size(),
                       "TableScanNode must not have duplicate column names");
    std::unordered_set<std::string> unique_cached_names;
    for (CachedColumn const& cached : cached_columns_) {
      DBCOMPILER_EXPECTS(
        unique_names.count(cached.name) == 1,
        "TableScanNode cached column '" + cached.name + "' is not one of the scanned columns");
      DBCOMPILER_EXPECTS(unique_cached_names.insert(cached.name).second,
                         "TableScanNode must not cache the column '" + cached.name + "' twice");
      DBCOMPILER_EXPECTS(
        cached.buffers != 0,
        "TableScanNode cached column '" + cached.name + "' must select at least one buffer");
    }
  }

  [[nodiscard]] std::string const& table_name() const { return table_name_; }

  [[nodiscard]] std::vector<std::string> const& column_names() const { return column_names_; }

  [[nodiscard]] std::vector<CachedColumn> const& cached_columns() const { return cached_columns_; }

 private:
  std::string table_name_;
  std::vector<std::string> column_names_;
  std::vector<CachedColumn> cached_columns_;
};

}  // namespace dbcompiler
