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
  /**
   * @brief Constructs a table scan over the named table in the catalog.
   *
   * @param[in] table_name   Name of the table to scan.
   * @param[in] column_names Columns to scan.
   *
   * @throw LogicError if `table_name` is empty, `column_names` is empty, or `column_names`
   *        contains duplicates.
   */
  TableScanNode(std::string table_name, std::vector<std::string> column_names)
    : table_name_{std::move(table_name)}, column_names_{std::move(column_names)}
  {
    DBCOMPILER_EXPECTS(!table_name_.empty(), "TableScanNode table name must not be empty");
    DBCOMPILER_EXPECTS(!column_names_.empty(), "TableScanNode projection must not be empty");
    std::unordered_set<std::string> unique_names{column_names_.begin(), column_names_.end()};
    DBCOMPILER_EXPECTS(unique_names.size() == column_names_.size(),
                       "TableScanNode must not have duplicate column names");
  }

  [[nodiscard]] std::string const& table_name() const { return table_name_; }

  [[nodiscard]] std::vector<std::string> const& column_names() const { return column_names_; }

 private:
  std::string table_name_;
  std::vector<std::string> column_names_;
};

}  // namespace dbcompiler
