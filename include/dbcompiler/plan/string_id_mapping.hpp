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
#include <dbcompiler/types.hpp>

#include <memory>
#include <string>
#include <vector>
namespace dbcompiler {
struct StringIdMappingColumn {
  SizeType column_idx;
  std::string table_name;
  std::string column_name;
};
/// Explicit conversion between globally encoded strings and ordinary INT32 dictionary indices.
/// String-to-ID conversion requires a scan followed only by filters or index projections that
/// preserve dictionary positions. ID-to-string conversion restores dictionary strings with plain
/// positions from INT32. IDs are valid only for the named catalog dictionary. They are not a public
/// ordering contract.
class StringIdMappingNode : public PlanNode {
 public:
  StringIdMappingNode(std::shared_ptr<PlanNode const> input,
                      std::vector<StringIdMappingColumn> columns,
                      bool to_string)
    : input_{std::move(input)}, columns_{std::move(columns)}, to_string_{to_string}
  {
    DBCOMPILER_EXPECTS(input_ != nullptr && !columns_.empty(),
                       "Dictionary conversion needs input and columns");
  }
  PlanNode const& input() const { return *input_; }
  std::vector<StringIdMappingColumn> const& columns() const { return columns_; }
  bool to_string() const { return to_string_; }

 private:
  std::shared_ptr<PlanNode const> input_;
  std::vector<StringIdMappingColumn> columns_;
  bool to_string_;
};
}  // namespace dbcompiler
