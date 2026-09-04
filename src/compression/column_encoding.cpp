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

#include <dbcompiler/compression/column_encoding.hpp>
#include <dbcompiler/error.hpp>

#include <algorithm>
#include <string>
#include <string_view>

namespace dbcompiler {

bool ColumnEncoding::is_encoded() const
{ return has_pos_list || !value_spec->is_plain() || !pos_list_spec->is_plain(); }

AccessClass ColumnEncoding::codec_access_class() const
{
  if (!has_pos_list) { return value_spec->access_class(); }
  return std::max(pos_list_spec->access_class(), value_spec->access_class());
}

bool ColumnEncoding::satisfies(MaterializationTarget target) const
{
  bool const layout_satisfied = (target.row_layout == RowLayout::positioned) == has_pos_list;
  return codec_access_class() <= target.codec_access && layout_satisfied;
}

std::string ColumnEncoding::describe() const
{
  std::string description = value_spec->serialize() + " values";
  if (has_pos_list) { description += " behind " + pos_list_spec->serialize() + " codes"; }
  return description;
}

bool operator==(ColumnEncoding const& lhs, ColumnEncoding const& rhs)
{
  // Canonical serialization is the identity of a codec tree: independently built trees of one shape
  // serialize the same way, and no two shapes serialize alike.
  return lhs.has_pos_list == rhs.has_pos_list &&
         lhs.value_spec->serialize() == rhs.value_spec->serialize() &&
         lhs.pos_list_spec->serialize() == rhs.pos_list_spec->serialize();
}

void validate_column_encoding(ColumnEncoding const& encoding, std::string_view context)
{
  std::string const suffix = " (" + std::string{context} + ")";
  DBCOMPILER_EXPECTS(encoding.value_spec != nullptr && encoding.pos_list_spec != nullptr,
                     "a column encoding must name both a value and a position-list codec" + suffix);
  DBCOMPILER_EXPECTS(
    encoding.has_pos_list || encoding.pos_list_spec->is_plain(),
    "position-list encoding declared on a column that has no position list" + suffix);
  DBCOMPILER_EXPECTS(!encoding.has_pos_list || encoding.pos_list_spec->num_nodes() == 1,
                     "a position list must use a single-node encoding" + suffix,
                     NotImplementedError);
}

}  // namespace dbcompiler
