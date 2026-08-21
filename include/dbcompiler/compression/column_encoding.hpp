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

#include <memory>
#include <string>
#include <string_view>

namespace dbcompiler {

/**
 * @brief How one column's data is laid out, apart from its element type.
 *
 * This is the shape a column is declared with in the catalog, the shape the loader produces, and
 * the shape a plan-time `ColumnDescriptor` carries, so the three cannot describe a column
 * differently. Dictionary encoding is spelled as `has_pos_list`: the value stream holds the
 * distinct values and rows reach them through a position list of codes, whose own encoding is
 * `pos_list_spec`. That composition is why there is no dictionary codec and no
 * dictionary-plus-bitpacking codec -- "dictionary with FOR-bitpacked codes" is two independent
 * fields rather than a third enumerator.
 *
 * Both specs are non-null: an unencoded stream carries the shared plain spec, so a consumer can
 * always ask a spec its shape without first asking whether there is one.
 */
struct ColumnEncoding {
  /// Encoding of the value stream; the dictionary's distinct values when `has_pos_list`.
  std::shared_ptr<CodecSpec const> value_spec = plain_spec();
  /// Rows reach their value through a position list of codes, i.e. the column is
  /// dictionary-encoded.
  bool has_pos_list = false;
  /// Encoding of the codes; meaningful only when `has_pos_list`.
  std::shared_ptr<CodecSpec const> pos_list_spec = plain_spec();

  /// @brief Returns whether the column is anything other than a dense, unencoded one.
  [[nodiscard]] bool is_encoded() const;

  /// @brief Returns the access class for reading a value at an arbitrary row.
  [[nodiscard]] AccessClass access_class() const;

  /**
   * @brief Returns a human-readable description of the shape, for error messages.
   *
   * For example `for_bitpack values` or `plain values behind for_bitpack codes`.
   */
  [[nodiscard]] std::string describe() const;
};

/// @brief Compares two encodings by codec tree shape, not by spec identity.
[[nodiscard]] bool operator==(ColumnEncoding const& lhs, ColumnEncoding const& rhs);

/**
 * @brief Throws unless the encoding is self-consistent, i.e. could describe a real column.
 *
 * An encoding for codes that do not exist is a declaration that means nothing, and reads as one
 * that was meant to, so it is rejected everywhere an encoding enters the system rather than being
 * silently ignored.
 *
 * @throw LogicError if either spec is null, or a non-plain `pos_list_spec` is declared without
 *        `has_pos_list`.
 *
 * @param[in] encoding Encoding to check.
 * @param[in] context  Prefix for the error message, naming the caller and the column.
 */
void validate_column_encoding(ColumnEncoding const& encoding, std::string_view context);

}  // namespace dbcompiler
