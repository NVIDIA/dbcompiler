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

#include <cstddef>
#include <cstdint>

namespace dbcompiler {

/**
 * @brief Type alias used for row counts and row indices throughout the library.
 */
using SizeType = uint32_t;

/**
 * @brief Describes a column's element type and whether it is nullable.
 */
class DataType {
 public:
  enum TypeId {
    BOOL,
    INT32,
    INT64,
    FLOAT32,
    FLOAT64,
    DATE,
    DECIMAL64,
    STRING,
  };

  /**
   * @brief Construct a non-decimal data type.
   *
   * @param[in] type_id  Element type identifier.
   * @param[in] nullable Whether values of this type may be null
   */
  constexpr explicit DataType(TypeId type_id, bool nullable = false)
    : type_id_(type_id), nullable_(nullable)
  {
  }

  /**
   * @brief Construct a decimal data type.
   *
   * Scale follows the standard database convention: represented value equals the underlying
   * integer value multiplied by 10^-scale. For example, 123456 with scale 2 represents
   * 1234.56, and the same value with scale -2 represents 12345600.
   *
   * Throws `LogicError` unless @p type_id is a decimal type; only decimal types carry a scale.
   *
   * @param[in] type_id  Element type identifier; must be `DECIMAL64`.
   * @param[in] scale    Negative base-10 exponent applied to the underlying integer value.
   * @param[in] nullable Whether values of this type may be null.
   */
  DataType(TypeId type_id, int32_t scale, bool nullable = false);

  [[nodiscard]] constexpr TypeId type_id() const { return type_id_; }

  [[nodiscard]] constexpr bool nullable() const { return nullable_; }

  [[nodiscard]] constexpr int32_t scale() const { return scale_; }

  constexpr bool operator==(DataType const& other) const
  {
    return type_id_ == other.type_id_ && nullable_ == other.nullable_ &&
           (type_id_ != DECIMAL64 || scale_ == other.scale_);
  }

  constexpr bool operator!=(DataType const& other) const { return !(*this == other); }

 private:
  TypeId type_id_;
  bool nullable_ = false;
  int32_t scale_ = 0;
};

/**
 * @brief Returns the per-row byte size of a column element for the given data type.
 */
[[nodiscard]] std::size_t fixed_element_size(DataType type);

}  // namespace dbcompiler
