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

#include <climits>
#include <cstddef>
#include <cstdint>

namespace dbcompiler {

/**
 * @brief Type alias used for row counts and row indices throughout the library.
 */
using SizeType = uint32_t;

/// @brief Sentinel for a derived group-by key that has no backing input column.
/// For example, GROUP BY YEAR(order_date). The indices are not needed to evaluate derived
/// fixed-width keys; generated LLVM extracts those values directly. That is why such keys use the
/// sentinel.
constexpr SizeType no_key_input_column = UINT32_MAX;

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
   * Throws `LogicError` unless `type_id` is a decimal type; only decimal types carry a scale.
   *
   * @param[in] type_id  Element type identifier; must be `DECIMAL64`.
   * @param[in] scale    Negative base-10 exponent applied to the underlying integer value.
   * @param[in] nullable Whether values of this type may be null.
   */
  DataType(TypeId type_id, int32_t scale, bool nullable = false);

  [[nodiscard]] constexpr TypeId type_id() const { return type_id_; }

  [[nodiscard]] constexpr bool nullable() const { return nullable_; }

  [[nodiscard]] constexpr int32_t scale() const { return scale_; }

  /**
   * @brief Returns the same logical type with the requested nullability.
   *
   * The type identifier and decimal scale are preserved.
   */
  [[nodiscard]] constexpr DataType with_nullability(bool nullable) const
  {
    DataType result  = *this;
    result.nullable_ = nullable;
    return result;
  }

  /**
   * @brief Returns whether values of this type have no variable-length payload.
   */
  [[nodiscard]] constexpr bool is_fixed_width() const
  {
    switch (type_id_) {
      case BOOL:
      case INT32:
      case INT64:
      case FLOAT32:
      case FLOAT64:
      case DATE:
      case DECIMAL64: return true;
      case STRING: return false;
    }
    return false;
  }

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
[[nodiscard]] std::size_t fixed_element_size(DataType::TypeId type_id);

/// @brief Sentinel value written into the fixed-width data slot of a BOOL NULL row.
constexpr uint8_t bool_null_sentinel = 0xFF;

/// @brief Sentinel value written into the fixed-width data slot of an INT32 NULL row.
constexpr int32_t int32_null_sentinel = INT32_MIN;

/// @brief Sentinel value written into the fixed-width data slot of an INT64 NULL row.
constexpr int64_t int64_null_sentinel = INT64_MIN;

/// @brief Sentinel value (quiet NaN) for FLOAT32 NULL rows.
constexpr float float32_null_sentinel = __builtin_nanf("");

/// @brief Sentinel value (quiet NaN) for FLOAT64 NULL rows.
constexpr double float64_null_sentinel = __builtin_nan("");

/// @brief Sentinel value for DATE NULL rows. DATE is stored as int32 days-since-epoch.
constexpr int32_t date_null_sentinel = INT32_MIN;

/// @brief Sentinel value for DECIMAL64 NULL rows. DECIMAL64 is stored as int64 with a scale.
constexpr int64_t decimal64_null_sentinel = INT64_MIN;

}  // namespace dbcompiler
