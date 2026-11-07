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

#include <dbcompiler/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace dbcompiler {

/**
 * @brief Accumulates a 64-bit hash of values, for telling whether two processes built the same
 * thing.
 *
 * It uses FNV-1a, which is fast and has no dependencies. It detects accidental differences, such
 * as two ranks of a cluster compiling different plans, and is not a defense against anyone
 * constructing a collision. Values are hashed in host byte order, which every process of one
 * cluster shares.
 *
 * Only numbers, enumerations, text, data types, and containers of those can be added. A struct is
 * added field by field, because its padding bytes can differ between processes, and a pointer
 * cannot be added at all.
 */
class Fingerprint {
 public:
  void add_bytes(std::span<std::byte const> bytes)
  {
    for (std::byte const byte : bytes) {
      hash_ = (hash_ ^ static_cast<std::uint64_t>(byte)) * fnv_prime;
    }
  }

  template <typename T>
    requires(std::is_arithmetic_v<T> || std::is_enum_v<T>)
  void add(T value)
  { add_bytes(std::as_bytes(std::span{&value, 1})); }

  /// Adds the text's length before its characters, so that "ab" + "c" and "a" + "bc" differ.
  void add(std::string_view text)
  {
    add(static_cast<std::uint64_t>(text.size()));
    add_bytes(std::as_bytes(std::span{text.data(), text.size()}));
  }

  void add(DataType const& type)
  {
    add(type.type_id());
    add(type.nullable());
    add(type.scale());
  }

  template <typename T>
  void add(std::optional<T> const& value)
  {
    add(value.has_value());
    if (value.has_value()) { add(*value); }
  }

  /// Adds the element count before the elements, so that adjacent containers stay distinct.
  template <typename T>
  void add(std::vector<T> const& values)
  {
    add(static_cast<std::uint64_t>(values.size()));
    for (T const& value : values) {
      add(value);
    }
  }

  template <typename T, std::size_t size>
  void add(std::array<T, size> const& values)
  {
    for (T const& value : values) {
      add(value);
    }
  }

  [[nodiscard]] std::uint64_t value() const { return hash_; }

 private:
  static constexpr std::uint64_t fnv_offset_basis = 14695981039346656037ULL;
  static constexpr std::uint64_t fnv_prime        = 1099511628211ULL;
  std::uint64_t hash_                             = fnv_offset_basis;
};

}  // namespace dbcompiler
