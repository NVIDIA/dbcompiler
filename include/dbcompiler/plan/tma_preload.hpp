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

#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/types.hpp>

#include <string>
#include <vector>

namespace dbcompiler {

/// Default staged rows per tile.
inline constexpr SizeType default_preload_tile_rows = 1024;

/// Required tile-row alignment.
inline constexpr SizeType preload_tile_row_alignment = 128;

/**
 * @brief Configures input columns one consumer stages into shared memory.
 *
 * `columns` are positions in the consumer's input schema. An empty set disables staging.
 */
struct TmaPreloadConfig {
  std::vector<SizeType> columns;
  /// Must be a positive multiple of `preload_tile_row_alignment`.
  SizeType tile_rows = default_preload_tile_rows;
};

[[nodiscard]] inline bool is_valid_preload_tile_rows(SizeType tile_rows)
{ return tile_rows > 0 && tile_rows % preload_tile_row_alignment == 0; }

/// Returns why a column cannot be staged, or an empty string.
[[nodiscard]] std::string unstageable_reason(ColumnDescriptor const& descriptor);

}  // namespace dbcompiler
