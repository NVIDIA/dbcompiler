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

#include <dbcompiler/nvrtc/table.hpp>

namespace dbcompiler {

// Device code receives a table as an interleaved pointer array with four entries per column:
// [4*col + 0] fixed-width data, [4*col + 1] varlen bytes, [4*col + 2] position list, and
// [4*col + 3] validity mask (one int8 per row). The accessors below decode that layout. Only
// built-in types are used so the header stays usable as an NVRTC include.

/**
 * @brief Returns the fixed-width data pointer for a column from an interleaved column pointer
 * array.
 */
__device__ inline void const* column_data(void const* const* columns, unsigned int col_idx)
{ return columns[4 * col_idx]; }

/**
 * @brief Returns the varlen byte pointer for a column from an interleaved column pointer array.
 */
__device__ inline char const* column_varlen(void const* const* columns, unsigned int col_idx)
{ return static_cast<char const*>(columns[4 * col_idx + 1]); }

/**
 * @brief Returns the position list pointer for a column from an interleaved column pointer array.
 *
 * Returns nullptr when rows index the column data directly.
 */
__device__ inline unsigned int const* column_pos_list(void const* const* columns,
                                                      unsigned int col_idx)
{ return static_cast<unsigned int const*>(columns[4 * col_idx + 2]); }

/**
 * @brief Returns the validity mask pointer for a column from an interleaved column pointer array.
 *
 * Returns nullptr when no validity mask is materialized.
 */
__device__ inline signed char const* column_validity(void const* const* columns,
                                                     unsigned int col_idx)
{ return static_cast<signed char const*>(columns[4 * col_idx + 3]); }

/**
 * @brief Returns the fixed-width data pointer for a column of a ColumnLayout.
 */
__device__ inline void const* column_data(ColumnLayout const* cols, unsigned int col_idx)
{ return column_data(cols->buffer_ptr, col_idx); }

/**
 * @brief Returns the varlen byte pointer for a column of a ColumnLayout.
 */
__device__ inline char const* column_varlen(ColumnLayout const* cols, unsigned int col_idx)
{ return column_varlen(cols->buffer_ptr, col_idx); }

/**
 * @brief Returns the position list pointer for a column of a ColumnLayout.
 *
 * Returns nullptr when rows index the column data directly.
 */
__device__ inline unsigned int const* column_pos_list(ColumnLayout const* cols,
                                                      unsigned int col_idx)
{ return column_pos_list(cols->buffer_ptr, col_idx); }

/**
 * @brief Returns the validity mask pointer for a column of a ColumnLayout.
 *
 * Returns nullptr when no validity mask is materialized.
 */
__device__ inline signed char const* column_validity(ColumnLayout const* cols, unsigned int col_idx)
{ return column_validity(cols->buffer_ptr, col_idx); }

/**
 * @brief Returns a mutable fixed-width data pointer for a column from an interleaved column pointer
 * array.
 */
__device__ inline void* column_data(void** columns, unsigned int col_idx)
{ return columns[4 * col_idx]; }

/**
 * @brief Returns a mutable varlen byte pointer for a column from an interleaved column pointer
 * array.
 */
__device__ inline char* column_varlen(void** columns, unsigned int col_idx)
{ return static_cast<char*>(columns[4 * col_idx + 1]); }

/**
 * @brief Returns a mutable validity mask pointer for a column from an interleaved column pointer
 * array.
 */
__device__ inline signed char* column_validity(void** columns, unsigned int col_idx)
{ return static_cast<signed char*>(columns[4 * col_idx + 3]); }

// --- TMA-preload contract helpers -------------------------------------------------------------

/// Base of column `col_idx`'s staged data buffer slice within the preloaded shared tile
__device__ inline void const* preload_column_data(ColumnLayout const* cols,
                                                  void const* shared_base,
                                                  unsigned int col_idx)
{
  return static_cast<unsigned char const*>(shared_base) +
         (cols->shared_offset[4 * col_idx] & ~column_layout_alias_flag);
}

/// Typed pointer to column `col_idx`'s staged data buffer slice
template <typename T>
__device__ inline T const* preload_column_data(ColumnLayout const* cols,
                                               void const* shared_base,
                                               unsigned int col_idx)
{ return static_cast<T const*>(preload_column_data(cols, shared_base, col_idx)); }

/// Base of column `col_idx`'s staged position-list buffer slice within the preloaded shared tile
__device__ inline void const* preload_column_pos_list(ColumnLayout const* cols,
                                                      void const* shared_base,
                                                      unsigned int col_idx)
{
  return static_cast<unsigned char const*>(shared_base) +
         (cols->shared_offset[4 * col_idx + 2] & ~column_layout_alias_flag);
}

}  // namespace dbcompiler
