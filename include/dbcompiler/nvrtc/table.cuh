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

}  // namespace dbcompiler
