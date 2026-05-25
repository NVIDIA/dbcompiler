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

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>

namespace dbcompiler {

/**
 * @brief Packs a byte-per-row validity mask into a bit-per-row bitmask on the GPU.
 *
 * The output bitmask uses LSB ordering within each 32-bit word (compatible with cudf).
 * Bit set (1) = valid, bit unset (0) = null.
 *
 * @param[in] d_validity Device pointer to byte-per-row validity mask
 * @param[in] num_rows   Number of rows
 * @param[in] stream     CUDA stream
 * @param[in] mr         Device memory resource for allocations
 * @return Device buffer containing the packed bitmask
 */
std::unique_ptr<rmm::device_buffer> pack_validity_to_bitmask(void const* d_validity,
                                                             SizeType num_rows,
                                                             rmm::cuda_stream_view stream,
                                                             rmm::device_async_resource_ref mr);

/**
 * @brief Unpacks a bit-per-row bitmask into a byte-per-row validity mask on the GPU.
 *
 * Reads a cudf-style LSB-ordered bitmask and produces a byte array where each element
 * is 1 (valid) or 0 (null).
 *
 * @param[in] d_bitmask Device pointer to the bit-per-row bitmask
 * @param[in] num_rows  Number of rows
 * @param[in] stream    CUDA stream
 * @param[in] mr        Device memory resource for allocations
 * @return Device buffer containing the byte-per-row validity mask
 */
std::unique_ptr<rmm::device_buffer> unpack_bitmask_to_validity(void const* d_bitmask,
                                                               SizeType num_rows,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr);

/**
 * @brief Counts the number of null (zero) entries in a byte-per-row validity mask on the GPU.
 *
 * @param[in] d_validity Device pointer to byte-per-row validity mask
 * @param[in] num_rows   Number of rows
 * @param[in] stream     CUDA stream
 * @return The number of null entries
 */
SizeType count_nulls(void const* d_validity, SizeType num_rows, rmm::cuda_stream_view stream);

/**
 * @brief Sets null rows in a data buffer to the type-specific sentinel value on the GPU.
 *
 * For each row where `validity[row] == 0`, the corresponding element in `d_data` is overwritten
 * with the sentinel value for the given type (e.g., INT32_MIN for INT32, quiet NaN for floats,
 * zeroed bytes for STRING).
 *
 * @param[in,out] d_data     Device pointer to the mutable data buffer
 * @param[in]     d_validity Device pointer to the byte-per-row validity mask
 * @param[in]     num_rows   Number of rows
 * @param[in]     type_id    The element type (determines sentinel value and element size)
 * @param[in]     stream     CUDA stream
 */
void fill_sentinels(void* d_data,
                    void const* d_validity,
                    SizeType num_rows,
                    DataType::TypeId type_id,
                    rmm::cuda_stream_view stream);

}  // namespace dbcompiler
