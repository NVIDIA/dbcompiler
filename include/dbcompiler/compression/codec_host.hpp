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

// Host-side codec interface for the reduce preload launch. `launch_preload` calls these hooks,
// dispatched on the column's `Compression` scheme, instead of any FOR-specific code, so it stays
// codec agnostic. The accumulate kernel is codec-independent (it stages `bit_width` bits per value
// and never decodes); a codec's decode lives in its NVRTC fragment helpers (e.g.
// `compression/for_bitpack_device.cuh`). Adding a codec means implementing its branch here in
// codec_host.cpp and its decode helpers in the device header.

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <cstddef>

namespace dbcompiler {

/**
 * @brief Reads whole-column compression metadata from the base column pointer.
 *
 * Dispatched on `compression`: FOR-bitpack reads `(min, bit_width)` from the self-describing
 * header in one device-to-host pass; an uncompressed column reports `{0, 8 * elem_size}`.
 *
 * @param[in] compression Compression scheme used by the column.
 * @param[in] column_ptr  Base device pointer for the column's storage.
 * @param[in] elem_size   Size of one logical column element, in bytes.
 * @param[in] stream      CUDA stream used for device-to-host metadata reads.
 *
 * @return Compression metadata for the whole column.
 */
CompressionMetadata codec_read_column_meta(Compression compression,
                                           void const* column_ptr,
                                           std::size_t elem_size,
                                           rmm::cuda_stream_view stream);

/**
 * @brief Returns a device pointer to a column's packed/data region.
 *
 * This is the column pointer for an uncompressed column, or past the self-describing header for a
 * packed codec. The preload kernel and fragments read from this directly, so they carry no
 * codec-specific header math.
 *
 * @param[in] compression Compression scheme used by the column.
 * @param[in] column_ptr  Base device pointer for the column's storage.
 *
 * @return Device pointer to the payload region consumed by preload kernels and fragments.
 */
void const* codec_packed_base(Compression compression, void const* column_ptr);

}  // namespace dbcompiler
