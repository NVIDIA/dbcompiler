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

// Host-side codec interface for opeartors. Operators call these hooks, dispatched on the column's
// `Compression` scheme, instead of any compression-specific code, so they stay codec agnostic. The
// operator kernel is codec-independent (it stages `bit_width` bits per value and never decodes);
// a codec's decode lives in its NVRTC/LLVM fragment helpers (e.g.
// `compression/for_bitpack_device.cuh`). Adding a codec means implementing its branch here in
// codec_host.cpp and its decode helpers in the device header.

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <cstddef>
#include <optional>

namespace dbcompiler {

/**
 * @brief Assembles whole-column compression metadata from the host-cached codec header.
 *
 * Dispatched on `compression`: FOR-bitpack takes `(min, bit_width)` straight from the cached
 * `CodecHeader` (no device read); an uncompressed column reports `{0, 8 * elem_size}` and ignores
 * the header. The blob is payload only, so the header must be present for a compressed column.
 *
 * @param[in] compression   Compression scheme used by the column.
 * @param[in] cached_header Host-side codec header cached on the column's data buffer.
 * @param[in] elem_size     Size of one logical column element, in bytes.
 *
 * @return Compression metadata for the whole column.
 */
CompressionMetadata codec_column_metadata(Compression compression,
                                          std::optional<CodecHeader> const& cached_header,
                                          std::size_t elem_size);

}  // namespace dbcompiler
