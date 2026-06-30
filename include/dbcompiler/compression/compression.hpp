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

/**
 * @brief Compression scheme of a `Buffer`, or the encoding intent of a catalog column.
 *
 * `NONE` is plain, uncompressed device data. `FOR_BITPACK` is a self-describing frame-of-reference
 * bit-packing blob (see `compression/for_bitpack.hpp`). `RLE` is a self-describing run-length
 * encoding blob (see `compression/rle.hpp`): a header followed by the per-run values and the
 * per-run absolute start-row offsets (an exclusive prefix sum of the run lengths with a trailing
 * sentinel). Compression is a property of the buffer, not
 * the column; only the `data` buffer is compressible for now, so a `Buffer` only ever carries
 * `NONE`, `FOR_BITPACK`, or `RLE`.
 *
 * `DICT` and `DICT_FOR_BITPACK` are schema-level encoding intents only (see
 * `CatalogColumnSchema::compression_format`), applied by the parquet loader while ingesting: `DICT`
 * dictionary-encodes the column (a dictionary `data` buffer plus a position list of codes) and
 * `DICT_FOR_BITPACK` additionally FOR-bitpacks those codes. Neither ever appears on a `Buffer`.
 */
enum class Compression {
  NONE,
  FOR_BITPACK,
  RLE,
  DICT,
  DICT_FOR_BITPACK,
};

}  // namespace dbcompiler
