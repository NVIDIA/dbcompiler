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
 * `NONE` is plain, uncompressed device data. `FOR_BITPACK` is a frame-of-reference bit-packing
 * payload (see `compression/for_bitpack.hpp`). `RLE` is a run-length encoding payload (see
 * `compression/rle.hpp`): the per-run values followed by the per-run absolute start-row offsets (an
 * exclusive prefix sum of the run lengths with a trailing sentinel). For both compressed schemes
 * the device blob holds only the payload; the metadata (min_val/bit_width for FOR, num_runs for
 * RLE) lives on the host in the `Buffer`'s `CompressionMetadata`.
 * Compression is a property of the buffer, not the column; only the `data` buffer is compressible
 * for now, so a `Buffer` only ever carries `NONE`, `FOR_BITPACK`, or `RLE`.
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

/**
 * @brief Metadata variant for fixed-width buffers: uncompressed (`NONE`) or `FOR_BITPACK`.
 *
 * FOR_BITPACK uses both fields; an uncompressed buffer uses only `bit_width` (set to
 * `8 * elem_size`) so the TMA preload path can size its staging. Kept as the first
 * `CompressionMetadata` member so `min_val`/`bit_width` land at the offsets the device decoders and
 * LLVM mirror address.
 */
struct FixedWidthMetadata {
  long long min_val      = 0;  ///< FOR_BITPACK: whole-column reference (sign-extended into int64).
  unsigned int bit_width = 0;  ///< FOR_BITPACK / uncompressed: bits per row.
};

/// @brief Metadata variant for `RLE` buffers.
struct RleMetadata {
  unsigned int num_runs = 0;  ///< Number of runs in the payload.
};

/**
 * @brief Whole-column compression metadata, shared by host and device.
 *
 * Cached on the host next to a compressed `Buffer` and embedded per buffer in the device
 * `ColumnLayout`. A union of per-codec variants selected by the buffer's
 * `Compression`: `NONE` and `FOR_BITPACK` use `packed`, `RLE` uses `rle`.
 */
union CompressionMetadata {
  FixedWidthMetadata packed{};  ///< NONE / FOR_BITPACK.
  RleMetadata rle;              ///< RLE.
};

}  // namespace dbcompiler
