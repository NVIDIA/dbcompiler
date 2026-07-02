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

#include <rmm/device_buffer.hpp>

#include <memory>

namespace dbcompiler {

/**
 * @brief Compression scheme of a `Buffer`, or the encoding intent of a catalog column.
 *
 * `NONE` is plain, uncompressed device data. `FOR_BITPACK` is a frame-of-reference bit-packing
 * payload (see `compression/for_bitpack.hpp`). `RLE` is a run-length encoding payload (see
 * `compression/rle.hpp`): the per-run values followed by the per-run absolute start-row offsets (an
 * exclusive prefix sum of the run lengths with a trailing sentinel). For both compressed schemes
 * the device blob holds only the payload; the header (min_val/bit_width for FOR, num_runs for RLE)
 * lives on the host in the `Buffer`'s `CodecHeader`, so the blob is not self-describing.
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
 * @brief Host-side whole-column codec header, cached alongside a compressed `Buffer`.
 *
 * The compressed `Buffer`'s device bytes hold only the payload (no on-blob header); the header
 * fields live here on the host instead, so operators never read them back from the device. The
 * active fields are interpreted by the `Buffer`'s `Compression`: `FOR_BITPACK` uses `min_val` and
 * `bit_width`; `RLE` uses `num_runs` (the packed section base pointers are derived from it). Unused
 * fields stay at their defaults.
 */
struct CodecHeader {
  long long min_val      = 0;  ///< FOR_BITPACK: whole-column reference (sign-extended into int64).
  unsigned int bit_width = 0;  ///< FOR_BITPACK: bits per packed delta.
  unsigned int num_runs  = 0;  ///< RLE: number of runs.
};

/**
 * @brief Result of a whole-column encoder: the payload-only device blob and its host-side header.
 *
 * `blob` holds only the codec payload (no on-blob header); `header` carries the metadata a consumer
 * needs to interpret it (and is what a compressed `Buffer` caches).
 */
struct EncodedColumn {
  std::unique_ptr<rmm::device_buffer> blob;
  CodecHeader header;
};

}  // namespace dbcompiler
