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

#include <dbcompiler/compression/codec_host.hpp>
#include <dbcompiler/error.hpp>

#include <cstddef>

namespace dbcompiler {

CompressionMetadata codec_column_metadata(Compression compression,
                                          std::optional<CodecHeader> const& cached_header,
                                          std::size_t elem_size)
{
  // FOR-bitpack is whole-column: one (min, bit_width) describes the column. An uncompressed column
  // reports bit_width = 8 * elem_size so the kernel sizes its staging from the same field.
  if (compression == Compression::NONE) { return {0, static_cast<unsigned int>(8 * elem_size)}; }
  // RLE is run-oriented, so it has no (min, bit_width) the preload/ColumnLayout path can use. Fail
  // loudly rather than hand back an RLE header as if it were a FOR-bitpack header.
  DBCOMPILER_EXPECTS(compression != Compression::RLE,
                     "codec_column_metadata: RLE columns are not preload/ColumnLayout addressable",
                     NotImplementedError);
  // FOR-bitpack: the blob is payload only, so (min, bit_width) come from the host-cached header.
  DBCOMPILER_EXPECTS(cached_header.has_value(),
                     "codec_column_metadata: FOR-bitpack column is missing its host CodecHeader");
  return {cached_header->min_val, cached_header->bit_width};
}

}  // namespace dbcompiler
