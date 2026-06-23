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
#include <dbcompiler/compression/for_bitpack.hpp>
#include <dbcompiler/error.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace dbcompiler {
namespace {

/// Reads the `(min, bit_width)` header fields from a FOR-bitpack device column pointer.
CompressionMetadata read_for_bitpack_header(void const* column_ptr, rmm::cuda_stream_view stream)
{
  uint32_t bit_width = 0;
  int64_t min_val    = 0;
  DBCOMPILER_CUDA_TRY(
    cudaMemcpyAsync(&bit_width,
                    static_cast<std::byte const*>(column_ptr) + for_bitpack_bit_width_offset,
                    sizeof(uint32_t),
                    cudaMemcpyDeviceToHost,
                    stream.value()));
  DBCOMPILER_CUDA_TRY(
    cudaMemcpyAsync(&min_val,
                    static_cast<std::byte const*>(column_ptr) + for_bitpack_min_val_offset,
                    sizeof(int64_t),
                    cudaMemcpyDeviceToHost,
                    stream.value()));
  stream.synchronize();
  return {static_cast<long long>(min_val), bit_width};
}

}  // namespace

CompressionMetadata codec_read_column_meta(Compression compression,
                                           void const* column_ptr,
                                           std::size_t elem_size,
                                           rmm::cuda_stream_view stream)
{
  // FOR-bitpack is whole-column: one (min, bit_width) describes the column. An uncompressed column
  // reports bit_width = 8 * elem_size so the kernel sizes its staging from the same field.
  if (compression == Compression::NONE) { return {0, static_cast<unsigned int>(8 * elem_size)}; }
  // RLE is run-oriented, so it has no (min, bit_width) the preload/ColumnLayout path can use. Fail
  // loudly rather than misread the RLE header as a FOR-bitpack header.
  DBCOMPILER_EXPECTS(compression != Compression::RLE,
                     "codec_read_column_meta: RLE columns are not preload/ColumnLayout addressable",
                     NotImplementedError);
  return read_for_bitpack_header(column_ptr, stream);
}

void const* codec_packed_base(Compression compression, void const* column_ptr)
{
  // FOR-bitpack stores a 16B self-describing header before the packed words; an uncompressed
  // column's data starts at the column pointer.
  if (compression == Compression::NONE) { return column_ptr; }
  // RLE has no fixed-width packed region to point at (see codec_read_column_meta).
  DBCOMPILER_EXPECTS(compression != Compression::RLE,
                     "codec_packed_base: RLE columns are not preload/ColumnLayout addressable",
                     NotImplementedError);
  return static_cast<std::byte const*>(column_ptr) + for_bitpack_packed_byte_offset;
}

}  // namespace dbcompiler
