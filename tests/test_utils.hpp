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

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/compression/delta_bitpack.hpp>
#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/compression/for_bitpack.hpp>
#include <dbcompiler/compression/linear.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

namespace dbcompiler::test {

template <typename T>
std::unique_ptr<rmm::device_buffer> copy_host_to_device(std::vector<T> const& host_data,
                                                        rmm::cuda_stream_view stream)
{
  if (host_data.empty()) { return std::make_unique<rmm::device_buffer>(0, stream); }
  return std::make_unique<rmm::device_buffer>(
    host_data.data(), host_data.size() * sizeof(T), stream);
}

/// Builds an owning int32 Column from a host vector.
inline std::unique_ptr<Column> make_int32_column(std::vector<int32_t> const& host_data,
                                                 rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> buffer = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(
    DataType{DataType::INT32}, static_cast<SizeType>(host_data.size()), Buffer{std::move(buffer)});
}

/// Builds an owning int64 Column from a host vector.
inline std::unique_ptr<Column> make_int64_column(std::vector<int64_t> const& host_data,
                                                 rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> buffer = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(
    DataType{DataType::INT64}, static_cast<SizeType>(host_data.size()), Buffer{std::move(buffer)});
}

/// Builds an owning FLOAT64 Column from a host vector.
inline std::unique_ptr<Column> make_float64_column(std::vector<double> const& host_data,
                                                   rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> buffer = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(DataType{DataType::FLOAT64},
                                  static_cast<SizeType>(host_data.size()),
                                  Buffer{std::move(buffer)});
}

/// Builds an owning BOOL column (1 byte per row) from a host vector.
inline std::unique_ptr<Column> make_bool_column(std::vector<uint8_t> const& host_data,
                                                rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> buffer = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(
    DataType{DataType::BOOL}, static_cast<SizeType>(host_data.size()), Buffer{std::move(buffer)});
}

/// Builds an owning DECIMAL64 column (int64 storage) with the given scale from a host vector.
inline std::unique_ptr<Column> make_decimal64_column(std::vector<int64_t> const& host_data,
                                                     int32_t scale,
                                                     rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> buffer = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(DataType{DataType::DECIMAL64, scale},
                                  static_cast<SizeType>(host_data.size()),
                                  Buffer{std::move(buffer)});
}

template <typename T>
inline std::unique_ptr<Column> make_for_bitpack_column(std::vector<T> const& host_data,
                                                       DataType data_type,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  std::unique_ptr<rmm::device_buffer> d_values = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(data_type,
                                  static_cast<SizeType>(host_data.size()),
                                  encode_for_bitpack<T>(static_cast<T const*>(d_values->data()),
                                                        static_cast<SizeType>(host_data.size()),
                                                        stream,
                                                        mr));
}

/// Builds an owning INT32 Column whose data buffer is FOR-bitpack encoded.
inline std::unique_ptr<Column> make_for_bitpack_int32_column(std::vector<int32_t> const& host_data,
                                                             rmm::cuda_stream_view stream,
                                                             rmm::device_async_resource_ref mr)
{ return make_for_bitpack_column(host_data, DataType{DataType::INT32}, stream, mr); }

/// Builds an owning INT32 Column whose data buffer is adjacent-delta bit-packed.
inline std::unique_ptr<Column> make_delta_bitpack_int32_column(
  std::vector<int32_t> const& host_data,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  std::unique_ptr<rmm::device_buffer> d_values = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(
    DataType{DataType::INT32},
    static_cast<SizeType>(host_data.size()),
    encode_delta_bitpack<int32_t>(static_cast<int32_t const*>(d_values->data()),
                                  static_cast<SizeType>(host_data.size()),
                                  stream,
                                  mr));
}

/// Builds an owning Column of `data_type` whose data buffer is LINEAR encoded. The encoder derives
/// the line from `host_data`; read the result back from `data_sequence().slot(0).metadata.linear`
/// when a test depends on the slope or residual width.
template <typename T>
inline std::unique_ptr<Column> make_linear_column(std::vector<T> const& host_data,
                                                  DataType data_type,
                                                  rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr)
{
  std::unique_ptr<rmm::device_buffer> d_values = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(data_type,
                                  static_cast<SizeType>(host_data.size()),
                                  encode_linear<T>(static_cast<T const*>(d_values->data()),
                                                   static_cast<SizeType>(host_data.size()),
                                                   stream,
                                                   mr));
}

/// Builds an owning INT32 Column whose data buffer is LINEAR encoded.
inline std::unique_ptr<Column> make_linear_int32_column(std::vector<int32_t> const& host_data,
                                                        rmm::cuda_stream_view stream,
                                                        rmm::device_async_resource_ref mr)
{ return make_linear_column(host_data, DataType{DataType::INT32}, stream, mr); }

/// Builds an owning INT64 Column whose data buffer is LINEAR encoded.
inline std::unique_ptr<Column> make_linear_int64_column(std::vector<int64_t> const& host_data,
                                                        rmm::cuda_stream_view stream,
                                                        rmm::device_async_resource_ref mr)
{ return make_linear_column(host_data, DataType{DataType::INT64}, stream, mr); }

inline std::unique_ptr<Column> make_rle_int64_column(std::vector<int64_t> const& host_data,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr,
                                                     bool delta_run_ends = false)
{
  std::unique_ptr<rmm::device_buffer> d_values = copy_host_to_device(host_data, stream);
  stream.synchronize();
  EncodedSequence encoded = encode_rle<int64_t>(static_cast<int64_t const*>(d_values->data()),
                                                static_cast<SizeType>(host_data.size()),
                                                stream,
                                                mr);
  if (delta_run_ends) {
    SizeType const num_boundaries = encoded.slot(rle_node_offset).metadata.rle.num_runs + 1;
    encoded.replace_subtree(
      rle_run_ends_offset,
      encode_delta_bitpack<SizeType>(
        static_cast<SizeType const*>(encoded.slot(rle_run_ends_offset).buffer.data()),
        num_boundaries,
        stream,
        mr));
  }
  return std::make_unique<Column>(
    DataType{DataType::INT64}, static_cast<SizeType>(host_data.size()), std::move(encoded));
}

/// Builds an owning DECIMAL64 Column (i64 storage) whose data buffer is FOR-bitpack encoded.
inline std::unique_ptr<Column> make_for_bitpack_decimal64_column(
  std::vector<int64_t> const& host_data,
  int32_t scale,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{ return make_for_bitpack_column(host_data, DataType{DataType::DECIMAL64, scale}, stream, mr); }

/// Builds an owning dictionary-encoded INT32 Column: `dict_values` becomes the dense
/// (uncompressed) data buffer and `codes` the per-row position list into it -- FOR-bitpack encoded
/// when `bitpack_codes` is true (the DICT_FOR_BITPACK layout), dense otherwise (DICT).
inline std::unique_ptr<Column> make_dict_int32_column(std::vector<int32_t> const& dict_values,
                                                      std::vector<SizeType> const& codes,
                                                      bool bitpack_codes,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr)
{
  std::unique_ptr<rmm::device_buffer> dict_buffer = copy_host_to_device(dict_values, stream);
  std::unique_ptr<rmm::device_uvector<SizeType>> codes_device = copy_to_device(codes, stream, mr);
  SizeType const num_rows                                     = static_cast<SizeType>(codes.size());
  std::shared_ptr<PositionList> pos_list;
  if (bitpack_codes) {
    // Codes are non-negative, so reinterpreting SizeType as int32 is lossless for the codec.
    EncodedSequence encoded = encode_for_bitpack<int32_t>(
      reinterpret_cast<int32_t const*>(codes_device->data()), num_rows, stream, mr);
    pos_list = PositionList::from_encoded(std::move(encoded), num_rows);
  } else {
    pos_list = PositionList::from_device_uvector(std::move(*codes_device));
  }
  stream.synchronize();
  return std::make_unique<Column>(DataType{DataType::INT32},
                                  num_rows,
                                  Buffer{std::move(dict_buffer)},
                                  /*validity=*/Buffer{},
                                  /*varlen=*/Buffer{},
                                  std::move(pos_list));
}

/// Host-side decode of a whole-column FOR-bitpack payload, mirroring the device unpack helpers in
/// compression/for_bitpack_device.cuh. The blob is payload only; the compression metadata is passed
/// in. Supports the 32- and 64-bit integer codecs.
template <typename T>
inline std::vector<T> host_decode_for_bitpack(std::vector<unsigned char> const& blob,
                                              CompressionMetadata const& header,
                                              SizeType count)
{
  static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>,
                "FOR-bitpack test decode supports int32_t and int64_t values");

  uint32_t const bit_width    = header.packed.bit_width;
  int64_t const min_val       = header.packed.min_val;
  unsigned char const* packed = blob.data();

  std::vector<T> values(count);
  for (SizeType row_idx = 0; row_idx < count; ++row_idx) {
    if constexpr (std::is_same_v<T, int32_t>) {
      uint32_t delta = 0;
      if (bit_width != 0) {
        uint64_t const bit_start       = static_cast<uint64_t>(row_idx) * bit_width;
        std::size_t const word_idx     = static_cast<std::size_t>(bit_start >> 5);
        unsigned int const bit_in_word = static_cast<unsigned int>(bit_start & 31u);
        uint32_t word0                 = 0;
        uint32_t word1                 = 0;
        std::memcpy(&word0, packed + word_idx * sizeof(uint32_t), sizeof(uint32_t));
        std::memcpy(&word1, packed + (word_idx + 1) * sizeof(uint32_t), sizeof(uint32_t));
        uint64_t const combined =
          static_cast<uint64_t>(word0) | (static_cast<uint64_t>(word1) << 32);
        uint32_t const mask = (bit_width >= 32) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
        delta               = static_cast<uint32_t>(combined >> bit_in_word) & mask;
      }
      values[row_idx] =
        static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(min_val)) + delta);
    } else {
      uint64_t delta = 0;
      if (bit_width != 0) {
        uint64_t const bit_start       = static_cast<uint64_t>(row_idx) * bit_width;
        std::size_t const word_idx     = static_cast<std::size_t>(bit_start >> 5);
        unsigned int const bit_in_word = static_cast<unsigned int>(bit_start & 31u);
        uint32_t word0                 = 0;
        uint32_t word1                 = 0;
        std::memcpy(&word0, packed + word_idx * sizeof(uint32_t), sizeof(uint32_t));
        std::memcpy(&word1, packed + (word_idx + 1) * sizeof(uint32_t), sizeof(uint32_t));
        uint64_t const low_pair =
          static_cast<uint64_t>(word0) | (static_cast<uint64_t>(word1) << 32);
        delta                           = low_pair >> bit_in_word;
        unsigned int const carried_bits = 64u - bit_in_word;
        if (bit_width > carried_bits) {
          uint32_t word2 = 0;
          std::memcpy(&word2, packed + (word_idx + 2) * sizeof(uint32_t), sizeof(uint32_t));
          delta |= static_cast<uint64_t>(word2) << carried_bits;
        }
        uint64_t const mask = (bit_width >= 64) ? ~0ull : ((1ull << bit_width) - 1ull);
        delta &= mask;
      }
      values[row_idx] =
        static_cast<int64_t>(static_cast<uint64_t>(min_val) + static_cast<uint64_t>(delta));
    }
  }
  return values;
}

/// Builds an owning nullable int32 Column with a materialized validity mask.
inline std::unique_ptr<Column> make_int32_column_with_validity(
  std::vector<int32_t> const& host_data,
  std::vector<uint8_t> const& host_validity,
  rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> data_buf     = copy_host_to_device(host_data, stream);
  std::unique_ptr<rmm::device_buffer> validity_buf = copy_host_to_device(host_validity, stream);
  stream.synchronize();
  return std::make_unique<Column>(DataType{DataType::INT32, /*nullable=*/true},
                                  static_cast<SizeType>(host_data.size()),
                                  Buffer{std::move(data_buf)},
                                  Buffer{std::move(validity_buf)});
}

/// Builds an owning int32 Column with a nullable schema but no materialized validity mask.
inline std::unique_ptr<Column> make_int32_column_nullable_no_mask(
  std::vector<int32_t> const& host_data, rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> data_buf = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(DataType{DataType::INT32, /*nullable=*/true},
                                  static_cast<SizeType>(host_data.size()),
                                  Buffer{std::move(data_buf)});
}

/// Builds an owning STRING column from host strings via the library offsets->StringView path.
inline std::unique_ptr<Column> make_string_column(std::vector<std::string> const& strings,
                                                  rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr)
{
  SizeType const num_rows = static_cast<SizeType>(strings.size());
  std::vector<int32_t> host_offsets(strings.size() + 1, 0);
  for (std::size_t row_idx = 0; row_idx < strings.size(); ++row_idx) {
    host_offsets[row_idx + 1] =
      host_offsets[row_idx] + static_cast<int32_t>(strings[row_idx].size());
  }
  std::vector<char> host_chars(static_cast<std::size_t>(host_offsets.back()));
  for (std::size_t row_idx = 0; row_idx < strings.size(); ++row_idx) {
    std::memcpy(
      host_chars.data() + host_offsets[row_idx], strings[row_idx].data(), strings[row_idx].size());
  }

  auto d_offsets = copy_to_device(host_offsets, stream, mr);
  auto d_chars   = copy_to_device(host_chars, stream, mr);
  stream.synchronize();

  ColumnContents contents = convert_offsets_to_string_column<int32_t>(
    d_offsets->data(), d_chars->data(), num_rows, stream, mr);
  stream.synchronize();
  return std::make_unique<Column>(std::move(contents));
}

/// Copies a host index vector into a device position list. The backing buffer is exactly
/// `indices.size()` entries; TMA staging rounds its copy up to 16B and relies on the allocation's
/// tail slack for the over-read (see `preload_tile_bytes`).
inline std::shared_ptr<PositionList> make_pos_list(std::vector<SizeType> const& indices,
                                                   rmm::cuda_stream_view stream,
                                                   rmm::device_async_resource_ref mr)
{ return PositionList::from_device_uvector(std::move(*copy_to_device(indices, stream, mr))); }

inline std::shared_ptr<PositionList> make_for_bitpack_pos_list(std::vector<SizeType> const& indices,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr)
{
  std::vector<int32_t> indices_i32(indices.begin(), indices.end());
  std::unique_ptr<rmm::device_buffer> d_indices = copy_host_to_device(indices_i32, stream);
  stream.synchronize();
  EncodedSequence encoded =
    encode_for_bitpack<int32_t>(static_cast<int32_t const*>(d_indices->data()),
                                static_cast<SizeType>(indices.size()),
                                stream,
                                mr);
  return PositionList::from_encoded(std::move(encoded), static_cast<SizeType>(indices.size()));
}

/// Builds an owning INT32 column with an uncompressed dictionary `data` buffer and a FOR-bitpacked
/// position list of `codes` (one per logical row), mirroring a DICT_FOR_BITPACK-encoded column. The
/// logical value at row i is `dictionary[codes[i]]`.
inline std::unique_ptr<Column> make_dict_for_bitpack_int32_column(
  std::vector<int32_t> const& dictionary,
  std::vector<SizeType> const& codes,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  std::unique_ptr<rmm::device_buffer> dict_buf = copy_host_to_device(dictionary, stream);
  // Codes are non-negative; reinterpreting them as int32 is a lossless bit-pattern view for the
  // FOR-bitpack codec (the same view the loader uses).
  std::vector<int32_t> codes_i32(codes.begin(), codes.end());
  std::unique_ptr<rmm::device_buffer> d_codes = copy_host_to_device(codes_i32, stream);
  stream.synchronize();
  EncodedSequence encoded = encode_for_bitpack<int32_t>(
    static_cast<int32_t const*>(d_codes->data()), static_cast<SizeType>(codes.size()), stream, mr);
  std::shared_ptr<PositionList> pos_list =
    PositionList::from_encoded(std::move(encoded), static_cast<SizeType>(codes.size()));
  return std::make_unique<Column>(DataType{DataType::INT32},
                                  static_cast<SizeType>(codes.size()),
                                  Buffer{std::move(dict_buf)},
                                  Buffer{},
                                  Buffer{},
                                  std::move(pos_list));
}

/// The same dictionary layout with the codes delta-bit-packed instead. They are `SizeType` here,
/// which is what spares a monotone stretch of codes a sign bit.
inline std::unique_ptr<Column> make_dict_delta_bitpack_int32_column(
  std::vector<int32_t> const& dictionary,
  std::vector<SizeType> const& codes,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  std::unique_ptr<rmm::device_buffer> dict_buf = copy_host_to_device(dictionary, stream);
  std::unique_ptr<rmm::device_buffer> d_codes  = copy_host_to_device(codes, stream);
  stream.synchronize();
  EncodedSequence encoded = encode_delta_bitpack<SizeType>(
    static_cast<SizeType const*>(d_codes->data()), static_cast<SizeType>(codes.size()), stream, mr);
  std::shared_ptr<PositionList> pos_list =
    PositionList::from_encoded(std::move(encoded), static_cast<SizeType>(codes.size()));
  return std::make_unique<Column>(DataType{DataType::INT32},
                                  static_cast<SizeType>(codes.size()),
                                  Buffer{std::move(dict_buf)},
                                  Buffer{},
                                  Buffer{},
                                  std::move(pos_list));
}

/// Builds a single-column int32 input table.
inline std::unique_ptr<Table> make_int32_table(std::vector<int32_t> const& host_data,
                                               rmm::cuda_stream_view stream)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(host_data, stream));
  return std::make_unique<Table>(static_cast<SizeType>(host_data.size()), std::move(columns));
}

/// Builds a single-column int32 partition of `num_rows` rows whose values run
/// `start..start + num_rows - 1`.
inline std::unique_ptr<Table> make_int32_partition(SizeType start,
                                                   SizeType num_rows,
                                                   rmm::cuda_stream_view stream)
{
  std::vector<int32_t> data(num_rows);
  std::iota(data.begin(), data.end(), static_cast<int32_t>(start));
  return make_int32_table(data, stream);
}

/// Wraps already-built columns in a Table whose row count is taken from the first column.
inline std::unique_ptr<Table> make_table(std::vector<std::unique_ptr<Column>> columns)
{
  SizeType const num_rows = columns.empty() ? 0 : columns.front()->num_rows();
  return std::make_unique<Table>(num_rows, std::move(columns));
}

/// Wraps a single column in a table sized to that column's row count.
inline std::unique_ptr<Table> single_col_table(std::unique_ptr<Column> column)
{
  SizeType const num_rows = column->num_rows();
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(column));
  return std::make_unique<Table>(num_rows, std::move(columns));
}

template <typename T>
std::vector<T> read_column(Column const* column, SizeType num_rows, rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return {}; }
  std::vector<T> host_data(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_data.data(),
                                      column->data(),
                                      num_rows * sizeof(T),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();
  return host_data;
}

inline std::vector<int32_t> read_int32_column(Column const* column,
                                              SizeType num_rows,
                                              rmm::cuda_stream_view stream)
{ return read_column<int32_t>(column, num_rows, stream); }

inline std::vector<int64_t> read_int64_column(Column const* column,
                                              SizeType num_rows,
                                              rmm::cuda_stream_view stream)
{ return read_column<int64_t>(column, num_rows, stream); }

inline std::vector<uint8_t> read_validity(Column const* column,
                                          SizeType num_rows,
                                          rmm::cuda_stream_view stream)
{
  if (num_rows == 0 || !column->has_validity_mask()) { return {}; }
  std::vector<uint8_t> host_validity(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    host_validity.data(), column->validity(), num_rows, cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();
  return host_validity;
}

/// Reads a materialized (position-list-free) STRING column back into host strings.
inline std::vector<std::string> read_strings(Column const* column,
                                             SizeType num_rows,
                                             rmm::cuda_stream_view stream,
                                             rmm::device_async_resource_ref mr)
{
  if (num_rows == 0) { return {}; }
  OffsetCharsBuffers buffers = convert_string_column_to_offsets<int32_t>(
    static_cast<unsigned long long const*>(column->data()),
    static_cast<char const*>(column->varlen()),
    num_rows,
    stream,
    mr);

  std::vector<int32_t> host_offsets(num_rows + 1);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_offsets.data(),
                                      buffers.offsets->data(),
                                      (num_rows + 1) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  std::vector<char> host_chars(buffers.total_chars);
  if (buffers.total_chars > 0) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_chars.data(),
                                        buffers.chars->data(),
                                        buffers.total_chars,
                                        cudaMemcpyDeviceToHost,
                                        stream.value()));
  }
  stream.synchronize();

  std::vector<std::string> result(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    result[row_idx].assign(host_chars.data() + host_offsets[row_idx],
                           host_offsets[row_idx + 1] - host_offsets[row_idx]);
  }
  return result;
}

class TestWithRmm : public ::testing::Test {
 protected:
  rmm::cuda_stream_view stream() const { return rmm::cuda_stream_default; }
  rmm::device_async_resource_ref mr() const { return rmm::mr::get_current_device_resource_ref(); }
};

}  // namespace dbcompiler::test
