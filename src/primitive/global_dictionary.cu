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

#include <dbcompiler/compression/for_bitpack.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/primitive/gather.cuh>
#include <dbcompiler/primitive/global_dictionary.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_scalar.hpp>

#include <limits>

namespace dbcompiler {
namespace {
__global__ void map_codes(detail::EncodedValueReader<SizeType> reader,
                          SizeType count,
                          SizeType const* mapping,
                          SizeType* output)
{
  SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (row_idx < count) {
    SizeType const code = reader(row_idx);
    output[row_idx]     = mapping ? mapping[code] : code;
  }
}
__global__ void check_codes(int32_t const* codes,
                            SizeType count,
                            SizeType cardinality,
                            int* invalid)
{
  SizeType row_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (row_idx < count && (codes[row_idx] < 0 || SizeType(codes[row_idx]) >= cardinality)) {
    atomicExch(invalid, 1);
  }
}
detail::EncodedValueReader<SizeType> code_reader(Column const& source)
{
  DBCOMPILER_EXPECTS(source.pos_list() != nullptr, "Dictionary indices require a position list");
  CodecKind const kind = source.pos_list()->spec().kind();
  DBCOMPILER_EXPECTS(kind == CodecKind::plain || kind == CodecKind::for_bitpack,
                     "Dictionary indices support plain or FOR-bitpacked codes",
                     NotImplementedError);
  return {source.pos_list()->raw_data(), kind, source.pos_list()->metadata()};
}
}  // namespace
std::vector<std::string> read_string_dictionary(Column const& column,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(column.type() == DataType{DataType::STRING} && column.data_spec().is_plain() &&
                       column.pos_list(),
                     "Global dictionaries require non-nullable, plain string dictionary entries",
                     NotImplementedError);
  SizeType const count = column.data_size() / sizeof(uint64_t);
  if (count == 0) { return {}; }
  // Reuse buffers already on the execution resource; stage other placements on this GPU.
  Buffer words = column.data_sequence().slot(0).buffer.view();
  if (words.memory_resource() != mr) { words = words.copy(stream, mr); }
  Buffer chars{column.varlen(),
               column.varlen_size(),
               column.varlen_memory_resource(),
               column.varlen_location()};
  if (!chars.empty() && chars.memory_resource() != mr) { chars = chars.copy(stream, mr); }
  auto converted =
    convert_string_column_to_offsets<int64_t>(static_cast<unsigned long long const*>(words.data()),
                                              static_cast<char const*>(chars.data()),
                                              count,
                                              stream,
                                              mr);
  std::vector<int64_t> offsets(count + 1);
  std::vector<char> bytes(converted.total_chars);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(offsets.data(),
                                      converted.offsets->data(),
                                      offsets.size() * sizeof(int64_t),
                                      cudaMemcpyDefault,
                                      stream.get()));
  if (!bytes.empty()) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
      bytes.data(), converted.chars->data(), bytes.size(), cudaMemcpyDefault, stream.get()));
  }
  stream.sync();
  std::vector<std::string> result;
  for (SizeType entry_idx = 0; entry_idx < count; ++entry_idx) {
    result.emplace_back(bytes.empty() ? "" : bytes.data() + offsets[entry_idx],
                        offsets[entry_idx + 1] - offsets[entry_idx]);
  }
  return result;
}
std::unique_ptr<Column> make_string_dictionary(std::vector<std::string> const& values,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(values.size() <= std::numeric_limits<int32_t>::max(),
                     "Global dictionary exceeds INT32 cardinality",
                     NotImplementedError);
  if (values.empty()) {
    return Column::create_fixed_width_column(DataType{DataType::STRING}, 0, stream, mr);
  }
  std::vector<int64_t> offsets{0};
  std::vector<char> bytes;
  offsets.reserve(values.size() + 1);
  for (std::string const& value : values) {
    DBCOMPILER_EXPECTS(value.size() <= std::numeric_limits<uint16_t>::max(),
                       "Dictionary string exceeds StringView length limit",
                       NotImplementedError);
    bytes.insert(bytes.end(), value.begin(), value.end());
    offsets.push_back(bytes.size());
  }
  rmm::device_buffer device_offsets(offsets.data(), offsets.size() * sizeof(int64_t), stream, mr);
  rmm::device_buffer device_chars(bytes.data(), bytes.size(), stream, mr);
  auto output = std::make_unique<Column>(
    convert_offsets_to_string_column<int64_t>(static_cast<int64_t const*>(device_offsets.data()),
                                              static_cast<char const*>(device_chars.data()),
                                              values.size(),
                                              stream,
                                              mr));
  stream.sync();  // Keep host upload buffers alive until their copies complete.
  return output;
}
std::unique_ptr<Column> string_to_ids(Column const& source,
                                      cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr)
{
  auto reader = code_reader(source);
  auto output =
    Column::create_fixed_width_column(DataType{DataType::INT32}, source.num_rows(), stream, mr);
  if (source.num_rows()) {
    map_codes<<<(source.num_rows() + 255) / 256, 256, 0, stream.get()>>>(
      reader, source.num_rows(), nullptr, static_cast<SizeType*>(output->mutable_data()));
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
  }
  return output;
}
std::unique_ptr<Column> remap_string_dictionary(Column const& source,
                                                Column const& global_dictionary,
                                                std::vector<SizeType> const& mapping,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  Buffer data     = global_dictionary.data_sequence().slot(0).buffer.copy(stream, mr);
  Buffer varlen   = Buffer{global_dictionary.varlen(),
                           global_dictionary.varlen_size(),
                           global_dictionary.varlen_memory_resource(),
                           global_dictionary.varlen_location()}
                      .copy(stream, mr);
  auto dictionary = std::make_unique<Column>(DataType{DataType::STRING},
                                             global_dictionary.num_rows(),
                                             std::move(data),
                                             Buffer{},
                                             std::move(varlen));
  rmm::device_buffer device_mapping(mapping.data(), mapping.size() * sizeof(SizeType), stream, mr);
  rmm::device_uvector<SizeType> codes(source.num_rows(), stream, mr);
  if (source.num_rows()) {
    map_codes<<<(source.num_rows() + 255) / 256, 256, 0, stream.get()>>>(
      code_reader(source),
      source.num_rows(),
      static_cast<SizeType const*>(device_mapping.data()),
      codes.data());
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
  }
  std::shared_ptr<PositionList> positions;
  if (source.pos_list()->spec().kind() == CodecKind::for_bitpack) {
    positions = PositionList::from_encoded(
      encode_for_bitpack(
        reinterpret_cast<int32_t const*>(codes.data()), source.num_rows(), stream, mr),
      source.num_rows());
  } else {
    positions = PositionList::from_device_uvector(std::move(codes));
  }
  dictionary->reindex(std::move(positions));
  stream.sync();
  return dictionary;
}
std::unique_ptr<Column> ids_to_strings(Column& indices,
                                       Column const& dictionary,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  indices.materialize(stream, mr, {AccessClass::plain, RowLayout::dense});
  if (indices.num_rows()) {
    rmm::device_scalar<int> invalid = zeroed_device_scalar<int>(stream, mr);
    check_codes<<<(indices.num_rows() + 255) / 256, 256, 0, stream.get()>>>(
      static_cast<int32_t const*>(indices.data()),
      indices.num_rows(),
      dictionary.data_size() / sizeof(uint64_t),
      invalid.data());
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
    DBCOMPILER_EXPECTS(invalid.value(stream) == 0, "Global dictionary index is out of range");
  }
  // The output owns its dictionary and positions, independently of the input and operator.
  Buffer data   = dictionary.data_sequence().slot(0).buffer.copy(stream, mr);
  Buffer varlen = Buffer{dictionary.varlen(),
                         dictionary.varlen_size(),
                         dictionary.varlen_memory_resource(),
                         dictionary.varlen_location()}
                    .copy(stream, mr);
  rmm::device_uvector<SizeType> positions(indices.num_rows(), stream, mr);
  if (indices.num_rows()) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(positions.data(),
                                        indices.data(),
                                        positions.size() * sizeof(SizeType),
                                        cudaMemcpyDefault,
                                        stream.get()));
  }
  auto output = std::make_unique<Column>(DataType{DataType::STRING},
                                         dictionary.data_size() / sizeof(uint64_t),
                                         std::move(data),
                                         Buffer{},
                                         std::move(varlen));
  output->reindex(PositionList::from_device_uvector(std::move(positions)));
  return output;
}
}  // namespace dbcompiler
