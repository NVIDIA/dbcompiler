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

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/compression/decode.hpp>
#include <dbcompiler/compression/delta_bitpack.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/primitive/gather.cuh>
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/table.hpp>

#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler {

PositionList::PositionList(EncodedSequence data, SizeType count)
  : data_(std::move(data)), count_(count)
{
  // A position list gets exactly one `ColumnLayout` slot, which the layout fills from the root, so
  // a tree's other nodes would have nowhere to go and would be silently dropped at launch. Giving
  // position lists their own slot range is a `ColumnSlots` change, not something to allow here.
  DBCOMPILER_EXPECTS(data_.spec().num_nodes() == 1,
                     "PositionList: a multi-node encoding needs more than the one layout slot a "
                     "position list is given",
                     NotImplementedError);
  // The dense-array size invariant only applies to an uncompressed index array. A compressed blob
  // packs `count` codes into fewer bytes, so its size is unrelated to `count * sizeof(SizeType)`.
  if (data_.spec().is_plain()) {
    DBCOMPILER_EXPECTS(
      data_.slot(0).buffer.size() >= static_cast<std::size_t>(count) * sizeof(SizeType),
      "PositionList buffer is too small for its index count");
  } else if (data_.spec().kind() == CodecKind::delta_bitpack) {
    // A delta payload describes neither its width nor its length, and `decode_indices` reads a
    // whole unpacking window around the last field, so this is what keeps that read in bounds.
    DBCOMPILER_EXPECTS(count == 0 || data_.slot(0).buffer.size() >=
                                       delta_bitpack_payload_bytes(
                                         count, data_.slot(0).metadata.delta_bitpack.bit_width),
                       "DELTA_BITPACK position-list payload is smaller than the index count needs");
  }
}

void PositionList::overwrite(PositionList const& source, cuda::stream_ref stream)
{
  DBCOMPILER_EXPECTS(
    owns() && spec().kind() == source.spec().kind() && byte_size() >= source.byte_size(),
    "Position-list overwrite requires owned storage, matching codec and capacity");
  if (source.byte_size() != 0) {
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(data_.slot(0).buffer.mutable_data(),
                                        source.raw_data(),
                                        source.byte_size(),
                                        cudaMemcpyDefault,
                                        stream.get()));
  }
  stream.sync();
  data_.slot(0).metadata = source.metadata();
  count_                 = source.size();
}

std::shared_ptr<PositionList> PositionList::from_device_uvector(
  rmm::device_uvector<SizeType> indices)
{
  SizeType const count = static_cast<SizeType>(indices.size());
  return std::shared_ptr<PositionList>(
    new PositionList(Buffer{std::make_unique<rmm::device_buffer>(indices.release())}, count));
}

std::shared_ptr<PositionList> PositionList::borrow(SizeType const* data,
                                                   SizeType count,
                                                   rmm::device_async_resource_ref mr)
{
  return std::shared_ptr<PositionList>(
    new PositionList(Buffer{data, static_cast<std::size_t>(count) * sizeof(SizeType), mr}, count));
}

std::shared_ptr<PositionList> PositionList::borrow(SizeType const* data,
                                                   SizeType count,
                                                   rmm::device_async_resource_ref mr,
                                                   MemoryLocation location)
{
  return std::shared_ptr<PositionList>(new PositionList(
    Buffer{data, static_cast<std::size_t>(count) * sizeof(SizeType), mr, location}, count));
}

SizeType const* PositionList::indices() const
{
  DBCOMPILER_EXPECTS(!is_compressed(),
                     "PositionList::indices requires an uncompressed position list");
  return static_cast<SizeType const*>(raw_data());
}

void PositionList::decode_indices(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  CodecKind const kind = data_.spec().kind();
  if (kind == CodecKind::plain) { return; }
  Buffer indices{};
  if (count_ > 0) {
    indices = decode_full_stream<SizeType>(kind, data_.slot(0), count_, stream, mr);
  }
  data_.order_release_after(stream);
  data_.replace_subtree(0, std::move(indices));
}

std::shared_ptr<PositionList> PositionList::view() const
{ return std::shared_ptr<PositionList>(new PositionList(data_.view(), count_)); }

std::shared_ptr<PositionList> PositionList::copy(cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr) const
{
  CUDATransport const transport;
  CUDATransferContext const context{stream};
  return copy(stream, mr, transport, context);
}

std::shared_ptr<PositionList> PositionList::copy(cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr,
                                                 BufferTransport const& transport,
                                                 TransferContext const& context) const
{
  // `EncodedSequence::copy` shares the shape and carries the metadata and byte size through, so a
  // compressed blob stays a compressed blob and a dense array stays dense.
  EncodedSequence copied_data = data_.copy(stream, mr, transport, context);
  std::unique_ptr<PositionList> copied;
  try {
    copied.reset(new PositionList(std::move(copied_data), count_));
    return std::shared_ptr<PositionList>{std::move(copied)};
  } catch (...) {
    // Keep copied_data or the completed PositionList alive until its transfer context drains.
    try {
      context.synchronize();
    } catch (...) {
    }
    throw;
  }
}

std::shared_ptr<PositionList> PositionList::from_encoded(EncodedSequence indices, SizeType count)
{
  DBCOMPILER_EXPECTS(!indices.spec().is_plain(),
                     "PositionList::from_encoded requires an encoded index stream");
  return std::shared_ptr<PositionList>(new PositionList(std::move(indices), count));
}

std::shared_ptr<PositionList> compose_pos_list(PositionList const* existing,
                                               PositionList const* map,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(existing != nullptr, "compose_pos_list expects non-null existing");
  DBCOMPILER_EXPECTS(map != nullptr, "compose_pos_list expects non-null map");
  DBCOMPILER_EXPECTS(!map->is_compressed(),
                     "compose_pos_list: the new map must be a dense index array",
                     NotImplementedError);

  SizeType const num_elements = map->size();
  rmm::device_uvector<SizeType> output(num_elements, stream, mr);

  CodecKind const codec = existing->spec().kind();
  switch (codec) {
    case CodecKind::plain:
    case CodecKind::for_bitpack:
    case CodecKind::linear:
      detail::launch_gather<SizeType>(
        detail::EncodedValueReader<SizeType>{existing->raw_data(), codec, existing->metadata()},
        detail::PlainPositionReader{map->indices()},
        output.data(),
        num_elements,
        stream);
      break;
    case CodecKind::delta_bitpack: {
      if (num_elements == 0) { break; }
      Buffer decoded = decode_full_stream<SizeType>(
        codec, existing->sequence().slot(0), existing->size(), stream, mr);
      detail::launch_gather<SizeType>(
        detail::PlainValueReader<SizeType>{static_cast<SizeType const*>(decoded.data())},
        detail::PlainPositionReader{map->indices()},
        output.data(),
        num_elements,
        stream);
      decoded.order_release_after(stream);
      break;
    }
    default: throw LogicError{"compose_pos_list: unsupported position-list codec"};
  }

  return PositionList::from_device_uvector(std::move(output));
}

std::unique_ptr<Table> compose_table_pos_list(std::unique_ptr<Table> input,
                                              std::shared_ptr<PositionList> const& new_indices,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "compose_table_pos_list expects non-null input");
  DBCOMPILER_EXPECTS(new_indices != nullptr, "compose_table_pos_list expects non-null new_indices");

  auto columns = input->release();
  std::vector<std::unique_ptr<Column>> output;
  output.reserve(columns.size());
  auto const new_num_rows = static_cast<SizeType>(new_indices->size());
  // Multiple columns may share the same existing position-list buffer. Cache composed results by
  // buffer pointer so we compose once per unique source and reuse the output across columns.
  std::unordered_map<void const*, std::shared_ptr<PositionList>> cache;
  // The composing gathers read the replaced lists on `stream`, but an owning list releases its
  // storage on its own allocation stream once the last column drops it. Keep every replaced list
  // alive until all gathers are queued so its release can be ordered after them.
  std::vector<std::shared_ptr<PositionList>> replaced;
  try {
    for (auto& column : columns) {
      // Compute composed position list.
      auto const& existing = column->pos_list();
      std::shared_ptr<PositionList> composed;
      if (existing) {
        if (std::find(replaced.begin(), replaced.end(), existing) == replaced.end()) {
          replaced.push_back(existing);
        }
        void const* key     = existing->raw_data();
        auto [it, inserted] = cache.try_emplace(key);
        if (inserted) {
          it->second = compose_pos_list(existing.get(), new_indices.get(), stream, mr);
        }
        composed = it->second;
      } else {
        composed = new_indices;
      }
      column->reindex(std::move(composed));
      output.push_back(std::move(column));
    }
  } catch (...) {
    // Earlier gathers may still read lists that unwinding releases. Preserve the original failure.
    try {
      DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    } catch (...) {
    }
    throw;
  }
  for (std::shared_ptr<PositionList>& positions : replaced) {
    // Retargeting a list held elsewhere would release it on `stream`, which may be gone by then.
    if (positions.use_count() == 1) { positions->order_release_after(stream); }
  }
  return std::make_unique<Table>(new_num_rows, std::move(output));
}

}  // namespace dbcompiler
