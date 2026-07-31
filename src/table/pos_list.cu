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
#include <dbcompiler/compression/delta_bitpack.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/primitive/gather.cuh>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/table.hpp>

#include <rmm/device_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>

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

SizeType const* PositionList::indices() const
{
  DBCOMPILER_EXPECTS(!is_compressed(),
                     "PositionList::indices requires an uncompressed position list");
  return static_cast<SizeType const*>(raw_data());
}

void PositionList::decode_indices(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  if (data_.spec().kind() != CodecKind::delta_bitpack) { return; }
  Buffer indices = decode_delta_bitpack<SizeType>(
    data_.slot(0).buffer.data(), data_.slot(0).metadata.delta_bitpack, count_, stream, mr);
  data_.set_stream(stream);
  data_.replace_subtree(0, std::move(indices));
}

std::shared_ptr<PositionList> PositionList::copy(rmm::cuda_stream_view stream,
                                                 rmm::device_async_resource_ref mr) const
{
  // `EncodedSequence::copy` shares the shape and carries the metadata and byte size through, so a
  // compressed blob stays a compressed blob and a dense array stays dense.
  return std::shared_ptr<PositionList>(new PositionList(data_.copy(stream, mr), count_));
}

std::shared_ptr<PositionList> PositionList::from_encoded(EncodedSequence indices, SizeType count)
{
  DBCOMPILER_EXPECTS(!indices.spec().is_plain(),
                     "PositionList::from_encoded requires an encoded index stream");
  return std::shared_ptr<PositionList>(new PositionList(std::move(indices), count));
}

std::shared_ptr<PositionList> compose_pos_list(PositionList const* existing,
                                               PositionList const* map,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(existing != nullptr, "compose_pos_list expects non-null existing");
  DBCOMPILER_EXPECTS(map != nullptr, "compose_pos_list expects non-null map");
  // Composing compressed position lists is not supported.
  DBCOMPILER_EXPECTS(!existing->is_compressed() && !map->is_compressed(),
                     "compose_pos_list: composing a compressed position list is not supported",
                     NotImplementedError);

  auto const num_elements = static_cast<SizeType>(map->size());
  rmm::device_uvector<SizeType> output(num_elements, stream, mr);

  detail::launch_gather<SizeType>(
    existing->indices(), map->indices(), output.data(), num_elements, stream);

  return PositionList::from_device_uvector(std::move(output));
}

std::unique_ptr<Table> compose_table_pos_list(std::unique_ptr<Table> input,
                                              std::shared_ptr<PositionList> const& new_indices,
                                              rmm::cuda_stream_view stream,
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
  for (auto& column : columns) {
    // Compute composed position list.
    auto const& existing = column->pos_list();
    std::shared_ptr<PositionList> composed;
    if (existing) {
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
  return std::make_unique<Table>(new_num_rows, std::move(output));
}

void Column::decode_rle_to_pos_list(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(data_.spec().kind() == CodecKind::rle,
                     "Column::decode_rle_to_pos_list: column is not RLE-encoded");
  DBCOMPILER_EXPECTS(pos_list_ != nullptr,
                     "Column::decode_rle_to_pos_list: requires a position list");
  DBCOMPILER_EXPECTS(type_.type_id() == DataType::INT64,
                     "Column::decode_rle_to_pos_list: RLE decode supports only INT64 columns",
                     NotImplementedError);
  // The binary search below lands on an arbitrary boundary, so delta-bitpacked ones are restored
  // first. This is the column's first use of them, and afterwards it is an ordinary RLE tree.
  decode_rle_run_ends(stream, mr);

  // Both streams are read below as the dense arrays they are for this shape: the boundaries as
  // SizeType, and the peeled run values as whatever the position list later gathers. An encoding on
  // either would be read straight through as though it were not there -- packed bytes
  // binary-searched as boundaries -- and a cascade under run values would move the boundaries to a
  // pre-order offset this does not look at. Check the whole shape rather than one part of it.
  DBCOMPILER_EXPECTS(data_.spec().serialize() == "rle(plain,plain)",
                     "Column::decode_rle_to_pos_list: decoding an RLE tree whose own streams are "
                     "encoded is not supported",
                     NotImplementedError);

  unsigned int const num_runs = data_.slot(rle_node_offset).metadata.rle.num_runs;

  // Map each logical row to its run index; this is the new position list into the run values.
  auto run_index_pos_list = PositionList::from_device_uvector(gather_rle_run_indices(
    static_cast<SizeType const*>(data_.slot(rle_run_ends_offset).buffer.data()),
    num_runs,
    pos_list_->indices(),
    num_rows_,
    stream,
    mr));

  // Peel the run values out to stand as the whole value stream: their buffer is moved, not copied,
  // so this costs nothing, and the interior node and run boundaries drop away with the rest of the
  // sequence. The gather above still reads those boundaries on `stream`, so order their release
  // after it first.
  data_.set_stream(stream);
  data_ = data_.release_subtree(rle_run_values_offset);

  // The gather above still reads the old indices too; order their release after it as well.
  pos_list_->set_stream(stream);
  pos_list_ = std::move(run_index_pos_list);
}

void Column::materialize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  // A sequential value stream cannot be read at a row by anything, gather included, so it is
  // restored whole and before everything else -- this is the decode a query puts a
  // `MaterializeOperator` in front of a delta-bitpacked column to get.
  if (data_.spec().kind() == CodecKind::delta_bitpack) {
    DBCOMPILER_EXPECTS(
      pos_list_ == nullptr,
      "Column::materialize: a delta-bitpacked value stream must be restored before "
      "the column is reindexed",
      NotImplementedError);
    Buffer values = decode_delta_bitpack(data_.slot(0).buffer.data(),
                                         data_.slot(0).metadata.delta_bitpack,
                                         type_,
                                         num_rows_,
                                         stream,
                                         mr);
    data_.set_stream(stream);
    data_.replace_subtree(0, std::move(values));
  }

  // A column without a position list is already plain.
  if (pos_list_ == nullptr) { return; }

  // Indices that cannot be gathered through are restored before they are used as a map.
  pos_list_->decode_indices(stream, mr);

  bool const compressed = pos_list_->is_compressed();

  // A whole-column RLE blob is not row-indexable, so first turn it into an ordinary run-values
  // column indexed by a run-index position list; the generic fixed-width gather below then resolves
  // it the same way it resolves any other late-materialized column. RLE columns are non-nullable,
  // so there is no validity mask to bring down to the logical row count.
  if (data_.spec().kind() == CodecKind::rle) {
    DBCOMPILER_EXPECTS(!compressed,
                       "Column::materialize: RLE decode requires a dense (uncompressed) position "
                       "list",
                       NotImplementedError);
    decode_rle_to_pos_list(stream, mr);
  }

  // Resolve a FOR-bitpacked blob -- whole-column or grouped -- by decode-gathering just the rows
  // the position list names.
  CodecKind const data_kind = data_.spec().kind();
  if (data_kind == CodecKind::for_bitpack) {
    DBCOMPILER_EXPECTS(!compressed,
                       "Column::materialize: gathering from a FOR-bitpacked data buffer requires "
                       "a dense (uncompressed) position list",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(validity_.empty(),
                       "Column::materialize: a FOR-bitpacked column must not carry a validity mask",
                       NotImplementedError);
    std::size_t const width = fixed_element_size(type_.type_id());
    DBCOMPILER_EXPECTS(width == 4 || width == 8,
                       "Column::materialize: FOR-bitpack decode supports only 4-byte and 8-byte "
                       "elements",
                       NotImplementedError);
    CompressionMetadata const data_meta = data_.slot(0).metadata;
    auto data_storage =
      std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_) * width, stream, mr);
    auto decode_gather = [&](auto* output) {
      {
        detail::launch_gather_decode_bitpacked_data(data(),
                                                    data_meta.packed.min_val,
                                                    data_meta.packed.bit_width,
                                                    pos_list_->indices(),
                                                    output,
                                                    num_rows_,
                                                    stream);
      }
    };
    if (width == 4) {
      decode_gather(static_cast<int32_t*>(data_storage->data()));
    } else {
      decode_gather(static_cast<int64_t*>(data_storage->data()));
    }
    // Retarget the old buffers' deallocation onto `stream` to order it after the pending gather.
    data_.set_stream(stream);
    pos_list_->set_stream(stream);
    data_     = EncodedSequence{Buffer{std::move(data_storage)}};
    pos_list_ = nullptr;
    return;
  }

  CompressionMetadata index_meta{};
  void const* bitpacked_indices = nullptr;
  if (compressed) {
    DBCOMPILER_EXPECTS(pos_list_->spec().kind() == CodecKind::for_bitpack,
                       "Column::materialize: only FOR_BITPACK compressed position lists are "
                       "supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(data_.spec().is_plain(),
                       "Column::materialize: gathering through a compressed position list requires "
                       "an uncompressed data buffer",
                       NotImplementedError);
    index_meta        = pos_list_->metadata();
    bitpacked_indices = pos_list_->raw_data();
  }

  SizeType const* indices = compressed ? nullptr : pos_list_->indices();
  std::size_t const width = fixed_element_size(type_.type_id());

  // Gathers `num_rows_` logical rows of element type deduced from the buffer pointers.
  auto gather_rows = [&](auto const* input, auto* output) {
    if (compressed) {
      detail::launch_gather_bitpacked_indices(input,
                                              bitpacked_indices,
                                              index_meta.packed.min_val,
                                              index_meta.packed.bit_width,
                                              output,
                                              num_rows_,
                                              stream);
    } else {
      detail::launch_gather(input, indices, output, num_rows_, stream);
    }
  };

  // Gather the fixed-width data through the position list into a fresh owning buffer. For a string
  // column this gathers the 8-byte StringView words; their offsets into `varlen_` stay valid, so
  // the varlen buffer is left untouched (no copy or rebase).
  auto data_storage =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_) * width, stream, mr);
  switch (width) {
    case 1:
      gather_rows(static_cast<uint8_t const*>(data()), static_cast<uint8_t*>(data_storage->data()));
      break;
    case 4:
      gather_rows(static_cast<uint32_t const*>(data()),
                  static_cast<uint32_t*>(data_storage->data()));
      break;
    case 8:
      gather_rows(static_cast<uint64_t const*>(data()),
                  static_cast<uint64_t*>(data_storage->data()));
      break;
    default:
      throw NotImplementedError{
        "Column::materialize: unsupported fixed-width element size for position-list gather"};
  }

  // Validity is one byte per row. Under a position list it covers the physical entries, so gather
  // it through the same indices to bring it down to one byte per logical row.
  Buffer materialized_validity{};
  if (!validity_.empty()) {
    auto validity_storage =
      std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_), stream, mr);
    gather_rows(static_cast<uint8_t const*>(validity_.data()),
                static_cast<uint8_t*>(validity_storage->data()));
    materialized_validity = std::move(validity_storage);
  }

  // Retarget the old buffers' deallocation onto `stream` to order it after the pending gathers.
  data_.set_stream(stream);
  validity_.set_stream(stream);
  pos_list_->set_stream(stream);
  data_     = EncodedSequence{Buffer{std::move(data_storage)}};
  validity_ = std::move(materialized_validity);
  pos_list_ = nullptr;
}

}  // namespace dbcompiler
