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

PositionList::PositionList(Buffer data, SizeType count) : data_(std::move(data)), count_(count)
{
  DBCOMPILER_EXPECTS(data_.size() >= static_cast<std::size_t>(count) * sizeof(SizeType),
                     "PositionList buffer is too small for its index count");
}

std::shared_ptr<PositionList> PositionList::from_device_uvector(
  rmm::device_uvector<SizeType> indices)
{
  SizeType const count = static_cast<SizeType>(indices.size());
  return std::shared_ptr<PositionList>(
    new PositionList(Buffer{std::make_unique<rmm::device_buffer>(indices.release())}, count));
}

std::shared_ptr<PositionList> PositionList::borrow(SizeType const* data, SizeType count)
{
  return std::shared_ptr<PositionList>(
    new PositionList(Buffer{data, static_cast<std::size_t>(count) * sizeof(SizeType)}, count));
}

std::shared_ptr<PositionList> compose_pos_list(PositionList const* existing,
                                               PositionList const* map,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(existing != nullptr, "compose_pos_list expects non-null existing");
  DBCOMPILER_EXPECTS(map != nullptr, "compose_pos_list expects non-null map");

  auto const num_elements = static_cast<SizeType>(map->size());
  rmm::device_uvector<SizeType> output(num_elements, stream, mr);

  detail::launch_gather<SizeType>(
    existing->data(), map->data(), output.data(), num_elements, stream);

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
      void const* key     = existing->data();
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

void Column::materialize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  // A column without a position list is already plain.
  if (pos_list_ == nullptr) { return; }

  // Resolve a whole-column RLE blob by gather-decoding just the rows the position list names --
  // the same role the fixed-width gather below plays for an uncompressed buffer. RLE columns are
  // non-nullable, so there is no validity mask to bring down to the logical row count.
  if (data_.compression() == Compression::RLE) {
    DBCOMPILER_EXPECTS(type_.type_id() == DataType::INT64,
                       "Column::materialize: RLE decode supports only INT64 columns",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(data_.header().has_value(),
                       "Column::materialize: RLE column is missing its CodecHeader");
    unsigned int const num_runs = data_.header()->num_runs;
    auto dense =
      gather_decode_rle<int64_t>(data_.data(), num_runs, pos_list_->data(), num_rows_, stream, mr);
    data_     = Buffer{std::move(dense)};
    pos_list_ = nullptr;
    return;
  }

  SizeType const* indices = pos_list_->data();
  std::size_t const width = fixed_element_size(type_.type_id());

  // Gather the fixed-width data through the position list into a fresh owning buffer. For a string
  // column this gathers the 8-byte StringView words; their offsets into `varlen_` stay valid, so
  // the varlen buffer is left untouched (no copy or rebase).
  auto data_storage =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows_) * width, stream, mr);
  switch (width) {
    case 1:
      detail::launch_gather<uint8_t>(static_cast<uint8_t const*>(data_.data()),
                                     indices,
                                     static_cast<uint8_t*>(data_storage->data()),
                                     num_rows_,
                                     stream);
      break;
    case 4:
      detail::launch_gather<uint32_t>(static_cast<uint32_t const*>(data_.data()),
                                      indices,
                                      static_cast<uint32_t*>(data_storage->data()),
                                      num_rows_,
                                      stream);
      break;
    case 8:
      detail::launch_gather<uint64_t>(static_cast<uint64_t const*>(data_.data()),
                                      indices,
                                      static_cast<uint64_t*>(data_storage->data()),
                                      num_rows_,
                                      stream);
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
    detail::launch_gather<uint8_t>(static_cast<uint8_t const*>(validity_.data()),
                                   indices,
                                   static_cast<uint8_t*>(validity_storage->data()),
                                   num_rows_,
                                   stream);
    materialized_validity = std::move(validity_storage);
  }

  data_     = std::move(data_storage);
  validity_ = std::move(materialized_validity);
  pos_list_ = nullptr;
}

}  // namespace dbcompiler
