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

#include <dbcompiler/error.hpp>
#include <dbcompiler/primitive/gather.cuh>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/table.hpp>

#include <unordered_map>

namespace dbcompiler {

std::shared_ptr<rmm::device_uvector<SizeType>> compose_pos_list(
  rmm::device_uvector<SizeType> const* existing,
  rmm::device_uvector<SizeType> const* map,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(existing != nullptr, "compose_pos_list expects non-null existing");
  DBCOMPILER_EXPECTS(map != nullptr, "compose_pos_list expects non-null map");

  auto const num_elements = static_cast<SizeType>(map->size());
  auto output = std::make_shared<rmm::device_uvector<SizeType>>(num_elements, stream, mr);

  detail::launch_gather<SizeType>(
    existing->data(), map->data(), output->data(), num_elements, stream);

  return output;
}

std::unique_ptr<Table> compose_table_pos_list(
  std::unique_ptr<Table> input,
  std::shared_ptr<rmm::device_uvector<SizeType>> const& new_indices,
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
  std::unordered_map<void const*, std::shared_ptr<rmm::device_uvector<SizeType>>> cache;
  for (auto& column : columns) {
    // Compute composed position list.
    auto const& existing = column->pos_list();
    std::shared_ptr<rmm::device_uvector<SizeType>> composed;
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

}  // namespace dbcompiler
