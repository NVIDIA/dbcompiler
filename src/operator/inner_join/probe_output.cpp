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

#include "probe_output.hpp"

#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>

#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler::inner_join {

std::unique_ptr<Table> compose_probe_output(std::unique_ptr<Table> probe_input,
                                            rmm::device_uvector<SizeType> probe_indices,
                                            rmm::device_uvector<SizeType> build_indices,
                                            JoinBuildConcatenateOperator const& build,
                                            rmm::cuda_stream_view stream,
                                            rmm::device_async_resource_ref mr)
{
  SizeType const num_matched = static_cast<SizeType>(probe_indices.size());
  auto left_table =
    compose_table_pos_list(std::move(probe_input),
                           PositionList::from_device_uvector(std::move(probe_indices)),
                           stream,
                           mr);

  std::vector<SizeType> const& build_output_indices = build.build_output_column_indices();
  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(left_table->num_columns() + build_output_indices.size());
  for (auto& column : left_table->release()) {
    output_columns.push_back(std::move(column));
  }

  if (!build_output_indices.empty()) {
    Table const* concatenated_build = build.concatenated_build();
    if (concatenated_build->num_columns() == 0) {
      // An empty build may have no schema, so use its declared types for empty output columns.
      for (DataType const type : build.build_output_column_types()) {
        output_columns.push_back(std::make_unique<Column>(type, /*num_rows=*/0, Buffer{}));
      }
    } else {
      auto right_table =
        compose_table_pos_list(concatenated_build->view(build_output_indices),
                               PositionList::from_device_uvector(std::move(build_indices)),
                               stream,
                               mr);
      for (auto& column : right_table->release()) {
        output_columns.push_back(std::move(column));
      }
    }
  }

  return std::make_unique<Table>(num_matched, std::move(output_columns));
}

}  // namespace dbcompiler::inner_join
