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

#include <dbcompiler/operator/string_id_mapping.hpp>
#include <dbcompiler/primitive/global_dictionary.hpp>
namespace dbcompiler {
StringIdMappingOperator::StringIdMappingOperator(std::vector<SizeType> columns,
                                                 std::vector<Column const*> dictionaries,
                                                 bool to_string)
  : columns_{std::move(columns)}, to_string_{to_string}, dictionaries_{std::move(dictionaries)}
{
}
OperatorState StringIdMappingOperator::execute(std::unique_ptr<Table> input,
                                               std::unique_ptr<Table>& output,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  SizeType const count = input->num_rows();
  auto columns         = input->release();
  for (SizeType mapping_idx = 0; mapping_idx < columns_.size(); ++mapping_idx) {
    SizeType const column_idx = columns_[mapping_idx];
    auto converted =
      to_string_ ? ids_to_strings(*columns[column_idx], *dictionaries_[mapping_idx], stream, mr)
                 : string_to_ids(*columns[column_idx], stream, mr);
    if (columns[column_idx]->pos_list()) {
      columns[column_idx]->pos_list()->order_release_after(stream);
    }
    columns[column_idx] = std::move(converted);
  }
  output = std::make_unique<Table>(count, std::move(columns));
  return OperatorState::finished;
}
}  // namespace dbcompiler
