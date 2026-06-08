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
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>

#include <utility>

namespace dbcompiler {

MaterializeOperator::MaterializeOperator(std::vector<SizeType> column_indices)
  : column_indices_{std::move(column_indices)}
{
}

OperatorState MaterializeOperator::execute(std::unique_ptr<Table> input,
                                           std::unique_ptr<Table>& output,
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "MaterializeOperator::execute requires non-null input");

  SizeType const num_columns = input->num_columns();
  for (SizeType const column_idx : column_indices_) {
    DBCOMPILER_EXPECTS(column_idx < num_columns,
                       "MaterializeOperator: column index out of range for input chunk");
    input->column(column_idx)->materialize(stream, mr);
  }

  output = std::move(input);
  return OperatorState::finished;
}

}  // namespace dbcompiler
