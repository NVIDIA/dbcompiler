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

#include <algorithm>
#include <utility>

namespace dbcompiler {

MaterializeOperator::MaterializeOperator(std::vector<PreloadSpec> preload_columns,
                                         std::vector<MaterializeRequest> materialize_requests,
                                         std::vector<SizeType> gather_varlen_columns)
  : preload_columns_{std::move(preload_columns)},
    materialize_requests_{std::move(materialize_requests)},
    gather_varlen_columns_{std::move(gather_varlen_columns)}
{
  for (PreloadSpec const& spec : preload_columns_) {
    DBCOMPILER_EXPECTS(spec.buffers != 0,
                       "MaterializeOperator: preload spec must select at least one buffer");
  }
  for (SizeType const column_idx : gather_varlen_columns_) {
    // Varlen gathering requires directly indexed plain StringView data.
    bool const has_plain_request =
      std::any_of(materialize_requests_.begin(),
                  materialize_requests_.end(),
                  [column_idx](MaterializeRequest const& request) {
                    return request.column_idx == column_idx && request.target == AccessClass::plain;
                  });
    DBCOMPILER_EXPECTS(
      has_plain_request,
      "MaterializeOperator: gather-varlen column must also be materialized to plain");
  }
}

OperatorState MaterializeOperator::execute(std::unique_ptr<Table> input,
                                           std::unique_ptr<Table>& output,
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "MaterializeOperator::execute requires a valid input table");

  SizeType const num_columns = input->num_columns();

  // Preload first: stage the selected buffers of each requested column into `mr`.
  for (PreloadSpec const& spec : preload_columns_) {
    DBCOMPILER_EXPECTS(spec.column_idx < num_columns,
                       "MaterializeOperator: preload column index out of range for input chunk");
    input->column(spec.column_idx)->relocate(stream, mr, spec.buffers);
  }

  // Then rewrite each requested column just far enough for its own consumer, allocating from `mr`.
  for (MaterializeRequest const& request : materialize_requests_) {
    DBCOMPILER_EXPECTS(
      request.column_idx < num_columns,
      "MaterializeOperator: materialize column index out of range for input chunk");
    input->column(request.column_idx)->materialize(stream, mr, request.target);
  }

  // Varlen gather is deliberately separate from ordinary materialization: only explicitly
  // configured STRING columns cross an ownership boundary here.
  for (SizeType const column_idx : gather_varlen_columns_) {
    DBCOMPILER_EXPECTS(column_idx < num_columns,
                       "MaterializeOperator: gather-varlen column index out of range for input "
                       "chunk");
    input->column(column_idx)->gather_varlen(stream, mr);
  }

  output = std::move(input);
  return OperatorState::finished;
}

}  // namespace dbcompiler
