/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <utility>

namespace dbcompiler {

MaterializeOperator::MaterializeOperator(std::vector<BufferRelocationRequest> relocation_requests,
                                         std::vector<MaterializeRequest> materialize_requests)
  : relocation_requests_{std::move(relocation_requests)},
    materialize_requests_{std::move(materialize_requests)}
{
  for (BufferRelocationRequest const& request : relocation_requests_) {
    DBCOMPILER_EXPECTS(
      request.buffers != 0,
      "MaterializeOperator: buffer relocation request must select at least one buffer");
  }
  for (MaterializeRequest const& request : materialize_requests_) {
    // Varlen gathering requires directly indexed plain StringView data.
    DBCOMPILER_EXPECTS(
      !request.gather_varlen || (request.target.codec_access == AccessClass::plain &&
                                 request.target.row_layout == RowLayout::dense),
      "MaterializeOperator: a varlen gather needs a dense plain target");
  }
}

OperatorState MaterializeOperator::execute(std::unique_ptr<Table> input,
                                           std::unique_ptr<Table>& output,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "MaterializeOperator::execute requires a valid input table");

  SizeType const num_columns = input->num_columns();

  if (!relocation_requests_.empty()) {
    try {
      input->relocate_to_gpu(relocation_requests_, stream_device(stream), stream, mr);
    } catch (...) {
      // execute() owns input. Drain before unwinding destroys any owning source buffers.
      try {
        stream.sync();
      } catch (...) {
      }
      throw;
    }
  }

  // Then rewrite each requested column just far enough for its own consumer, allocating from `mr`.
  for (MaterializeRequest const& request : materialize_requests_) {
    DBCOMPILER_EXPECTS(
      request.column_idx < num_columns,
      "MaterializeOperator: materialize column index out of range for input chunk");
    if (request.gather_varlen) {
      // gather_varlen resolves its position list and compacts the referenced bytes in one pass.
      input->column(request.column_idx)->gather_varlen(stream, mr);
    } else {
      input->column(request.column_idx)->materialize(stream, mr, request.target);
    }
  }

  output = std::move(input);
  return OperatorState::finished;
}

}  // namespace dbcompiler
