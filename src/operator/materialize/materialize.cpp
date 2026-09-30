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
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>

#include <algorithm>
#include <utility>

namespace dbcompiler {

MaterializeOperator::MaterializeOperator(std::vector<BufferRelocationRequest> relocation_requests,
                                         std::vector<MaterializeRequest> materialize_requests,
                                         std::vector<SizeType> gather_varlen_columns,
                                         BufferTransport const* transport)
  : relocation_requests_{std::move(relocation_requests)},
    materialize_requests_{std::move(materialize_requests)},
    gather_varlen_columns_{std::move(gather_varlen_columns)},
    transport_{transport}
{
  for (BufferRelocationRequest const& request : relocation_requests_) {
    DBCOMPILER_EXPECTS(
      request.buffers != 0,
      "MaterializeOperator: buffer relocation request must select at least one buffer");
  }
  for (SizeType const column_idx : gather_varlen_columns_) {
    // Varlen gathering requires directly indexed plain StringView data.
    bool const has_plain_request =
      std::any_of(materialize_requests_.begin(),
                  materialize_requests_.end(),
                  [column_idx](MaterializeRequest const& request) {
                    return request.column_idx == column_idx &&
                           request.target.codec_access == AccessClass::plain &&
                           request.target.row_layout == RowLayout::dense;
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

  if (!relocation_requests_.empty()) {
    CUDATransport const fallback_transport;
    CUDATransferContext const context{stream};
    BufferTransport const& transport = transport_ == nullptr ? fallback_transport : *transport_;
    try {
      input->relocate_to_gpu(
        relocation_requests_, context.device(), stream, mr, transport, context);
    } catch (...) {
      // execute() owns input. Drain before unwinding destroys any owning source buffers.
      try {
        context.synchronize();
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
    bool const gathers_varlen =
      std::find(gather_varlen_columns_.begin(), gather_varlen_columns_.end(), request.column_idx) !=
      gather_varlen_columns_.end();
    if (gathers_varlen) {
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
