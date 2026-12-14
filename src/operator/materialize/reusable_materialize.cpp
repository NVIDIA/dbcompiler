/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/reusable_materialize.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <algorithm>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

/**
 * Returns whether a STRING column has plain, directly indexed words and owns them, its validity
 * mask and its characters. Such a column no longer depends on the pipeline that produced it.
 */
[[nodiscard]] bool owns_dense_string_storage(Column const& column)
{
  return column.pos_list() == nullptr && column.data_spec().is_plain() && column.owns_data() &&
         (!column.has_validity_mask() || column.owns_validity()) &&
         (column.varlen_size() == 0 || column.owns_varlen());
}

}  // namespace

ReusableMaterializeSinkOperator::ReusableMaterializeSinkOperator(
  SizeType num_columns, std::vector<SizeType> string_columns)
  : num_columns_{num_columns}, string_columns_{std::move(string_columns)}
{
  for (SizeType const column_idx : string_columns_) {
    DBCOMPILER_EXPECTS(column_idx < num_columns_,
                       "ReusableMaterializeSinkOperator: string column index out of range");
  }
}

OperatorState ReusableMaterializeSinkOperator::execute(std::unique_ptr<Table> input,
                                                       std::unique_ptr<Table>& output,
                                                       cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr && input->num_columns() == num_columns_,
                     "ReusableMaterializeSinkOperator: input schema does not match its blueprint");
  // Each chunk is rewritten unlocked on the caller's stream. Only appending the finished chunk has
  // to be serialized against the other workers.
  for (SizeType column_idx = 0; column_idx < num_columns_; ++column_idx) {
    Column& column = *input->column(column_idx);
    bool const is_string_column =
      std::find(string_columns_.begin(), string_columns_.end(), column_idx) !=
      string_columns_.end();
    if (!is_string_column) {
      column.materialize(stream, mr, MaterializationTarget{AccessClass::plain, RowLayout::dense});
    } else if (!owns_dense_string_storage(column)) {
      // Compacting the characters is how a STRING column stops borrowing them. A column that
      // already owns its storage keeps it, because compacting it again is not needed for reuse.
      column.gather_varlen(stream, mr);
    }
  }

  input->own_remote_buffers(stream, mr);
  std::lock_guard<std::mutex> lock(chunks_mutex_);
  DBCOMPILER_EXPECTS(!finalized_,
                     "ReusableMaterializeSinkOperator::execute called after finalization");
  chunks_.push_back(std::move(input));
  output = nullptr;
  return OperatorState::finished;
}

void ReusableMaterializeSinkOperator::finalize([[maybe_unused]] cuda::stream_ref stream,
                                               [[maybe_unused]] rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> lock(chunks_mutex_);
  DBCOMPILER_EXPECTS(!finalized_,
                     "ReusableMaterializeSinkOperator::finalize called more than once");
  finalized_ = true;
}

SizeType ReusableMaterializeSinkOperator::num_result_chunks() const
{
  DBCOMPILER_EXPECTS(finalized_,
                     "ReusableMaterializeSinkOperator: result requested before finalization");
  return static_cast<SizeType>(chunks_.size());
}

std::unique_ptr<Table> ReusableMaterializeSinkOperator::result_chunk_view(SizeType chunk_idx) const
{
  DBCOMPILER_EXPECTS(finalized_,
                     "ReusableMaterializeSinkOperator: result requested before finalization");
  DBCOMPILER_EXPECTS(chunk_idx < chunks_.size(),
                     "ReusableMaterializeSinkOperator: result chunk index out of range");
  return chunks_[chunk_idx]->view();
}

}  // namespace dbcompiler
