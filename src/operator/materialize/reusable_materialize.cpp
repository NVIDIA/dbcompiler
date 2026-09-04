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
#include <dbcompiler/operator/reusable_materialize.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <algorithm>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

[[nodiscard]] std::vector<SizeType> column_indices(SizeType num_columns)
{
  std::vector<SizeType> indices(num_columns);
  std::iota(indices.begin(), indices.end(), SizeType{0});
  return indices;
}

}  // namespace

ReusableMaterializeSinkOperator::ReusableMaterializeSinkOperator(
  SizeType num_columns, std::vector<SizeType> string_columns)
  : num_columns_{num_columns},
    materializer_{
      std::vector<BufferRelocationRequest>{},
      build_materialize_requests(column_indices(num_columns),
                                 MaterializationTarget{AccessClass::plain, RowLayout::dense}),
      std::move(string_columns)}
{
}

OperatorState ReusableMaterializeSinkOperator::execute(std::unique_ptr<Table> input,
                                                       std::unique_ptr<Table>& output,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr && input->num_columns() == num_columns_,
                     "ReusableMaterializeSinkOperator: input schema does not match its blueprint");
  // The materializer keeps no state across calls, so it runs unlocked on the caller's stream. Only
  // appending the finished chunk has to be serialized against the other workers.
  std::unique_ptr<Table> materialized;
  OperatorState const state = materializer_.execute(std::move(input), materialized, stream, mr);
  DBCOMPILER_EXPECTS(state == OperatorState::finished && materialized != nullptr,
                     "ReusableMaterializeSinkOperator: materializer produced no chunk");

  std::lock_guard<std::mutex> lock(chunks_mutex_);
  DBCOMPILER_EXPECTS(!finalized_,
                     "ReusableMaterializeSinkOperator::execute called after finalization");
  chunks_.push_back(std::move(materialized));
  output = nullptr;
  return OperatorState::finished;
}

void ReusableMaterializeSinkOperator::finalize([[maybe_unused]] rmm::cuda_stream_view stream,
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
