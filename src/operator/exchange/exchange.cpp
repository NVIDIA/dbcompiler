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
#include <dbcompiler/operator/exchange.hpp>
#include <dbcompiler/primitive/concatenate.hpp>

#include <utility>

namespace dbcompiler {

BroadcastGatherSinkOperator::BroadcastGatherSinkOperator(
  std::unique_ptr<ExchangePublication> publication)
  : publication_{std::move(publication)}
{
}

OperatorState BroadcastGatherSinkOperator::execute(std::unique_ptr<Table> input,
                                                   std::unique_ptr<Table>& output,
                                                   rmm::cuda_stream_view,
                                                   rmm::device_async_resource_ref)
{
  publication_->append_to_all(std::move(input));
  output.reset();
  return OperatorState::finished;
}

void BroadcastGatherSinkOperator::finalize(rmm::cuda_stream_view, rmm::device_async_resource_ref)
{ publication_->finish(); }

ExchangeSourceOperator::ExchangeSourceOperator(std::unique_ptr<ExchangeInput> input)
  : input_{std::move(input)}
{
}

OperatorState ExchangeSourceOperator::execute(std::unique_ptr<Table>,
                                              std::unique_ptr<Table>& output,
                                              rmm::cuda_stream_view stream,
                                              rmm::device_async_resource_ref)
{
  output = input_->next(stream);
  return output ? OperatorState::has_more_output : OperatorState::finished;
}

CollectOperator::CollectOperator(std::vector<DataType> types) : types_{std::move(types)} {}

OperatorState CollectOperator::execute(std::unique_ptr<Table> input,
                                       std::unique_ptr<Table>& output,
                                       rmm::cuda_stream_view,
                                       rmm::device_async_resource_ref)
{
  std::lock_guard lock{mutex_};
  chunks_.push_back(std::move(input));
  output.reset();
  return OperatorState::finished;
}

void CollectOperator::finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  if (chunks_.empty()) {
    std::vector<std::unique_ptr<Column>> columns;
    for (DataType const& type : types_) {
      columns.push_back(std::make_unique<Column>(type, 0, Buffer{}, Buffer{}, Buffer{}));
    }
    result_ = std::make_unique<Table>(0, std::move(columns));
  } else {
    result_ = concatenate(std::move(chunks_), stream, mr);
  }
}

std::unique_ptr<Table> CollectOperator::release_result() { return std::move(result_); }

}  // namespace dbcompiler
