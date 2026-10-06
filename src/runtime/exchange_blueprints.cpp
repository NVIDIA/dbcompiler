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

#include "exchange_blueprints.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/exchange.hpp>

#include <numeric>
#include <utility>

namespace dbcompiler {

BroadcastGatherSinkBlueprint::BroadcastGatherSinkBlueprint(BroadcastGatherMode mode,
                                                           std::vector<PipelineId> dependencies)
  : mode_{mode}, dependencies_{std::move(dependencies)}
{
}

std::unique_ptr<Operator> BroadcastGatherSinkBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(context.exchange_runtime != nullptr && context.stage_completion != nullptr,
                     "Broadcast/gather sink requires query delivery and completion services");
  SizeType const width = mode_ == BroadcastGatherMode::broadcast ? context.num_instances : 1;
  std::vector<SizeType> receivers(width);
  std::iota(receivers.begin(), receivers.end(), SizeType{0});
  return std::make_unique<BroadcastGatherSinkOperator>(context.exchange_runtime->make_publication(
    context.endpoint.pipeline, context.endpoint.instance, receivers, *context.stage_completion));
}

std::unique_ptr<Operator> ExchangeSourceBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(context.exchange_runtime != nullptr,
                     "Exchange source requires query delivery service");
  return std::make_unique<ExchangeSourceOperator>(
    context.exchange_runtime->make_input(producer_, context.endpoint.instance));
}

HashShuffleSinkBlueprint::HashShuffleSinkBlueprint(NvvmSource row_hash_source,
                                                   SizeType tile_rows,
                                                   std::vector<PipelineId> dependencies)
  : code_{std::make_unique<HashPartitionCodeContainer>(std::move(row_hash_source))},
    tile_rows_{tile_rows},
    dependencies_{std::move(dependencies)}
{
}

std::unique_ptr<Operator> HashShuffleSinkBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(context.exchange_runtime != nullptr && context.stage_completion != nullptr,
                     "Hash shuffle sink requires query delivery and completion services");
  std::vector<SizeType> receivers(context.num_instances);
  std::iota(receivers.begin(), receivers.end(), SizeType{0});
  return std::make_unique<HashShuffleSinkOperator>(
    code_.get(),
    tile_rows_,
    context.num_hash_partitions,
    context.num_instances,
    context.exchange_runtime->make_publication(
      context.endpoint.pipeline, context.endpoint.instance, receivers, *context.stage_completion));
}

std::unique_ptr<Operator> SplitShuffleSinkBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(context.exchange_runtime != nullptr && context.stage_completion != nullptr,
                     "Split shuffle sink requires query delivery and completion services");
  std::vector<SizeType> receivers(context.num_instances);
  std::iota(receivers.begin(), receivers.end(), SizeType{0});
  return std::make_unique<SplitShuffleSinkOperator>(
    context.num_instances,
    context.exchange_runtime->make_publication(
      context.endpoint.pipeline, context.endpoint.instance, receivers, *context.stage_completion));
}

CollectBlueprint::CollectBlueprint(std::vector<DataType> types,
                                   std::vector<PipelineId> dependencies)
  : types_{std::move(types)}, dependencies_{std::move(dependencies)}
{
}

std::unique_ptr<Operator> CollectBlueprint::make_operator(RunContext const&) const
{ return std::make_unique<CollectOperator>(types_); }

}  // namespace dbcompiler
