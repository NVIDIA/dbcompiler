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

ExchangeSinkBlueprint::ExchangeSinkBlueprint(ExchangePattern pattern,
                                             std::vector<PipelineId> dependencies)
  : pattern_{pattern}, dependencies_{std::move(dependencies)}
{
}

std::unique_ptr<Operator> ExchangeSinkBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(context.exchange_runtime != nullptr && context.stage_completion != nullptr,
                     "Exchange sink requires query delivery and completion services");
  SizeType const width = pattern_ == ExchangePattern::broadcast ? context.num_instances : 1;
  std::vector<SizeType> receivers(width);
  std::iota(receivers.begin(), receivers.end(), SizeType{0});
  return std::make_unique<ExchangeSinkOperator>(context.exchange_runtime->make_publication(
    context.endpoint.pipeline, context.endpoint.instance, receivers, *context.stage_completion));
}

std::unique_ptr<Operator> ExchangeSourceBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(context.exchange_runtime != nullptr,
                     "Exchange source requires query delivery service");
  return std::make_unique<ExchangeSourceOperator>(
    context.exchange_runtime->make_input(producer_, context.endpoint.instance));
}

CollectBlueprint::CollectBlueprint(std::vector<DataType> types,
                                   std::vector<PipelineId> dependencies)
  : types_{std::move(types)}, dependencies_{std::move(dependencies)}
{
}

std::unique_ptr<Operator> CollectBlueprint::make_operator(RunContext const&) const
{ return std::make_unique<CollectOperator>(types_); }

}  // namespace dbcompiler
