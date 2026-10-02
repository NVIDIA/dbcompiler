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

#pragma once

#include "operator_blueprint.hpp"

namespace dbcompiler {

enum class ExchangePattern { broadcast, gather };

class ExchangeSinkBlueprint : public OperatorBlueprint {
 public:
  ExchangeSinkBlueprint(ExchangePattern pattern, std::vector<PipelineId> dependencies);
  bool is_pipeline_sink() const override { return true; }
  std::vector<PipelineId> execution_dependencies() const override { return dependencies_; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;

 private:
  ExchangePattern pattern_;
  std::vector<PipelineId> dependencies_;
};

class ExchangeSourceBlueprint : public OperatorBlueprint {
 public:
  explicit ExchangeSourceBlueprint(PipelineId producer) : producer_{producer} {}
  std::vector<PipelineId> execution_dependencies() const override { return {producer_}; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;

 private:
  PipelineId producer_;
};

class CollectBlueprint : public OperatorBlueprint {
 public:
  CollectBlueprint(std::vector<DataType> types, std::vector<PipelineId> dependencies);
  bool is_pipeline_sink() const override { return true; }
  bool is_result_sink() const override { return true; }
  std::vector<PipelineId> execution_dependencies() const override { return dependencies_; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;

 private:
  std::vector<DataType> types_;
  std::vector<PipelineId> dependencies_;
};

}  // namespace dbcompiler
