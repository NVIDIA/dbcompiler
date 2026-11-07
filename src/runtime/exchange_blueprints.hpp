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

#include <dbcompiler/operator/shuffle.hpp>

namespace dbcompiler {

enum class BroadcastGatherMode { broadcast, gather };

class BroadcastGatherSinkBlueprint : public OperatorBlueprint {
 public:
  BroadcastGatherSinkBlueprint(BroadcastGatherMode mode, std::vector<PipelineId> dependencies);
  bool is_pipeline_sink() const override { return true; }
  std::vector<PipelineId> execution_dependencies() const override { return dependencies_; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;

  void add_to_fingerprint(Fingerprint& fingerprint) const override { fingerprint.add(mode_); }

 private:
  BroadcastGatherMode mode_;
  std::vector<PipelineId> dependencies_;
};

class ExchangeSourceBlueprint : public OperatorBlueprint {
 public:
  explicit ExchangeSourceBlueprint(PipelineId producer) : producer_{producer} {}
  std::vector<PipelineId> execution_dependencies() const override { return {producer_}; }
  std::vector<PipelineId> exchange_dependencies() const override { return {producer_}; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;

  void add_to_fingerprint(Fingerprint& fingerprint) const override { fingerprint.add(producer_); }

 private:
  PipelineId producer_;
};

class HashShuffleSinkBlueprint : public OperatorBlueprint {
 public:
  HashShuffleSinkBlueprint(NvvmSource row_hash_source,
                           SizeType tile_rows,
                           std::vector<PipelineId> dependencies);
  bool is_pipeline_sink() const override { return true; }
  CodeContainer* code_container() override { return code_.get(); }
  std::vector<PipelineId> execution_dependencies() const override { return dependencies_; }
  InputRetention input_retention(SizeType) const override { return InputRetention::none; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;

  void add_to_fingerprint(Fingerprint& fingerprint) const override { fingerprint.add(tile_rows_); }

 private:
  std::unique_ptr<HashPartitionCodeContainer> code_;
  SizeType tile_rows_;
  std::vector<PipelineId> dependencies_;
};

class SplitShuffleSinkBlueprint : public OperatorBlueprint {
 public:
  explicit SplitShuffleSinkBlueprint(std::vector<PipelineId> dependencies)
    : dependencies_{std::move(dependencies)}
  {
  }
  bool is_pipeline_sink() const override { return true; }
  std::vector<PipelineId> execution_dependencies() const override { return dependencies_; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;

  void add_to_fingerprint(Fingerprint&) const override {}

 private:
  std::vector<PipelineId> dependencies_;
};

class CollectBlueprint : public OperatorBlueprint {
 public:
  CollectBlueprint(std::vector<DataType> types, std::vector<PipelineId> dependencies);
  bool is_pipeline_sink() const override { return true; }
  bool is_result_sink() const override { return true; }
  std::vector<PipelineId> execution_dependencies() const override { return dependencies_; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;

  void add_to_fingerprint(Fingerprint& fingerprint) const override { fingerprint.add(types_); }

 private:
  std::vector<DataType> types_;
  std::vector<PipelineId> dependencies_;
};

}  // namespace dbcompiler
