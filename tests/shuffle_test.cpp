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

#include "../src/runtime/cuda_exchange.hpp"
#include "../src/runtime/plan_lowering.hpp"
#include "../src/runtime/query_execution.hpp"
#include "../src/runtime/stage_schedule.hpp"
#include "test_utils.hpp"

#include <dbcompiler/operator/shuffle.hpp>
#include <dbcompiler/plan/exchange.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

namespace {
using namespace dbcompiler;

struct RecordedPublicationState {
  explicit RecordedPublicationState(SizeType num_receivers) : chunks(num_receivers) {}

  std::mutex mutex;
  std::vector<std::vector<std::unique_ptr<Table>>> chunks;
  bool finished = false;
};

class RecordedPublication final : public ExchangePublication {
 public:
  explicit RecordedPublication(std::shared_ptr<RecordedPublicationState> state)
    : state_{std::move(state)}
  {
  }

  void append_to_all(std::unique_ptr<Table>) override
  { throw LogicError{"Split shuffle must use targeted publication"}; }

  void append_to(SizeType receiver, std::unique_ptr<Table> chunk) override
  {
    std::lock_guard lock{state_->mutex};
    state_->chunks.at(receiver).push_back(std::move(chunk));
  }

  void finish() override { state_->finished = true; }

 private:
  std::shared_ptr<RecordedPublicationState> state_;
};

class ShuffleTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&previous_device_));
    int count = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&count));
    if (count < 2) { GTEST_SKIP() << "Requires two peer-accessible GPUs"; }
    GPURuntimeOptions options;
    options.pool_bytes                   = std::size_t{128} << 20;
    options.device_cache_percent_of_pool = 10;
    options.host_options                 = {std::size_t{1} << 30, std::size_t{1} << 30};
    runtimes_ = GPURuntime::create_group(std::array{GPUDeviceId{0}, GPUDeviceId{1}}, options);
  }

  void TearDown() override
  {
    for (std::shared_ptr<GPURuntime> const& runtime : runtimes_) {
      runtime->synchronize();
    }
    runtimes_.clear();
    DBCOMPILER_CUDA_TRY(cudaSetDevice(previous_device_));
  }

  std::unique_ptr<Table> table(int gpu, std::vector<int> const& values, bool host = false)
  {
    std::shared_ptr<GPURuntime> const& runtime = runtimes_[gpu];
    CUDADeviceGuard guard{runtime->device()};
    std::unique_ptr<rmm::device_buffer> storage;
    if (host) {
      storage = std::make_unique<rmm::device_buffer>(
        values.size() * sizeof(int), runtime->stream(), runtime->host_runtime()->host_mr());
      std::memcpy(storage->data(), values.data(), storage->size());
    } else {
      storage = std::make_unique<rmm::device_buffer>(
        values.data(), values.size() * sizeof(int), runtime->stream(), runtime->mr());
      runtime->stream().synchronize();
    }
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(std::make_unique<Column>(
      DataType{DataType::INT32}, values.size(), Buffer{std::move(storage)}));
    return std::make_unique<Table>(values.size(), std::move(columns));
  }

  Catalog catalog()
  {
    Catalog catalog;
    catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
    for (int partition = 0; partition < 12; ++partition) {
      catalog.append_partition("input", table(partition % 2, {partition}, true));
    }
    return catalog;
  }

  std::vector<CUDAExchangeResource> delivery_resources()
  {
    std::vector<CUDAExchangeResource> resources;
    for (std::shared_ptr<GPURuntime> const& runtime : runtimes_) {
      resources.push_back(
        {runtime->device(), runtime->stream(), runtime->mr(), &runtime->transport()});
    }
    return resources;
  }

  std::unique_ptr<Table> run(std::vector<Pipeline> const& pipelines,
                             Catalog const& catalog,
                             SizeType instances,
                             SizeType hash_partitions,
                             bool borrow)
  {
    ExecuteOptions options;
    options.num_instances       = instances;
    options.num_hash_partitions = hash_partitions;
    options.num_threads         = 4;
    RunPlacement placement{std::array{GPUDeviceId{0}, GPUDeviceId{1}}, options};
    std::vector<ExecutionResource> resources;
    for (std::shared_ptr<GPURuntime> const& runtime : runtimes_) {
      resources.push_back({runtime->device(),
                           runtime->stream(),
                           runtime->mr(),
                           &runtime->workers(),
                           runtime->host_runtime()->cpus(),
                           {},
                           runtime->input_cache(),
                           nullptr,
                           &runtime->transport()});
    }
    CUDAExchangeRuntime exchange{delivery_resources(), borrow};
    return execute_pipeline_stages(pipelines,
                                   make_stages(pipelines),
                                   catalog,
                                   placement,
                                   resources,
                                   runtimes_.front()->topology(),
                                   &exchange);
  }

  std::vector<int> read(Table const& input, int gpu = 0)
  {
    CUDADeviceGuard guard{GPUDeviceId{gpu}};
    std::vector<int> values(input.num_rows());
    DBCOMPILER_CUDA_TRY(cudaMemcpy(
      values.data(), input.column(0)->data(), values.size() * sizeof(int), cudaMemcpyDefault));
    return values;
  }

  static void compile(std::vector<Pipeline> const& pipelines,
                      std::vector<std::shared_ptr<GPURuntime>> const& runtimes)
  {
    std::vector<CodeContainer*> containers;
    for (Pipeline const& pipeline : pipelines) {
      for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipeline.operators) {
        if (CodeContainer* container = blueprint->code_container()) {
          containers.push_back(container);
        }
      }
    }
    {
      // The service links on the submitting thread's current GPU.
      CUDADeviceGuard const guard{runtimes.front()->device()};
      JitCompileService service{4};
      service.submit(containers).wait();
    }
    for (CodeContainer const* container : containers) {
      for (std::shared_ptr<GPURuntime> const& runtime : runtimes) {
        container->prepare(runtime->device());
      }
    }
  }

  int previous_device_ = 0;
  std::vector<std::shared_ptr<GPURuntime>> runtimes_;
};

TEST_F(ShuffleTest, HashShufflePreservesRowsWithIndependentPartitionAndInstanceCounts)
{
  Catalog input = catalog();
  auto scan     = std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"});
  auto key      = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto shuffled = std::make_shared<ShuffleNode>(scan, HashPartitioner{{key}});
  GatherNode plan{shuffled};
  std::vector<Pipeline> pipelines = PlanLowering{input}.lower(plan);
  ASSERT_EQ(pipelines.size(), 3);
  EXPECT_EQ(pipelines[0].width, PipelineWidth::parallel);
  EXPECT_EQ(pipelines[1].width, PipelineWidth::parallel);
  EXPECT_EQ(pipelines[2].width, PipelineWidth::single);
  compile(pipelines, runtimes_);

  for (bool borrow : {true, false}) {
    std::unique_ptr<Table> result = run(pipelines, input, 4, 7, borrow);
    std::vector<int> values       = read(*result);
    std::sort(values.begin(), values.end());
    std::vector<int> expected(12);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT_EQ(values, expected);
    EXPECT_TRUE(result->column(0)->owns_data());
    EXPECT_EQ(result->column(0)->pos_list(), nullptr);
  }
}

TEST_F(ShuffleTest, SplitShuffleBalancesEveryProducerExactly)
{
  CUDADeviceGuard guard{runtimes_[0]->device()};
  auto state = std::make_shared<RecordedPublicationState>(4);
  SplitShuffleSinkOperator split{4, std::make_unique<RecordedPublication>(state)};
  std::unique_ptr<Table> output;
  EXPECT_EQ(split.execute(
              table(0, {0, 1, 2, 3, 4, 5, 6}), output, runtimes_[0]->stream(), runtimes_[0]->mr()),
            OperatorState::finished);
  EXPECT_EQ(
    split.execute(
      table(0, {7, 8, 9, 10, 11, 12, 13, 14}), output, runtimes_[0]->stream(), runtimes_[0]->mr()),
    OperatorState::finished);
  split.finalize(runtimes_[0]->stream(), runtimes_[0]->mr());
  runtimes_[0]->synchronize();
  EXPECT_TRUE(state->finished);

  std::array<SizeType, 4> const expected_counts{4, 4, 4, 3};
  int expected_value = 0;
  for (SizeType receiver = 0; receiver < expected_counts.size(); ++receiver) {
    SizeType receiver_rows = 0;
    for (std::unique_ptr<Table> const& chunk : state->chunks[receiver]) {
      receiver_rows += chunk->num_rows();
      EXPECT_TRUE(chunk->column(0)->owns_data());
      EXPECT_EQ(chunk->column(0)->pos_list(), nullptr);
      for (int value : read(*chunk)) {
        EXPECT_EQ(value, expected_value);
        ++expected_value;
      }
    }
    EXPECT_EQ(receiver_rows, expected_counts[receiver]);
  }
  EXPECT_EQ(expected_value, 15);
}

}  // namespace
