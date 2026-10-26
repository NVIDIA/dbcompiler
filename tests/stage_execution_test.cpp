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

#include "../src/runtime/concrete_operator_blueprints.hpp"
#include "../src/runtime/query_execution.hpp"
#include "../src/runtime/stage_completion.hpp"
#include "../src/runtime/stage_schedule.hpp"

#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <rmm/cuda_stream.hpp>

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <future>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>

namespace {
using namespace dbcompiler;
using namespace std::chrono_literals;

int current_device()
{
  int device = -1;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  return device;
}

std::unique_ptr<Table> empty_table()
{ return std::make_unique<Table>(0, std::vector<std::unique_ptr<Column>>{}); }

class TestOperator : public Operator {
 public:
  std::function<OperatorState(std::unique_ptr<Table>,
                              std::unique_ptr<Table>&,
                              cuda::stream_ref,
                              rmm::device_async_resource_ref)>
    consume;
  std::function<void(cuda::stream_ref, rmm::device_async_resource_ref)> finish;
  std::function<void()> destroy;
  std::function<void()> release;
  ~TestOperator() override
  {
    if (destroy) { destroy(); }
  }
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override
  { return consume ? consume(std::move(input), output, stream, mr) : OperatorState::finished; }
  void finalize(cuda::stream_ref stream, rmm::device_async_resource_ref mr) override
  {
    if (finish) { finish(stream, mr); }
  }
  void release_execution_state() override
  {
    if (release) { release(); }
  }
};

class EmptyResult : public TestOperator, public ResultSink {
 public:
  std::unique_ptr<Table> release_result() override { return empty_table(); }
};

using Factory = std::function<std::unique_ptr<Operator>(RunContext const&)>;
class TestBlueprint : public OperatorBlueprint {
 public:
  explicit TestBlueprint(Factory factory) : factory_{std::move(factory)} {}
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override
  { return factory_(context); }

 private:
  Factory factory_;
};

Factory empty_source = [](RunContext const&) { return std::make_unique<TestOperator>(); };

Pipeline pipeline(PipelineWidth width, Factory source, Factory sink)
{
  Pipeline result;
  result.width = width;
  result.operators.push_back(std::make_unique<TestBlueprint>(std::move(source)));
  result.operators.push_back(std::make_unique<TestBlueprint>(std::move(sink)));
  return result;
}

void append_result(std::vector<Pipeline>& pipelines, Factory source = empty_source)
{
  Pipeline final = pipeline(PipelineWidth::single, std::move(source), [](RunContext const&) {
    return std::make_unique<EmptyResult>();
  });
  for (PipelineId producer = 0; producer < pipelines.size(); ++producer) {
    final.execution_dependencies.push_back(producer);
  }
  pipelines.push_back(std::move(final));
}

TEST(RunPlacementTest, DefaultsAndRoundRobinDoNotDependOnPhysicalDeviceNumbers)
{
  std::array devices{GPUDeviceId{9}, GPUDeviceId{3}};
  RunPlacement defaults{devices, {}};
  EXPECT_EQ(defaults.num_threads, 2);
  EXPECT_EQ(defaults.num_instances, 2);
  EXPECT_EQ(defaults.num_hash_partitions, 2);
  ExecuteOptions options;
  options.gpus                = std::vector{GPUDeviceId{3}, GPUDeviceId{9}};
  options.num_instances       = 7;
  options.num_threads         = 3;
  options.num_hash_partitions = 19;
  RunPlacement placement{devices, options};
  EXPECT_EQ(placement.gpus[placement.gpu_index(0)], GPUDeviceId{3});
  EXPECT_EQ(placement.gpus[placement.gpu_index(5)], GPUDeviceId{9});
  EXPECT_EQ(placement.num_instances, 7);
  EXPECT_EQ(placement.num_threads, 3);
  EXPECT_EQ(placement.num_hash_partitions, 19);
}

TEST(RunPlacementTest, InvalidCountsAndSelectionsFailBeforeExecution)
{
  std::array devices{GPUDeviceId{0}, GPUDeviceId{1}};
  EXPECT_THROW((RunPlacement{devices, {.num_threads = 1}}), LogicError);
  EXPECT_THROW((RunPlacement{devices, {.num_threads = 0}}), LogicError);
  EXPECT_THROW((RunPlacement{devices, {.num_instances = 0}}), LogicError);
  EXPECT_THROW((RunPlacement{devices, {.num_instances = 1}}), LogicError);
  EXPECT_THROW((RunPlacement{devices, {.num_hash_partitions = 0}}), LogicError);
  for (std::vector<GPUDeviceId> const& selected : {std::vector<GPUDeviceId>{},
                                                   std::vector{GPUDeviceId{0}, GPUDeviceId{0}},
                                                   std::vector{GPUDeviceId{2}}}) {
    ExecuteOptions options;
    options.gpus = selected;
    EXPECT_THROW((RunPlacement{devices, options}), LogicError);
  }
}

TEST(StageScheduleTest, LocalDependenciesStayInAStageAndSynchronizationStartsTheNextStage)
{
  std::vector<Pipeline> pipelines(5);
  pipelines[1].execution_dependencies           = {0};
  pipelines[3].retained_provenance_dependencies = {2};
  pipelines[4].execution_dependencies           = {1, 3};
  auto stages                                   = make_stages(pipelines);
  ASSERT_EQ(stages.size(), 1);
  EXPECT_EQ(stages[0].pipelines, (std::vector<PipelineId>{0, 1, 2, 3, 4}));

  pipelines[2].execution_dependencies         = {1};
  pipelines[2].requires_global_barrier_before = true;
  stages                                      = make_stages(pipelines);
  ASSERT_EQ(stages.size(), 2);
  EXPECT_EQ(stages[0].pipelines, (std::vector<PipelineId>{0, 1}));
  EXPECT_EQ(stages[1].pipelines, (std::vector<PipelineId>{2, 3, 4}));

  pipelines[4].width = PipelineWidth::parallel;
  stages             = make_stages(pipelines);
  ASSERT_EQ(stages.size(), 3);
  EXPECT_EQ(stages[2].pipelines, (std::vector<PipelineId>{4}));

  pipelines[0].execution_dependencies = {4};
  EXPECT_THROW((void)make_stages(pipelines), LogicError);
}

TEST(StageScheduleTest, BarrierRequiresTheImmediatelyPrecedingPipeline)
{
  std::vector<Pipeline> pipelines(3);
  pipelines[2].execution_dependencies         = {0};
  pipelines[2].requires_global_barrier_before = true;

  EXPECT_THROW((void)make_stages(pipelines), LogicError);
}

TEST(StageScheduleTest, IndependentBarriersShareStages)
{
  std::vector<Pipeline> pipelines(4);
  pipelines[1].execution_dependencies         = {0};
  pipelines[1].requires_global_barrier_before = true;
  pipelines[3].execution_dependencies         = {2};
  pipelines[3].requires_global_barrier_before = true;

  std::vector<Stage> const stages = make_stages(pipelines);

  ASSERT_EQ(stages.size(), 2);
  EXPECT_EQ(stages[0].pipelines, (std::vector<PipelineId>{0, 2}));
  EXPECT_EQ(stages[1].pipelines, (std::vector<PipelineId>{1, 3}));
}

class StageExecutionTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    previous_device  = current_device();
    int device_count = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));
    if (device_count < 2) { GTEST_SKIP() << "Requires two GPUs"; }
    int gpu_0_can_access_gpu_1 = 0;
    int gpu_1_can_access_gpu_0 = 0;
    DBCOMPILER_CUDA_TRY(cudaDeviceCanAccessPeer(&gpu_0_can_access_gpu_1, 0, 1));
    DBCOMPILER_CUDA_TRY(cudaDeviceCanAccessPeer(&gpu_1_can_access_gpu_0, 1, 0));
    if (gpu_0_can_access_gpu_1 == 0 || gpu_1_can_access_gpu_0 == 0) {
      GTEST_SKIP() << "Requires two mutually peer-accessible GPUs";
    }
    GPURuntimeOptions options;
    options.pool_bytes                   = std::size_t{64} << 20;
    options.device_cache_percent_of_pool = 10;
    NumaNodeRuntimeOptions const host_options{.host_pool_bytes    = std::size_t{1} << 30,
                                              .staging_pool_bytes = std::size_t{1} << 30};
    runtimes =
      GPURuntime::create_group(std::array{GPUDeviceId{0}, GPUDeviceId{1}}, options, host_options);
    for (auto const& runtime : runtimes) {
      if (runtime->host_runtime() == nullptr) { GTEST_SKIP() << "Requires a known CPU NUMA home"; }
    }
  }
  void TearDown() override
  {
    for (auto const& runtime : runtimes) {
      runtime->synchronize();
    }
    runtimes.clear();
    DBCOMPILER_CUDA_TRY(cudaSetDevice(previous_device));
  }
  std::unique_ptr<Table> run(std::vector<Pipeline> const& pipelines,
                             Catalog const& catalog,
                             ExecuteOptions options = {})
  {
    RunPlacement placement{std::array{GPUDeviceId{0}, GPUDeviceId{1}}, options};
    std::vector<ExecutionResource> resources;
    for (GPUDeviceId device : placement.gpus) {
      auto const& runtime = runtimes[device.value];
      resources.push_back({device,
                           runtime->stream(),
                           runtime->mr(),
                           &runtime->workers(),
                           runtime->host_runtime()->cpus(),
                           {},
                           runtime->input_cache(),
                           nullptr,
                           &runtime->transport()});
    }
    auto const stages = make_stages(pipelines);
    return execute_pipeline_stages(pipelines,
                                   stages,
                                   catalog,
                                   placement,
                                   resources,
                                   runtimes.front()->topology(),
                                   ExchangeLayout::preserve);
  }
  Catalog make_input(SizeType count = 40)
  {
    Catalog catalog;
    catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
    for (SizeType partition_idx = 0; partition_idx < count; ++partition_idx) {
      auto const& runtime = runtimes[partition_idx % runtimes.size()];
      CUDADeviceGuard const guard{runtime->device()};
      auto storage = std::make_unique<rmm::device_buffer>(
        sizeof(int), runtime->stream(), runtime->host_runtime()->host_mr());
      int const value = static_cast<int>(partition_idx);
      std::memcpy(storage->data(), &value, sizeof(value));
      std::vector<std::unique_ptr<Column>> columns;
      columns.push_back(
        std::make_unique<Column>(DataType{DataType::INT32}, 1, Buffer{std::move(storage)}));
      catalog.append_partition("input", std::make_unique<Table>(1, std::move(columns)));
    }
    return catalog;
  }
  int previous_device = 0;
  std::vector<std::shared_ptr<GPURuntime>> runtimes;
};

TEST_F(StageExecutionTest, TotalThreadBudgetIncludesCallerAndWorkersStayNearTheirGPU)
{
  std::vector<int> const affinity_before = current_cpu_affinity();
  int const device_before                = current_device();
  std::thread::id const caller           = std::this_thread::get_id();
  std::array groups{WorkerGroup{&runtimes[0]->workers(), runtimes[0]->stream()},
                    WorkerGroup{&runtimes[1]->workers(), runtimes[1]->stream()}};
  for (SizeType threads : {5, 2, 7}) {
    std::mutex mutex;
    std::condition_variable ready;
    std::set<std::thread::id> observed;
    std::array<int, 2> gpu_workers{};
    ExecutionWorkers::run(groups, threads, [&](SizeType gpu_idx, SizeType, cuda::stream_ref) {
      EXPECT_EQ(current_device(), static_cast<int>(gpu_idx));
      for (int cpu : current_cpu_affinity()) {
        auto const& local = runtimes[gpu_idx]->host_runtime()->cpus();
        EXPECT_NE(std::find(local.begin(), local.end(), cpu), local.end());
      }
      std::unique_lock lock{mutex};
      observed.insert(std::this_thread::get_id());
      ++gpu_workers[gpu_idx];
      ready.notify_all();
      EXPECT_TRUE(ready.wait_for(lock, 5s, [&] { return observed.size() == threads; }));
    });
    EXPECT_EQ(observed.size(), threads);
    EXPECT_TRUE(observed.contains(caller));
    EXPECT_EQ(gpu_workers[0], (threads + 1) / 2);
    EXPECT_EQ(gpu_workers[1], threads / 2);
    EXPECT_EQ(current_cpu_affinity(), affinity_before);
    EXPECT_EQ(current_device(), device_before);
  }
}

TEST_F(StageExecutionTest, ReusedWorkersFollowTheCurrentCallersAllowedCPUs)
{
  std::vector<int> const original = current_cpu_affinity();
  std::array one{WorkerGroup{&runtimes[0]->workers(), runtimes[0]->stream()}};
  {
    CPUAffinityGuard restricted{runtimes[0]->host_runtime()->cpus()};
    ExecutionWorkers::run(one, 4, [](SizeType, SizeType, cuda::stream_ref) {});
  }
  // The same pooled threads can now serve GPU 1 even though they inherited node 0 at creation.
  std::array both{one[0], WorkerGroup{&runtimes[1]->workers(), runtimes[1]->stream()}};
  EXPECT_NO_THROW(ExecutionWorkers::run(both, 4, [&](SizeType gpu_idx, SizeType, cuda::stream_ref) {
    EXPECT_EQ(current_device(), static_cast<int>(gpu_idx));
    for (int cpu : current_cpu_affinity()) {
      auto const& nearby = runtimes[gpu_idx]->host_runtime()->cpus();
      EXPECT_NE(std::find(nearby.begin(), nearby.end(), cpu), nearby.end());
      EXPECT_NE(std::find(original.begin(), original.end(), cpu), original.end());
    }
  }));
  EXPECT_EQ(current_cpu_affinity(), original);
}

TEST_F(StageExecutionTest, SharedNUMAScansCoverInputOnceAcrossWidthsAndRepeatedRuns)
{
  Catalog catalog = make_input();
  std::mutex mutex;
  std::vector<int> values;
  std::set<std::pair<PipelineId, SizeType>> created;
  std::set<std::pair<PipelineId, SizeType>> finalized;
  std::set<void*> operator_states;
  auto factory = [&](RunContext const& context) {
    auto sink = std::make_unique<TestOperator>();
    EXPECT_TRUE(operator_states.insert(sink.get()).second);
    auto const identity = std::pair{context.endpoint.pipeline, context.endpoint.instance};
    created.insert(identity);
    GPUDeviceId const device{current_device()};
    sink->consume = [&, device](std::unique_ptr<Table> input, auto&, auto, auto) {
      EXPECT_EQ(current_device(), device.value);
      EXPECT_EQ(input->column(0)->data_sequence().slot(0).buffer.location().numa_node_id(),
                runtimes[device.value]->host_runtime()->node());
      int const value = *static_cast<int const*>(input->column(0)->data());
      std::lock_guard lock{mutex};
      values.push_back(value);
      return OperatorState::finished;
    };
    sink->finish = [&, identity](auto, auto) {
      std::lock_guard lock{mutex};
      EXPECT_TRUE(finalized.insert(identity).second);
    };
    return sink;
  };
  std::vector<Pipeline> pipelines;
  // Two logical scans of the same table must each have their own shared cursor.
  for (int scan_idx = 0; scan_idx < 2; ++scan_idx) {
    Pipeline scan;
    scan.width = PipelineWidth::parallel;
    scan.operators.push_back(
      std::make_unique<TableScanBlueprint>("input", std::vector<SizeType>{0}));
    scan.operators.push_back(std::make_unique<TestBlueprint>(factory));
    pipelines.push_back(std::move(scan));
  }
  append_result(pipelines);
  for (SizeType width : {2, 6, 3}) {
    values.clear();
    created.clear();
    finalized.clear();
    operator_states.clear();
    ExecuteOptions options;
    options.num_threads   = 2;
    options.num_instances = width;
    options.gpus          = std::vector{GPUDeviceId{1}, GPUDeviceId{0}};
    auto result           = run(pipelines, catalog, options);
    EXPECT_EQ(created.size(), 2 * width);
    EXPECT_EQ(finalized, created);
    std::sort(values.begin(), values.end());
    std::vector<int> expected;
    for (int value = 0; value < 40; ++value) {
      expected.insert(expected.end(), 2, value);
    }
    EXPECT_EQ(values, expected);
  }
  if (runtimes[0]->host_runtime()->node() != runtimes[1]->host_runtime()->node()) {
    ExecuteOptions options;
    options.gpus = std::vector{GPUDeviceId{0}};
    EXPECT_THROW((void)run(pipelines, catalog, options), NotImplementedError);
  }
}

TEST_F(StageExecutionTest, MoreInstancesThanThreadsTakeTurnsAtChunkBoundaries)
{
  std::vector<SizeType> order;
  std::set<SizeType> finished;
  std::vector<Pipeline> pipelines;
  pipelines.push_back(pipeline(
    PipelineWidth::parallel,
    [&](RunContext const& context) {
      EXPECT_EQ(context.num_instances, 4);
      EXPECT_EQ(context.num_hash_partitions, 17);
      auto source             = std::make_unique<TestOperator>();
      auto remaining          = std::make_shared<int>(3);
      SizeType const instance = context.endpoint.instance;
      source->consume         = [&, remaining, instance](auto, auto& output, auto, auto) {
        order.push_back(instance);
        output = empty_table();
        return --*remaining == 0 ? OperatorState::finished : OperatorState::has_more_output;
      };
      source->finish = [&, instance](auto, auto) { EXPECT_TRUE(finished.insert(instance).second); };
      return source;
    },
    empty_source));
  append_result(pipelines);
  ExecuteOptions options;
  options.gpus                = std::vector{GPUDeviceId{1}};
  options.num_instances       = 4;
  options.num_hash_partitions = 17;
  options.num_threads         = 1;
  auto result                 = run(pipelines, Catalog{}, options);
  EXPECT_EQ(order, (std::vector<SizeType>{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}));
  EXPECT_EQ(finished.size(), 4);
}

TEST_F(StageExecutionTest, SingleThreadFastPathUsesCallerAndRuntimeStream)
{
  std::thread::id const caller       = std::this_thread::get_id();
  cudaStream_t const expected_stream = runtimes[0]->stream().get();
  int source_calls                   = 0;
  int finalizations                  = 0;
  std::vector<Pipeline> pipelines;
  pipelines.push_back(pipeline(
    PipelineWidth::parallel,
    [&](RunContext const&) {
      auto source     = std::make_unique<TestOperator>();
      source->consume = [&](auto, auto&, cuda::stream_ref stream, auto) {
        EXPECT_EQ(std::this_thread::get_id(), caller);
        EXPECT_EQ(stream.get(), expected_stream);
        ++source_calls;
        return OperatorState::finished;
      };
      source->finish = [&](cuda::stream_ref stream, auto) {
        EXPECT_EQ(std::this_thread::get_id(), caller);
        EXPECT_EQ(stream.get(), expected_stream);
        ++finalizations;
      };
      return source;
    },
    [&](RunContext const&) {
      auto sink    = std::make_unique<TestOperator>();
      sink->finish = [&](cuda::stream_ref stream, auto) {
        EXPECT_EQ(std::this_thread::get_id(), caller);
        EXPECT_EQ(stream.get(), expected_stream);
        ++finalizations;
      };
      return sink;
    }));
  append_result(pipelines);
  ExecuteOptions options;
  options.gpus          = std::vector{GPUDeviceId{0}};
  options.num_instances = 1;
  options.num_threads   = 1;
  EXPECT_NO_THROW((void)run(pipelines, Catalog{}, options));
  EXPECT_EQ(source_calls, 1);
  EXPECT_EQ(finalizations, 2);
}

// The callback performs no CUDA calls. An explicit host gate makes late GPU completion observable.
class CompletionGate {
 public:
  void enqueue(cuda::stream_ref stream)
  {
    DBCOMPILER_CUDA_TRY(cudaLaunchHostFunc(
      stream.get(),
      [](void* pointer) {
        auto& gate = *static_cast<CompletionGate*>(pointer);
        std::unique_lock lock{gate.mutex};
        gate.started = true;
        gate.condition.notify_all();
        gate.condition.wait(lock, [&] { return gate.open; });
        gate.finished = true;
      },
      this));
  }
  bool wait_started()
  {
    std::unique_lock lock{mutex};
    return condition.wait_for(lock, 5s, [&] { return started; });
  }
  void release()
  {
    std::lock_guard lock{mutex};
    open = true;
    condition.notify_all();
  }
  std::atomic<bool> finished{false};

 private:
  std::mutex mutex;
  std::condition_variable condition;
  bool started = false;
  bool open    = false;
};

TEST_F(StageExecutionTest, GPUsAdvanceThroughLocalPipelinesIndependently)
{
  CompletionGate gate;
  std::mutex progress_mutex;
  std::condition_variable progress;
  std::array<bool, 2> consumer_constructed{};
  std::vector<Pipeline> pipelines;
  pipelines.push_back(pipeline(
    PipelineWidth::parallel,
    [&](RunContext const& context) {
      auto source = std::make_unique<TestOperator>();
      if (context.endpoint.instance == 1) {
        source->consume = [&](auto, auto&, auto stream, auto) {
          gate.enqueue(stream);
          return OperatorState::finished;
        };
      }
      return source;
    },
    empty_source));
  pipelines.push_back(pipeline(
    PipelineWidth::parallel,
    [&](RunContext const& context) {
      SizeType const instance = context.endpoint.instance;
      EXPECT_NO_THROW((void)context.get_pipeline_endpoint(0));
      {
        std::lock_guard const lock{progress_mutex};
        consumer_constructed[instance] = true;
      }
      progress.notify_all();
      return std::make_unique<TestOperator>();
    },
    empty_source));
  pipelines[1].execution_dependencies = {0};
  append_result(pipelines);

  auto execution = std::async(std::launch::async, [&] { return run(pipelines, Catalog{}); });
  bool const gate_started = gate.wait_started();
  EXPECT_TRUE(gate_started);
  bool fast_gpu_advanced = false;
  bool slow_gpu_advanced = false;
  if (gate_started) {
    std::unique_lock lock{progress_mutex};
    fast_gpu_advanced = progress.wait_for(lock, 5s, [&] { return consumer_constructed[0]; });
    slow_gpu_advanced = consumer_constructed[1];
  }
  EXPECT_TRUE(fast_gpu_advanced);
  EXPECT_FALSE(slow_gpu_advanced);
  gate.release();
  EXPECT_NO_THROW((void)execution.get());
  EXPECT_TRUE(consumer_constructed[1]);
}

TEST_F(StageExecutionTest, WorkerFinalizationAndOffStreamCopiesAllHoldTheBarrier)
{
  // Exercise the same stage template with a delay in each source of asynchronous work.
  for (int phase = 0; phase < 3; ++phase) {
    CompletionGate gate;
    std::atomic<bool> consumer_constructed{false};
    std::atomic<int> destroyed{0};
    std::vector<Pipeline> pipelines;
    struct CopyState {
      rmm::cuda_stream stream;
      CUDATransferContext context{GPUDeviceId{1}, cuda::stream_ref{stream}};
      Buffer source;
      Buffer destination;
    };
    std::unique_ptr<CopyState> copy;
    {
      CUDADeviceGuard guard{GPUDeviceId{1}};
      copy              = std::make_unique<CopyState>();
      copy->source      = Buffer{std::make_unique<rmm::device_buffer>(
        sizeof(int), cuda::stream_ref{copy->stream}, runtimes[1]->mr())};
      copy->destination = Buffer{std::make_unique<rmm::device_buffer>(
        sizeof(int), cuda::stream_ref{copy->stream}, runtimes[1]->mr())};
      DBCOMPILER_CUDA_TRY(
        cudaMemsetAsync(copy->source.mutable_data(), 37, sizeof(int), copy->stream.value()));
      copy->stream.synchronize();
    }
    pipelines.push_back(pipeline(
      PipelineWidth::parallel,
      [&](RunContext const& context) {
        auto source = std::make_unique<TestOperator>();
        if (context.endpoint.instance == 1 && phase == 0) {
          source->consume = [&](auto, auto&, auto stream, auto) {
            gate.enqueue(stream);
            return OperatorState::finished;
          };
        }
        return source;
      },
      [&](RunContext const& context) {
        auto sink = std::make_unique<TestOperator>();
        if (context.endpoint.instance == 1) {
          if (phase == 1) {
            sink->finish = [&](auto stream, auto) { gate.enqueue(stream); };
          }
          if (phase == 2) {
            context.stage_completion->defer_delivery([&, completion = context.stage_completion] {
              CUDADeviceGuard guard{GPUDeviceId{1}};
              completion->register_context(copy->context);
              gate.enqueue(cuda::stream_ref{copy->stream});
              BufferCopy request{
                {{copy->source.data(), sizeof(int), copy->source.location()}, 0, sizeof(int)},
                {{copy->destination.data(), sizeof(int), copy->destination.location()},
                 0,
                 sizeof(int)}};
              runtimes[1]->transport().copy_async(std::span{&request, 1}, copy->context);
            });
          }
        }
        sink->destroy = [&, device = current_device()] {
          EXPECT_EQ(current_device(), device);
          EXPECT_TRUE(gate.finished.load());
          ++destroyed;
        };
        return sink;
      }));
    append_result(pipelines, [&](RunContext const&) {
      EXPECT_TRUE(gate.finished.load());
      consumer_constructed.store(true);
      return std::make_unique<TestOperator>();
    });
    auto execution     = std::async(std::launch::async, [&] { return run(pipelines, Catalog{}); });
    bool const started = gate.wait_started();
    EXPECT_TRUE(started);
    if (started) {
      EXPECT_EQ(execution.wait_for(20ms), std::future_status::timeout);
      EXPECT_FALSE(consumer_constructed.load());
      EXPECT_EQ(destroyed.load(), 0);
    }
    gate.release();
    EXPECT_NO_THROW(execution.get());
    EXPECT_TRUE(consumer_constructed.load());
    EXPECT_EQ(destroyed.load(), 2);
    {
      CUDADeviceGuard guard{GPUDeviceId{1}};
      if (phase == 2) {
        int value = 0;
        DBCOMPILER_CUDA_TRY(
          cudaMemcpy(&value, copy->destination.data(), sizeof(value), cudaMemcpyDeviceToHost));
        EXPECT_EQ(value, 0x25252525);
      }
      copy.reset();
    }
  }
}

TEST_F(StageExecutionTest, FailureDrainsSubmittedWorkAndDoesNotConstructConsumers)
{
  for (int failure_phase : {0, 1, 2}) {
    CompletionGate gate;
    std::atomic<bool> consumer_constructed{false};
    std::atomic<int> destroyed{0};
    std::vector<Pipeline> pipelines;
    CUDADeviceGuard guard{GPUDeviceId{1}};
    rmm::cuda_stream copy_stream;
    CUDATransferContext copy_context{GPUDeviceId{1}, cuda::stream_ref{copy_stream}};
    Factory source_factory = [&](RunContext const& context) {
      auto source = std::make_unique<TestOperator>();
      if (failure_phase == 0 && context.endpoint.instance == 1) {
        source->consume = [&](auto, auto&, auto stream, auto) -> OperatorState {
          gate.enqueue(stream);
          throw LogicError{"injected worker failure after submission"};
        };
      }
      return source;
    };
    pipelines.push_back(
      pipeline(PipelineWidth::parallel, source_factory, [&](RunContext const& context) {
        auto sink = std::make_unique<TestOperator>();
        if (context.endpoint.instance == 1 && failure_phase != 0) {
          sink->finish = [&, completion = context.stage_completion](auto stream, auto) {
            if (failure_phase == 2) {
              completion->defer_delivery([&] {
                CUDADeviceGuard copy_guard{GPUDeviceId{1}};
                gate.enqueue(cuda::stream_ref{copy_stream});
                throw LogicError{"injected delivery failure after submission"};
              });
              completion->register_context(copy_context);
            } else {
              gate.enqueue(stream);
              throw LogicError{"injected finalization failure after submission"};
            }
          };
        }
        sink->destroy = [&, device = current_device()] {
          EXPECT_TRUE(gate.finished.load());
          EXPECT_EQ(current_device(), device);
          ++destroyed;
        };
        return sink;
      }));
    append_result(pipelines, [&](RunContext const&) {
      consumer_constructed.store(true);
      return std::make_unique<TestOperator>();
    });
    auto execution     = std::async(std::launch::async, [&] { return run(pipelines, Catalog{}); });
    bool const started = gate.wait_started();
    EXPECT_TRUE(started);
    if (started) {
      EXPECT_EQ(execution.wait_for(20ms), std::future_status::timeout);
      EXPECT_EQ(destroyed.load(), 0);
      EXPECT_FALSE(consumer_constructed.load());
    }
    gate.release();
    EXPECT_THROW((void)execution.get(), LogicError);
    EXPECT_TRUE(gate.finished.load());
    EXPECT_EQ(destroyed.load(), 2);
    EXPECT_FALSE(consumer_constructed.load());
  }
  std::vector<Pipeline> healthy;
  healthy.push_back(pipeline(PipelineWidth::parallel, empty_source, empty_source));
  append_result(healthy);
  EXPECT_NO_THROW((void)run(healthy, Catalog{}));
}

TEST_F(StageExecutionTest, LifetimeCountsProtectWholeGroupsUntilBorrowingEndpointsAreDestroyed)
{
  std::vector<std::string> events;
  std::vector<Pipeline> pipelines;
  pipelines.push_back(
    pipeline(PipelineWidth::parallel, empty_source, [&](RunContext const& context) {
      auto owner              = std::make_unique<TestOperator>();
      SizeType const instance = context.endpoint.instance;
      owner->release = [&, instance] { events.push_back("partial" + std::to_string(instance)); };
      owner->destroy = [&, instance] { events.push_back("owner" + std::to_string(instance)); };
      return owner;
    }));
  pipelines.push_back(pipeline(
    PipelineWidth::parallel,
    [&](RunContext const& context) {
      EXPECT_EQ(context.pipeline_endpoints.size(), 1);
      EXPECT_NO_THROW((void)context.get_pipeline_endpoint(0));
      return std::make_unique<TestOperator>();
    },
    [&](RunContext const& context) {
      auto borrower           = std::make_unique<TestOperator>();
      SizeType const instance = context.endpoint.instance;
      borrower->destroy       = [&, instance] {
        events.push_back("borrower" + std::to_string(instance));
      };
      return borrower;
    }));
  pipelines[1].execution_dependencies           = {0};
  pipelines[1].retained_provenance_dependencies = {0};
  Pipeline final                                = pipeline(
    PipelineWidth::single,
    [&](RunContext const&) {
      EXPECT_EQ(events, (std::vector<std::string>{"partial0", "partial1", "partial2", "partial3"}));
      return std::make_unique<TestOperator>();
    },
    [](RunContext const&) { return std::make_unique<EmptyResult>(); });
  final.execution_dependencies = {1};
  pipelines.push_back(std::move(final));
  auto result = run(pipelines, Catalog{}, {.num_threads = 2, .num_instances = 4});
  EXPECT_EQ(events,
            (std::vector<std::string>{"partial0",
                                      "partial1",
                                      "partial2",
                                      "partial3",
                                      "borrower0",
                                      "borrower1",
                                      "borrower2",
                                      "borrower3",
                                      "owner0",
                                      "owner1",
                                      "owner2",
                                      "owner3"}));
}

class RetainedChunks : public TestOperator {
 public:
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>&,
                        cuda::stream_ref,
                        rmm::device_async_resource_ref) override
  {
    std::lock_guard lock{mutex};
    chunks.push_back(std::move(input));
    return OperatorState::finished;
  }
  std::mutex mutex;
  std::vector<std::unique_ptr<Table>> chunks;
};

TEST_F(StageExecutionTest, CachePinsProtectBorrowedChunksAcrossAllInstancesAndReleaseAfterUse)
{
  Catalog catalog     = make_input();
  auto check_all_pins = [&] {
    SizeType entries = 0;
    for (auto const& runtime : runtimes) {
      CUDADeviceGuard guard{runtime->device()};
      entries += runtime->cache_stats().num_entries;
      EXPECT_FALSE(runtime->input_cache()->handle_allocation_failure(1));
    }
    EXPECT_EQ(entries, 40);
  };
  auto check_local_pins = [&] {
    int const device = current_device();
    EXPECT_EQ(runtimes[device]->cache_stats().num_entries, 20);
    EXPECT_FALSE(runtimes[device]->input_cache()->handle_allocation_failure(1));
  };
  std::vector<Pipeline> pipelines;
  Pipeline scan;
  scan.width          = PipelineWidth::parallel;
  auto scan_blueprint = std::make_unique<TableScanBlueprint>(
    "input", std::vector<SizeType>{0}, std::vector<BufferMask>{data_buffer});
  scan_blueprint->promote_cached_buffers(0, data_buffer, CachedBufferReleaseClass::escaping);
  scan.operators.push_back(std::move(scan_blueprint));
  scan.operators.push_back(std::make_unique<TestBlueprint>(
    [](RunContext const&) { return std::make_unique<RetainedChunks>(); }));
  pipelines.push_back(std::move(scan));
  std::vector<RetainedChunks const*> borrowers(6);
  Pipeline borrowing =
    pipeline(PipelineWidth::parallel, empty_source, [&](RunContext const& context) {
      check_local_pins();
      auto sink         = std::make_unique<RetainedChunks>();
      auto const& owner = dynamic_cast<RetainedChunks const&>(context.get_pipeline_endpoint(0));
      for (auto const& chunk : owner.chunks) {
        sink->chunks.push_back(chunk->view());
      }
      borrowers[context.endpoint.instance] = sink.get();
      return sink;
    });
  borrowing.execution_dependencies           = {0};
  borrowing.retained_provenance_dependencies = {0};
  pipelines.push_back(std::move(borrowing));
  append_result(pipelines, [&](RunContext const&) {
    check_all_pins();
    std::vector<int> values;
    for (SizeType instance = 0; instance < borrowers.size(); ++instance) {
      DBCOMPILER_EXPECTS(borrowers[instance] != nullptr, "Missing borrowing test endpoint");
      for (auto const& chunk : borrowers[instance]->chunks) {
        Buffer const& buffer = chunk->column(0)->data_sequence().slot(0).buffer;
        EXPECT_EQ(buffer.location().device_id(), GPUDeviceId{static_cast<int>(instance % 2)});
        CUDADeviceGuard guard{*buffer.location().device_id()};
        int value = -1;
        DBCOMPILER_CUDA_TRY(
          cudaMemcpy(&value, buffer.data(), sizeof(value), cudaMemcpyDeviceToHost));
        values.push_back(value);
      }
    }
    std::sort(values.begin(), values.end());
    std::vector<int> expected(40);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT_EQ(values, expected);
    return std::make_unique<TestOperator>();
  });
  auto result        = run(pipelines, catalog, {.num_threads = 4, .num_instances = 6});
  SizeType remaining = 0;
  for (auto const& runtime : runtimes) {
    CUDADeviceGuard guard{runtime->device()};
    if (runtime->cache_stats().num_entries > 0) {
      EXPECT_TRUE(runtime->input_cache()->handle_allocation_failure(1));
    }
    remaining += runtime->cache_stats().num_entries;
  }
  EXPECT_EQ(remaining, 0);
}

TEST_F(StageExecutionTest, ConstructionFailureDrainsEarlierSubmissionsBeforeDestroyingEndpoints)
{
  CompletionGate gate;
  std::atomic<bool> destroyed{false};
  std::vector<Pipeline> pipelines;
  pipelines.push_back(pipeline(
    PipelineWidth::parallel,
    [&](RunContext const& context) {
      if (context.endpoint.instance == 1) {
        gate.enqueue(context.stream);
        throw LogicError{"construction failed after GPU submission"};
      }
      return std::make_unique<TestOperator>();
    },
    [&](RunContext const&) {
      auto sink     = std::make_unique<TestOperator>();
      sink->destroy = [&] {
        EXPECT_TRUE(gate.finished.load());
        destroyed.store(true);
      };
      return sink;
    }));
  append_result(pipelines);
  auto execution     = std::async(std::launch::async, [&] { return run(pipelines, Catalog{}); });
  bool const started = gate.wait_started();
  EXPECT_TRUE(started);
  if (started) {
    EXPECT_EQ(execution.wait_for(20ms), std::future_status::timeout);
    EXPECT_FALSE(destroyed.load());
  }
  gate.release();
  EXPECT_THROW((void)execution.get(), LogicError);
  EXPECT_TRUE(destroyed.load());
}

class CheckpointFailure : public TransferContext {
 public:
  std::unique_ptr<TransferCompletion> completion() const override
  { throw LogicError{"checkpoint creation failed"}; }
  void wait_on(TransferCompletion const&) const override {}
  void synchronize() const override { ++drains; }
  mutable int drains = 0;
};

TEST(StageCompletionTest, FailedCheckpointsStillDrainEveryRegisteredContext)
{
  CheckpointFailure first;
  CheckpointFailure second;
  StageCompletion completion;
  completion.register_context(first);
  completion.register_context(first);
  completion.register_context(second);
  EXPECT_THROW(completion.wait(), LogicError);
  EXPECT_EQ(first.drains, 1);
  EXPECT_EQ(second.drains, 1);
  completion.drain();
  EXPECT_EQ(first.drains, 1);
  EXPECT_EQ(second.drains, 1);
}

TEST_F(StageExecutionTest, UnsupportedDistributionFailsBeforeAnyOperatorIsConstructed)
{
  bool constructed = false;
  std::vector<Pipeline> pipelines;
  append_result(pipelines, [&](RunContext const&) {
    constructed = true;
    return std::make_unique<TestOperator>();
  });
  EXPECT_THROW((void)run(pipelines, Catalog{}), NotImplementedError);
  EXPECT_FALSE(constructed);
  pipelines[0].width = PipelineWidth::parallel;
  EXPECT_THROW((void)run(pipelines, Catalog{}), NotImplementedError);
  EXPECT_FALSE(constructed);
}

}  // namespace
