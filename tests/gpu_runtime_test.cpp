/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compile_utilities.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/project.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/cluster_runtime.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/fabric_memory_resource.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>

namespace {
using namespace dbcompiler;
using dbcompiler::test::compile_plan;
using dbcompiler::test::devices_of;

int current_device()
{
  int device = -1;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  return device;
}

GPURuntimeOptions small_pool(DevicePoolKind pool_kind = DevicePoolKind::cuda_async)
{
  GPURuntimeOptions options;
  options.pool_bytes                   = 64 * 1024 * 1024;
  options.device_cache_percent_of_pool = 20;
  options.pool_kind                    = pool_kind;
  return options;
}

Catalog make_catalog(GPURuntime const& runtime)
{
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{runtime.device().value}};
  Catalog catalog;
  catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
  for (int partition_idx = 0; partition_idx < 8; ++partition_idx) {
    std::array<int32_t, 3> values{
      partition_idx + runtime.device().value, 20, -1 - runtime.device().value};
    auto storage = std::make_unique<rmm::device_buffer>(
      values.data(), sizeof(values), runtime.stream(), runtime.mr());
    runtime.stream().sync();
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(
      std::make_unique<Column>(DataType{DataType::INT32}, 3, Buffer{std::move(storage)}));
    catalog.append_partition("input", std::make_unique<Table>(3, std::move(columns)));
  }
  return catalog;
}

std::shared_ptr<PlanNode> make_plan(bool cached = false)
{
  auto scan = std::make_shared<TableScanNode>(
    "input",
    std::vector<std::string>{"value"},
    cached ? std::vector<TableScanNode::CachedColumn>{{"value", data_buffer}}
           : std::vector<TableScanNode::CachedColumn>{});
  auto value     = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto predicate = std::make_shared<BinaryExpression>(
    BinaryOperator::LESS, value, std::make_shared<LiteralExpression>(10));
  auto filter     = std::make_shared<FilterNode>(scan, predicate);
  auto expression = std::make_shared<BinaryExpression>(
    BinaryOperator::ADD, value, std::make_shared<LiteralExpression>(100));
  auto project =
    std::make_shared<ProjectNode>(filter, std::vector<ProjectNode::Projection>{expression});
  return std::make_shared<SortNode>(project, std::vector<SortNode::Key>{{0}});
}

std::vector<int32_t> read_result(std::unique_ptr<Table> result,
                                 std::shared_ptr<GPURuntime> const& runtime)
{
  EXPECT_EQ(result->column(0)->data_location(), MemoryLocation::device(runtime->device()));
  int const caller_device = current_device();
  auto converted          = to_cudf(std::move(result), *runtime);
  EXPECT_EQ(current_device(), caller_device);
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{runtime->device().value}};
  std::vector<int32_t> values(converted->num_rows());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(values.data(),
                                      converted->view().column(0).data<int32_t>(),
                                      values.size() * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost,
                                      runtime->stream().get()));
  runtime->synchronize();
  return values;
}

std::vector<int32_t> expected_result(int device)
{
  std::vector<int32_t> values(8, 99 - device);
  for (int value = 0; value < 8; ++value) {
    values.push_back(100 + value + device);
  }
  return values;
}

class GPURuntimeTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    initial_device_ = current_device();
    int count       = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&count));
    if (count < 2) { GTEST_SKIP() << "Requires two identical peer-accessible GPUs"; }
    runtimes_ = GPURuntime::create_group(std::array{GPUDeviceId{0}, GPUDeviceId{1}}, small_pool());
    for (auto const& runtime : runtimes_) {
      catalogs_.push_back(make_catalog(*runtime));
    }
    EXPECT_EQ(current_device(), initial_device_);
  }

  void TearDown() override
  {
    for (auto const& runtime : runtimes_) {
      runtime->clear_input_cache();
    }
    catalogs_.clear();
    runtimes_.clear();
    DBCOMPILER_CUDA_TRY(cudaSetDevice(initial_device_));
  }

  int initial_device_ = 0;
  std::vector<std::shared_ptr<GPURuntime>> runtimes_;
  std::vector<Catalog> catalogs_;
};

TEST(GPURuntimeAllocatorTest, CacheBudgetSelectsPoolUnlessExplicitlyOverridden)
{
  for (int cache_percent : {0, 20}) {
    for (DevicePoolKind pool_kind :
         {DevicePoolKind::automatic, DevicePoolKind::cuda_async, DevicePoolKind::rmm}) {
      SCOPED_TRACE(cache_percent);
      SCOPED_TRACE(pool_kind == DevicePoolKind::automatic ? "automatic"
                   : pool_kind == DevicePoolKind::rmm     ? "RMM"
                                                          : "CUDA async");
      GPURuntimeOptions options;
      options.pool_bytes                   = 64 * 1024 * 1024;
      options.device_cache_percent_of_pool = cache_percent;
      options.pool_kind                    = pool_kind;
      GPURuntime runtime{GPUDeviceId{current_device()}, options, nullptr};
      rmm::device_buffer buffer{1024, runtime.stream(), runtime.mr()};
      runtime.stream().sync();
      // CUDA pool allocations expose their pool handle. RMM suballocates cudaMalloc storage.
      CUmemoryPool pool = nullptr;
      ASSERT_EQ(
        cuPointerGetAttribute(
          &pool, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, reinterpret_cast<CUdeviceptr>(buffer.data())),
        CUDA_SUCCESS);
      bool const expected_rmm = pool_kind == DevicePoolKind::rmm ||
                                (pool_kind == DevicePoolKind::automatic && cache_percent == 0);
      EXPECT_EQ(pool == nullptr, expected_rmm);
    }
  }
}

TEST(GPURuntimeRetirementTest, RetiredRuntimeRefusesEveryLaterQuerySlot)
{
  std::vector<std::shared_ptr<GPURuntime>> const runtimes =
    GPURuntime::create_group(std::array{GPUDeviceId{current_device()}}, small_pool());
  GPURuntime& runtime       = *runtimes.front();
  Catalog const catalog     = make_catalog(runtime);
  CompiledQuery const query = compile_plan(*make_plan(), catalog);
  std::future<void> waiter;
  {
    // A failed run retires its runtime while it still holds the query slot. A caller that was
    // already waiting for the slot must be refused too.
    std::unique_lock<std::mutex> const slot = runtime.acquire_execution();
    waiter = std::async(std::launch::async, [&runtime] { (void)runtime.acquire_execution(); });
    runtime.retire("injected failure");
    runtime.retire("later failure");
  }
  auto const expect_retired = [](auto const& action) {
    try {
      action();
      ADD_FAILURE() << "A retired runtime took more work";
    } catch (ClusterError const& error) {
      std::string const message = error.what();
      EXPECT_NE(message.find("injected failure"), std::string::npos) << message;
      EXPECT_EQ(message.find("later failure"), std::string::npos) << message;
    }
  };
  expect_retired([&] { waiter.get(); });
  expect_retired([&] { (void)runtime.acquire_execution(); });
  expect_retired([&] { (void)query.execute(catalog, runtimes, {.num_threads = 1}); });
  // Work that does not take the query slot, such as draining the runtime, still runs.
  runtime.synchronize();
}

TEST_F(GPURuntimeTest, AlternatingExecutionsUseLocalInput)
{
  DBCOMPILER_CUDA_TRY(cudaSetDevice(1));
  CompiledQuery query = compile_plan(*make_plan(), catalogs_[0], runtimes_);
  EXPECT_EQ(current_device(), 1);
  for (int run = 0; run < 6; ++run) {
    int const device = run % 2;
    DBCOMPILER_CUDA_TRY(cudaSetDevice(1 - device));
    auto result = query.execute(catalogs_[device], *runtimes_[device], {.num_threads = 4});
    EXPECT_EQ(current_device(), 1 - device);
    EXPECT_EQ(read_result(std::move(result), runtimes_[device]), expected_result(device));
    EXPECT_EQ(current_device(), 1 - device);
  }
}

TEST_F(GPURuntimeTest, SameCompiledQueryExecutesConcurrentlyOnDifferentGPUs)
{
  CompiledQuery query = compile_plan(*make_plan(), catalogs_[0], runtimes_);
  std::array<std::future<std::vector<int32_t>>, 2> runs;
  for (int device = 0; device < 2; ++device) {
    runs[device] = std::async(std::launch::async, [&, device] {
      DBCOMPILER_CUDA_TRY(cudaSetDevice(1 - device));
      auto result = query.execute(catalogs_[device], *runtimes_[device], {.num_threads = 4});
      EXPECT_EQ(current_device(), 1 - device);
      return read_result(std::move(result), runtimes_[device]);
    });
  }
  for (int device = 0; device < 2; ++device) {
    EXPECT_EQ(runs[device].get(), expected_result(device));
  }
}

TEST_F(GPURuntimeTest, GroupedAggregationUsesPreparedKernelsOnBothGPUs)
{
  auto scan      = std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"});
  auto value     = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto aggregate = std::make_shared<AggregationNode>(
    scan,
    nullptr,
    std::vector<AggregationNode::Aggregate>{{value, AggregationNode::AggregateFunction::SUM}},
    std::vector<std::shared_ptr<Expression const>>{value},
    AggregationNode::Tuning{});
  SortNode plan{aggregate, std::vector<SortNode::Key>{{0}}};
  CompiledQuery query = compile_plan(plan, catalogs_[0], runtimes_);
  for (int device = 0; device < 2; ++device) {
    auto result    = query.execute(catalogs_[device], *runtimes_[device], {.num_threads = 4});
    auto converted = to_cudf(std::move(result), *runtimes_[device]);
    ASSERT_EQ(converted->num_rows(), 10);
    rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{device}};
    std::vector<int32_t> keys(10);
    std::vector<int64_t> sums(10);
    DBCOMPILER_CUDA_TRY(cudaMemcpy(keys.data(),
                                   converted->view().column(0).data<int32_t>(),
                                   keys.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost));
    DBCOMPILER_CUDA_TRY(cudaMemcpy(sums.data(),
                                   converted->view().column(1).data<int64_t>(),
                                   sums.size() * sizeof(int64_t),
                                   cudaMemcpyDeviceToHost));
    EXPECT_EQ(keys.front(), -1 - device);
    EXPECT_EQ(sums.front(), 8 * (-1 - device));
    EXPECT_EQ(keys.back(), 20);
    EXPECT_EQ(sums.back(), 160);
    for (int key_idx = 1; key_idx < 9; ++key_idx) {
      EXPECT_EQ(keys[key_idx], key_idx - 1 + device);
      EXPECT_EQ(sums[key_idx], keys[key_idx]);
    }
  }
}

TEST_F(GPURuntimeTest, LegacyExecutionRetiresCacheWorkerStreams)
{
  CUDADeviceGuard const guard{GPUDeviceId{1}};
  auto runtime =
    std::make_shared<GPURuntime>(GPUDeviceId{1}, small_pool(), runtimes_[1]->host_runtime());
  if (runtime->host_runtime() == nullptr) { GTEST_SKIP() << "Requires a known CPU NUMA home"; }
  // Host input populates the cache. Input already on the executing GPU bypasses it, even when
  // allocated by another resource. Cached frees must use a live stream after worker teardown.
  Catalog catalog;
  catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
  for (auto const& partition : catalogs_[1].get_partitions("input")) {
    catalog.append_partition(
      "input", partition->copy(runtime->stream(), runtime->host_runtime()->host_mr()));
  }
  runtime->synchronize();
  CompiledQuery query = compile_plan(*make_plan(true), catalog);
  ExecuteOptions options;
  options.num_threads = 3;
  options.input_cache = runtime->input_cache();
  for (int run = 0; run < 3; ++run) {
    auto result = query.execute(catalog, runtime->stream(), runtime->mr(), options);
    runtime->synchronize();
    EXPECT_EQ(read_result(std::move(result), runtime), expected_result(1));
  }
  EXPECT_EQ(runtime->cache_stats().misses, 8);
  EXPECT_EQ(runtime->cache_stats().hits, 16);
  runtime->clear_input_cache();
  runtime->synchronize();
  EXPECT_EQ(runtime->cache_stats().num_entries, 0);
}

TEST_F(GPURuntimeTest, FailureRestoresDeviceAndRuntimeRemainsUsable)
{
  CompiledQuery query = compile_plan(*make_plan(), catalogs_[0], runtimes_);
  DBCOMPILER_CUDA_TRY(cudaSetDevice(0));
  EXPECT_THROW((void)query.execute(catalogs_[0], *runtimes_[1], {.num_threads = 4}),
               NotImplementedError);
  EXPECT_EQ(current_device(), 0);
  EXPECT_THROW((void)query.execute(catalogs_[1], *runtimes_[1], {.num_threads = 0}), LogicError);
  EXPECT_EQ(current_device(), 0);
  auto missing = std::make_shared<TableScanNode>("missing", std::vector<std::string>{"value"});
  std::array second_runtime{runtimes_[1]};
  EXPECT_THROW((void)compile_plan(*missing, catalogs_[1], second_runtime), LogicError);
  EXPECT_EQ(current_device(), 0);
  EXPECT_EQ(
    read_result(query.execute(catalogs_[1], *runtimes_[1], {.num_threads = 3}), runtimes_[1]),
    expected_result(1));
}

TEST_F(GPURuntimeTest, ResultAndConvertedTableBorrowRuntimeAfterDeviceSwitch)
{
  CompiledQuery query                 = compile_plan(*make_plan(), catalogs_[1], runtimes_);
  std::shared_ptr<GPURuntime> runtime = runtimes_[1];
  auto result                         = query.execute(catalogs_[1], *runtime, {.num_threads = 4});
  std::weak_ptr<GPURuntime> weak_runtime = runtime;
  catalogs_.clear();
  runtimes_.clear();
  EXPECT_EQ(weak_runtime.use_count(), 1);
  DBCOMPILER_CUDA_TRY(cudaSetDevice(0));
  ASSERT_FALSE(weak_runtime.expired());
  auto converted = to_cudf(std::move(result), *runtime);
  EXPECT_EQ(weak_runtime.use_count(), 1);
  ASSERT_FALSE(weak_runtime.expired());
  EXPECT_EQ(current_device(), 0);
  EXPECT_EQ(converted->num_rows(), 16);
  EXPECT_EQ(pointer_memory_location(converted->view().column(0).head()),
            MemoryLocation::device(GPUDeviceId{1}));
  converted.reset();
  runtime.reset();
  EXPECT_TRUE(weak_runtime.expired());
  EXPECT_EQ(current_device(), 0);
}

TEST_F(GPURuntimeTest, AnotherGPUProgressesWhileOneRuntimeIsOccupied)
{
  CompiledQuery query = compile_plan(*make_plan(), catalogs_[0], runtimes_);
  auto occupied       = runtimes_[0]->acquire_execution();
  auto run            = std::async(std::launch::async, [&] {
    return query.execute(catalogs_[1], *runtimes_[1], {.num_threads = 3});
  });
  EXPECT_EQ(run.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  occupied.unlock();
  EXPECT_EQ(read_result(run.get(), runtimes_[1]), expected_result(1));
}

// A rendezvous proves worker calls overlap within a GPU and across GPU teams. A timeout reports
// serialization instead of hanging the test if a global execution lock is accidentally restored.
struct Rendezvous {
  std::mutex mutex;
  std::condition_variable ready;
  int arrived = 0;
};

class ConcurrentSource : public Operator {
 public:
  ConcurrentSource(Rendezvous& rendezvous, int device) : rendezvous_{rendezvous}, device_{device} {}
  OperatorState execute(std::unique_ptr<Table>,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override
  {
    CUcontext context{};
    DBCOMPILER_CU_TRY(cuCtxGetCurrent(&context));
    EXPECT_NE(context, nullptr);
    EXPECT_EQ(current_device(), device_);
    {
      std::unique_lock<std::mutex> lock(rendezvous_.mutex);
      streams_.insert(stream.get());
      ++rendezvous_.arrived;
      rendezvous_.ready.notify_all();
      if (!rendezvous_.ready.wait_for(
            lock, std::chrono::seconds(10), [&] { return rendezvous_.arrived == 6; })) {
        throw std::runtime_error("Workers on two GPUs did not run concurrently");
      }
    }
    auto storage = std::make_unique<rmm::device_buffer>(sizeof(int32_t), stream, mr);
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(storage->data(), device_, sizeof(int32_t), stream.get()));
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(
      std::make_unique<Column>(DataType{DataType::INT32}, 1, Buffer{std::move(storage)}));
    output = std::make_unique<Table>(1, std::move(columns));
    return OperatorState::finished;
  }
  std::set<cudaStream_t> streams_;

 private:
  Rendezvous& rendezvous_;
  int device_;
};

class CountingSink : public Operator {
 public:
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>&,
                        cuda::stream_ref,
                        rmm::device_async_resource_ref) override
  {
    rows.fetch_add(input->num_rows());
    return OperatorState::finished;
  }
  void finalize(cuda::stream_ref, rmm::device_async_resource_ref) override
  {
    finalized_device = current_device();
    ++finalized;
  }
  std::atomic<int> rows{0};
  int finalized        = 0;
  int finalized_device = -1;
};

TEST_F(GPURuntimeTest, ThreeWorkersPerGPUUseSixConcurrentStreams)
{
  Rendezvous rendezvous;
  std::array<std::future<void>, 2> runs;
  for (int device = 0; device < 2; ++device) {
    runs[device] = std::async(std::launch::async, [&, device] {
      CUDADeviceGuard const caller_guard{GPUDeviceId{1 - device}};
      ConcurrentSource source{rendezvous, device};
      CountingSink sink;
      std::array<Operator*, 2> pipeline{&source, &sink};
      auto execution = runtimes_[device]->acquire_execution();
      runtimes_[device]->workers().execute(
        pipeline, 3, runtimes_[device]->stream(), runtimes_[device]->mr());
      EXPECT_EQ(source.streams_.size(), 3);
      EXPECT_EQ(sink.rows.load(), 3);
      EXPECT_EQ(sink.finalized, 1);
      EXPECT_EQ(sink.finalized_device, device);
      EXPECT_EQ(current_device(), 1 - device);
    });
  }
  for (auto& run : runs) {
    EXPECT_NO_THROW(run.get());
  }
}

class ThrowingSource : public Operator {
 public:
  OperatorState execute(std::unique_ptr<Table>,
                        std::unique_ptr<Table>&,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override
  {
    rmm::device_buffer storage{4096, stream, mr};
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(storage.data(), 1, storage.size(), stream.get()));
    DBCOMPILER_CUDA_TRY(cudaLaunchHostFunc(
      stream.get(),
      [](void* state) { static_cast<std::atomic<int>*>(state)->fetch_add(1); },
      &completed));
    throw std::runtime_error("Injected worker failure");
  }
  std::atomic<int> completed{0};
};

TEST_F(GPURuntimeTest, FailedWorkersDrainSubmittedWorkAndCanRunAgain)
{
  DBCOMPILER_CUDA_TRY(cudaSetDevice(0));
  for (int run = 0; run < 3; ++run) {
    ThrowingSource source;
    CountingSink sink;
    std::array<Operator*, 2> pipeline{&source, &sink};
    EXPECT_THROW(
      runtimes_[1]->workers().execute(pipeline, 4, runtimes_[1]->stream(), runtimes_[1]->mr()),
      std::runtime_error);
    EXPECT_EQ(source.completed.load(), 4);
    EXPECT_EQ(sink.finalized, 0);
    EXPECT_EQ(current_device(), 0);
  }
  CompiledQuery query = compile_plan(*make_plan(), catalogs_[0], runtimes_);
  EXPECT_EQ(
    read_result(query.execute(catalogs_[1], *runtimes_[1], {.num_threads = 4}), runtimes_[1]),
    expected_result(1));
}

TEST_F(GPURuntimeTest, RepeatedConstructionAndDestructionRestoresDevice)
{
  DBCOMPILER_CUDA_TRY(cudaSetDevice(0));
  for (DevicePoolKind pool_kind : {DevicePoolKind::cuda_async, DevicePoolKind::rmm}) {
    for (int iteration = 0; iteration < 3; ++iteration) {
      {
        std::shared_ptr<GPURuntime> runtime =
          GPURuntime::create_group(std::array{GPUDeviceId{1}}, small_pool(pool_kind)).front();
        EXPECT_EQ(current_device(), 0);
        rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{1}};
        auto allocation =
          std::make_unique<rmm::device_buffer>(1024, runtime->stream(), runtime->mr());
        EXPECT_EQ(pointer_memory_location(allocation->data()),
                  MemoryLocation::device(GPUDeviceId{1}));
      }
      EXPECT_EQ(current_device(), 0);
    }
  }
  GPURuntimeOptions invalid            = small_pool();
  invalid.device_cache_percent_of_pool = 101;
  EXPECT_THROW((void)GPURuntime::create_group(std::array{GPUDeviceId{1}}, invalid), LogicError);
  EXPECT_EQ(current_device(), 0);
  EXPECT_THROW(
    (void)GPURuntime::create_group(std::array{GPUDeviceId{0}, GPUDeviceId{0}}, small_pool()),
    LogicError);
  EXPECT_EQ(current_device(), 0);
}

TEST_F(GPURuntimeTest, NVRTCModuleLinksOnceAndPreservesKernelAttributes)
{
  DBCOMPILER_CUDA_TRY(cudaSetDevice(0));
  NvrtcSource source{
    R"(extern "C" __global__ void fill(int* output, int value) { *output = value; })",
    "runtime_test.cu"};
  {
    LTOIRModule module{{source}, {}, {}};
    DeviceKernel kernel = module.get_kernel("fill");
    kernel.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 1024);
    EXPECT_NE(kernel.get(), nullptr);
    module.prepare(GPUDeviceId{1});
    module.prepare(GPUDeviceId{1});
    EXPECT_THROW(module.prepare(GPUDeviceId{-1}), LogicError);
    EXPECT_EQ(current_device(), 0);
    EXPECT_EQ(module.jit_timings().link_count, 1);
    EXPECT_EQ(module.jit_timings().module_load_count, 2);
    {
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{1}};
      EXPECT_NE(kernel.get(), nullptr);
      int attribute = 0;
      DBCOMPILER_CU_TRY(cuFuncGetAttribute(
        &attribute, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kernel.get()));
      EXPECT_EQ(attribute, 1024);
      rmm::device_buffer storage{sizeof(int), runtimes_[1]->stream(), runtimes_[1]->mr()};
      void* output = storage.data();
      int value    = 42;
      void* arguments[]{&output, &value};
      DBCOMPILER_CU_TRY(cuLaunchKernel(
        kernel.get(), 1, 1, 1, 1, 1, 1, 0, runtimes_[1]->stream().get(), arguments, nullptr));
      int actual = 0;
      DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(&actual,
                                          storage.data(),
                                          sizeof(actual),
                                          cudaMemcpyDeviceToHost,
                                          runtimes_[1]->stream().get()));
      runtimes_[1]->synchronize();
      EXPECT_EQ(actual, value);
    }
  }
  EXPECT_EQ(current_device(), 0);
}

TEST_F(GPURuntimeTest, AsyncCompiledQueryRunsOnEveryGPU)
{
  JitCompileService service;
  DBCOMPILER_CUDA_TRY(cudaSetDevice(1));
  PendingQuery pending =
    compile_plan_async(*make_plan(), catalogs_[0], devices_of(runtimes_), service);
  EXPECT_EQ(current_device(), 1);
  while (!pending.is_ready()) {
    std::this_thread::yield();
  }
  CompiledQuery query = pending.get();
  EXPECT_EQ(current_device(), 1);
  for (int device = 0; device < 2; ++device) {
    auto result = query.execute(catalogs_[device], *runtimes_[device], {.num_threads = 4});
    EXPECT_EQ(read_result(std::move(result), runtimes_[device]), expected_result(device));
  }
}

TEST_F(GPURuntimeTest, OneServiceCompilesForPlansLedByEitherGPU)
{
  // Each submission links on its first selected GPU, so one worker serves the second GPU's context
  // and then the first GPU's.
  JitCompileService service{1};
  std::array<std::shared_ptr<GPURuntime>, 2> const second_first{runtimes_[1], runtimes_[0]};
  PendingQuery led_by_second =
    compile_plan_async(*make_plan(), catalogs_[1], devices_of(second_first), service);
  PendingQuery led_by_first =
    compile_plan_async(*make_plan(), catalogs_[0], devices_of(runtimes_), service);
  CompiledQuery const second_led = led_by_second.get();
  CompiledQuery const first_led  = led_by_first.get();
  for (CompiledQuery const* query : {&second_led, &first_led}) {
    for (int device = 0; device < 2; ++device) {
      auto result = query->execute(catalogs_[device], *runtimes_[device], {.num_threads = 4});
      EXPECT_EQ(read_result(std::move(result), runtimes_[device]), expected_result(device));
    }
  }
}

// Unlike GPURuntimeTest, these cases need only one GPU.
class SingleGPURuntimeTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    initial_device_ = current_device();
    runtimes_       = GPURuntime::create_group(std::array{GPUDeviceId{0}}, small_pool());
    catalog_.emplace(make_catalog(*runtimes_[0]));
  }

  void TearDown() override
  {
    runtimes_[0]->clear_input_cache();
    catalog_.reset();
    runtimes_.clear();
    DBCOMPILER_CUDA_TRY(cudaSetDevice(initial_device_));
  }

  int initial_device_ = 0;
  std::vector<std::shared_ptr<GPURuntime>> runtimes_;
  std::optional<Catalog> catalog_;
  JitCompileService service_;
};

TEST(GPURuntimePoolTest, FixedPoolReportsTheAllocationThatHoldsItsBuffers)
{
  GPURuntimeOptions const options = small_pool(DevicePoolKind::rmm);
  GPURuntime const fixed{GPUDeviceId{0}, options, nullptr};
  std::optional<std::span<std::byte>> const pool = fixed.pool_allocation();
  ASSERT_TRUE(pool.has_value());
  EXPECT_GE(pool->size(), options.pool_bytes);
  {
    CUDADeviceGuard const guard{fixed.device()};
    rmm::device_buffer const buffer{4096, fixed.stream(), fixed.mr()};
    auto const pool_begin   = reinterpret_cast<std::uintptr_t>(pool->data());
    auto const buffer_begin = reinterpret_cast<std::uintptr_t>(buffer.data());
    EXPECT_GE(buffer_begin, pool_begin);
    EXPECT_LE(buffer_begin + buffer.size(), pool_begin + pool->size());
  }
  fixed.synchronize();

  GPURuntime const capped{GPUDeviceId{0}, small_pool(DevicePoolKind::cuda_async), nullptr};
  EXPECT_FALSE(capped.pool_allocation().has_value());
}

// Opt in on machines with an authorized IMEX domain. Ordinary GPU CI need not have IMEX.
TEST(GPURuntimePoolTest, FabricAllocationIsExportableAndAccessibleByLocalPeers)
{
  if (std::getenv("DBCOMPILER_TEST_FABRIC") == nullptr) {
    GTEST_SKIP() << "Set DBCOMPILER_TEST_FABRIC=1 in an IMEX-enabled allocation";
  }
  int device_count = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));
  std::vector<GPUDeviceId> devices;
  for (int device_idx = 0; device_idx < device_count; ++device_idx) {
    devices.push_back(GPUDeviceId{device_idx});
  }
  auto const runtimes = GPURuntime::create_group(devices, small_pool(DevicePoolKind::rmm_fabric));
  for (auto const& runtime : runtimes) {
    CUDADeviceGuard const guard{runtime->device()};
    auto const pool = runtime->pool_allocation();
    ASSERT_TRUE(pool.has_value());
    for (GPUDeviceId reader : devices) {
      CUmemLocation location{CU_MEM_LOCATION_TYPE_DEVICE, reader.value};
      unsigned long long flags = 0;
      DBCOMPILER_CU_TRY(
        cuMemGetAccess(&flags, &location, reinterpret_cast<CUdeviceptr>(pool->data())));
      EXPECT_EQ(flags, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
    }
    CUmemGenericAllocationHandle handle{};
    DBCOMPILER_CU_TRY(cuMemRetainAllocationHandle(&handle, pool->data()));
    CUmemFabricHandle exported{};
    CUresult const export_result =
      cuMemExportToShareableHandle(&exported, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
    DBCOMPILER_CU_TRY(cuMemRelease(handle));
    DBCOMPILER_CU_TRY(export_result);
    rmm::device_buffer buffer{4096, runtime->stream(), runtime->mr()};
    EXPECT_GE(reinterpret_cast<std::uintptr_t>(buffer.data()),
              reinterpret_cast<std::uintptr_t>(pool->data()));
    EXPECT_LE(reinterpret_cast<std::uintptr_t>(buffer.data()) + buffer.size(),
              reinterpret_cast<std::uintptr_t>(pool->data()) + pool->size());
  }
  // Check non-granularity-aligned capacity, shared ownership, and VMM peer permissions.
  CUDADeviceGuard const guard{devices.front()};
  FabricMemoryResource resource{4096};
  resource.enable_access(devices);
  FabricMemoryResource copy = resource;
  void* pointer             = resource.allocate_sync(4096);
  EXPECT_THROW((void)copy.allocate_sync(1), rmm::out_of_memory);
  DBCOMPILER_CUDA_TRY(cudaMemset(pointer, 0x5a, 4096));
  DBCOMPILER_CUDA_TRY(cudaDeviceSynchronize());
  for (GPUDeviceId device : devices) {
    CUDADeviceGuard const peer_guard{device};
    std::array<unsigned char, 4096> output{};
    DBCOMPILER_CUDA_TRY(cudaMemcpy(output.data(), pointer, output.size(), cudaMemcpyDefault));
    EXPECT_TRUE(
      std::all_of(output.begin(), output.end(), [](unsigned char value) { return value == 0x5a; }));
  }
  copy.deallocate_sync(pointer, 4096);
  EXPECT_THROW((void)resource.allocate_sync(4097), rmm::out_of_memory);
  pointer = copy.allocate_sync(4096);
  resource.deallocate_sync(pointer, 4096);
}

TEST_F(SingleGPURuntimeTest, PendingQueriesCompileTogetherOnOneService)
{
  std::vector<PendingQuery> pending;
  for (int query_idx = 0; query_idx < 3; ++query_idx) {
    pending.push_back(compile_plan_async(*make_plan(), *catalog_, devices_of(runtimes_), service_));
  }
  for (PendingQuery& compiling : pending) {
    CompiledQuery query = compiling.get();
    EXPECT_TRUE(compiling.is_ready());
    EXPECT_THROW((void)compiling.get(), LogicError);
    auto result = query.execute(*catalog_, *runtimes_[0], {.num_threads = 2});
    EXPECT_EQ(read_result(std::move(result), runtimes_[0]), expected_result(0));
  }
  EXPECT_EQ(current_device(), initial_device_);
}

TEST_F(SingleGPURuntimeTest, DroppedPendingQueryWaitsAndLeavesTheServiceUsable)
{
  {
    PendingQuery dropped =
      compile_plan_async(*make_plan(), *catalog_, devices_of(runtimes_), service_);
    PendingQuery moved = std::move(dropped);
  }
  CompiledQuery reused =
    compile_plan_async(*make_plan(), *catalog_, devices_of(runtimes_), service_).get();
  EXPECT_EQ(read_result(reused.execute(*catalog_, *runtimes_[0], {.num_threads = 2}), runtimes_[0]),
            expected_result(0));
  // The synchronous overload compiles on a temporary service of its own.
  CompiledQuery query = compile_plan(*make_plan(), *catalog_, runtimes_);
  auto result         = query.execute(*catalog_, *runtimes_[0], {.num_threads = 2});
  EXPECT_EQ(read_result(std::move(result), runtimes_[0]), expected_result(0));
}

TEST(GPURuntimePoolTest, ClusterAutomaticMatchesFabricAvailability)
{
  std::array const devices{GPUDeviceId{0}};
  bool fabric_available = true;
  try {
    auto const strict = GPURuntime::create_group(devices, small_pool(DevicePoolKind::rmm_fabric));
  } catch (FabricUnavailableError const&) {
    fabric_available = false;
  }
  auto cluster =
    ClusterRuntime::create(ClusterEnvironment{}, devices, small_pool(DevicePoolKind::automatic));
  ASSERT_EQ(cluster->runtimes().size(), 1);
  auto const& runtime = cluster->runtimes().front();
  CUDADeviceGuard const guard{runtime->device()};
  auto const pool = runtime->pool_allocation();
  ASSERT_TRUE(pool.has_value());
  if (fabric_available) {
    CUmemGenericAllocationHandle handle{};
    DBCOMPILER_CU_TRY(cuMemRetainAllocationHandle(&handle, pool->data()));
    CUmemFabricHandle exported{};
    CUresult const result =
      cuMemExportToShareableHandle(&exported, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
    DBCOMPILER_CU_TRY(cuMemRelease(handle));
    EXPECT_EQ(result, CUDA_SUCCESS);
  }
  rmm::device_buffer buffer{4096, runtime->stream(), runtime->mr()};
  EXPECT_GE(reinterpret_cast<std::uintptr_t>(buffer.data()),
            reinterpret_cast<std::uintptr_t>(pool->data()));
  EXPECT_LE(reinterpret_cast<std::uintptr_t>(buffer.data()) + buffer.size(),
            reinterpret_cast<std::uintptr_t>(pool->data()) + pool->size());
}

}  // namespace
