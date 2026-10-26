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
#include "../src/runtime/cuda_exchange.hpp"
#include "../src/runtime/plan_lowering.hpp"
#include "../src/runtime/query_execution.hpp"
#include "../src/runtime/stage_completion.hpp"
#include "../src/runtime/stage_schedule.hpp"
#include "test_utils.hpp"

#include <dbcompiler/operator/exchange.hpp>
#include <dbcompiler/operator/shuffle.hpp>
#include <dbcompiler/plan/anti_join.hpp>
#include <dbcompiler/plan/exchange.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/inner_join.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <future>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>

namespace {
using namespace dbcompiler;
using namespace std::chrono_literals;

constexpr std::array delivery_classes{ExchangeDeliveryClass::borrow, ExchangeDeliveryClass::copy};

class ObservedExchange : public ExchangeRuntime {
 public:
  ObservedExchange(std::span<CUDAExchangeResource const> resources, ExchangeDeliveryClass delivery)
    : cuda{resources, delivery}
  {
  }
  std::unique_ptr<ExchangePublication> make_publication(ExchangeId exchange,
                                                        SizeType producer,
                                                        std::span<SizeType const> receivers,
                                                        StageCompletion& completion) override
  { return cuda.make_publication(exchange, producer, receivers, completion); }
  std::unique_ptr<ExchangeInput> make_input(ExchangeId exchange, SizeType receiver) override
  {
    ++inputs;
    if (before_input) { before_input(); }
    return cuda.make_input(exchange, receiver);
  }
  CUDAExchangeRuntime cuda;
  int inputs = 0;
  std::function<void()> before_input;
};

class ObservedTransport : public BufferTransport {
 public:
  void copy_async(std::span<BufferCopy const> copies, TransferContext const& context) const override
  {
    int const submission     = ++submissions;
    auto const& cuda_context = dynamic_cast<CUDATransferContext const&>(context);
    if (delay && submission == 1) {
      DBCOMPILER_CUDA_TRY(cudaLaunchHostFunc(
        cuda_context.stream().get(),
        [](void* state) {
          std::this_thread::sleep_for(75ms);
          static_cast<ObservedTransport*>(state)->delayed_work_finished.store(true);
        },
        const_cast<ObservedTransport*>(this)));
    }
    cuda.copy_async(copies, context);
    if (submission == fail_at) { throw LogicError{"injected exchange transfer failure"}; }
  }
  CUDATransport cuda;
  mutable std::atomic<int> submissions{0};
  mutable std::atomic<bool> delayed_work_finished{false};
  bool delay  = false;
  int fail_at = -1;
};

// Runs on the first `num_gpus` GPUs. Instances map round-robin onto them, so a one-GPU fixture
// places every instance on GPU 0, where forcing the copy class exercises the copying path.
class ExchangeFixture : public ::testing::Test {
 protected:
  explicit ExchangeFixture(int num_gpus) : num_gpus{num_gpus} {}
  void SetUp() override
  {
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&previous_device));
    int count = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&count));
    if (count < num_gpus) { GTEST_SKIP() << "Requires " << num_gpus << " peer-accessible GPUs"; }
    GPURuntimeOptions options;
    options.pool_bytes                   = std::size_t{64} << 20;
    options.device_cache_percent_of_pool = 10;
    NumaNodeRuntimeOptions const host_options{.host_pool_bytes    = std::size_t{1} << 30,
                                              .staging_pool_bytes = std::size_t{1} << 30};
    std::vector<GPUDeviceId> devices;
    for (int device = 0; device < num_gpus; ++device) {
      devices.push_back(GPUDeviceId{device});
    }
    runtimes = GPURuntime::create_group(devices, options, host_options);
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
  std::vector<CUDAExchangeResource> delivery_resources(BufferTransport const* transport = nullptr)
  {
    std::vector<CUDAExchangeResource> resources;
    for (auto const& runtime : runtimes) {
      resources.push_back(
        {runtime->device(), runtime->mr(), transport ? transport : &runtime->transport()});
    }
    return resources;
  }
  std::unique_ptr<Table> table(int gpu, std::vector<int> const& values, bool host = false)
  {
    auto const& runtime = runtimes[gpu];
    CUDADeviceGuard guard{runtime->device()};
    std::unique_ptr<rmm::device_buffer> storage;
    if (host) {
      storage = std::make_unique<rmm::device_buffer>(
        values.size() * sizeof(int), runtime->stream(), runtime->host_runtime()->host_mr());
      std::memcpy(storage->data(), values.data(), storage->size());
    } else {
      storage = std::make_unique<rmm::device_buffer>(
        values.data(), values.size() * sizeof(int), runtime->stream(), runtime->mr());
      runtime->stream().sync();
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
      catalog.append_partition("input", table(partition % num_gpus, {partition}, true));
    }
    return catalog;
  }
  std::vector<Pipeline> broadcast_gather(Catalog const& catalog,
                                         bool cached           = false,
                                         ExchangeLayout layout = ExchangeLayout::preserve)
  {
    auto scan = std::make_shared<TableScanNode>(
      "input",
      std::vector<std::string>{"value"},
      cached ? std::vector<TableScanNode::CachedColumn>{{"value", data_buffer}}
             : std::vector<TableScanNode::CachedColumn>{});
    GatherNode plan{std::make_shared<BroadcastNode>(scan)};
    return PlanLowering{catalog, layout}.lower(plan);
  }
  /// A null `exchange` makes the run build its own, choosing delivery from `delivery`.
  std::unique_ptr<Table> run(std::vector<Pipeline> const& pipelines,
                             Catalog const& catalog,
                             ExchangeRuntime* exchange,
                             SizeType instances                            = 2,
                             SizeType threads                              = 4,
                             std::optional<ExchangeDeliveryClass> delivery = std::nullopt,
                             BufferTransport const* transport              = nullptr,
                             ExchangeLayout layout = ExchangeLayout::preserve)
  {
    ExecuteOptions options;
    options.num_instances     = instances;
    options.num_threads       = threads;
    options.exchange_delivery = delivery;
    std::vector<GPUDeviceId> devices;
    for (auto const& runtime : runtimes) {
      devices.push_back(runtime->device());
    }
    RunPlacement placement{devices, options};
    std::vector<ExecutionResource> resources;
    for (auto const& runtime : runtimes) {
      resources.push_back({runtime->device(),
                           runtime->stream(),
                           runtime->mr(),
                           &runtime->workers(),
                           runtime->host_runtime()->cpus(),
                           {},
                           runtime->input_cache(),
                           nullptr,
                           transport != nullptr ? transport : &runtime->transport()});
    }
    return execute_pipeline_stages(pipelines,
                                   make_stages(pipelines),
                                   catalog,
                                   placement,
                                   resources,
                                   runtimes.front()->topology(),
                                   layout,
                                   exchange);
  }
  /// Copying receivers fill chunks on the stream passed to next(), which these tests take from
  /// the runtime, so reading synchronizes it first.
  std::vector<int> read(Table const& table, int gpu = 0)
  {
    CUDADeviceGuard guard{GPUDeviceId{gpu}};
    runtimes[gpu]->stream().sync();
    std::vector<int> values(table.num_rows());
    DBCOMPILER_CUDA_TRY(cudaMemcpy(
      values.data(), table.column(0)->data(), values.size() * sizeof(int), cudaMemcpyDefault));
    std::sort(values.begin(), values.end());
    return values;
  }
  void expect_split_ranges_alias_or_copy();
  void expect_copies_inside_consuming_stage();
  void expect_private_positions_and_rejected_copies();
  void expect_concurrent_workers_emit_every_chunk_once(ExchangeDeliveryClass delivery);
  void expect_replicated_semi_join();
  /// Copying receivers need chunks without position lists, which only dense plans guarantee.
  static ExchangeLayout layout_for(ExchangeDeliveryClass delivery)
  {
    return delivery == ExchangeDeliveryClass::copy ? ExchangeLayout::dense
                                                   : ExchangeLayout::preserve;
  }
  void compile(std::vector<Pipeline> const& pipelines)
  {
    CUDADeviceGuard const guard{GPUDeviceId{0}};
    initialize_jit_compiler();
    std::vector<CodeContainer*> code;
    for (auto const& pipeline : pipelines) {
      for (auto const& blueprint : pipeline.operators) {
        if (auto* container = blueprint->code_container()) { code.push_back(container); }
      }
    }
    JitCompileService service{4};
    service.submit(code).wait();
    for (CodeContainer const* container : code) {
      for (auto const& runtime : runtimes) {
        container->prepare(runtime->device());
      }
    }
  }
  int num_gpus;
  int previous_device = 0;
  std::vector<std::shared_ptr<GPURuntime>> runtimes;
};

class ExchangeTest : public ExchangeFixture {
 protected:
  ExchangeTest() : ExchangeFixture{2} {}
};

class SingleGPUExchangeTest : public ExchangeFixture {
 protected:
  SingleGPUExchangeTest() : ExchangeFixture{1} {}
};

TEST_F(ExchangeTest, BroadcastAndGatherResolveWidthsAndOwnTheFinalResult)
{
  Catalog input  = catalog();
  auto pipelines = broadcast_gather(input);
  ASSERT_EQ(pipelines.size(), 3);
  EXPECT_EQ(pipelines[0].width, PipelineWidth::parallel);
  EXPECT_EQ(pipelines[1].width, PipelineWidth::parallel);
  EXPECT_EQ(pipelines[2].width, PipelineWidth::single);
  EXPECT_FALSE(pipelines[0].requires_global_barrier_before);
  EXPECT_TRUE(pipelines[1].requires_global_barrier_before);
  EXPECT_TRUE(pipelines[2].requires_global_barrier_before);
  auto const stages = make_stages(pipelines);
  ASSERT_EQ(stages.size(), 3);
  EXPECT_EQ(stages[0].pipelines, (std::vector<PipelineId>{0}));
  EXPECT_EQ(stages[1].pipelines, (std::vector<PipelineId>{1}));
  EXPECT_EQ(stages[2].pipelines, (std::vector<PipelineId>{2}));
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    ObservedExchange exchange{delivery_resources(), delivery};
    std::unique_ptr<Table> result = run(pipelines, input, &exchange, 5, 2);
    EXPECT_EQ(result->num_rows(), 60);
    std::vector<int> expected;
    for (int value = 0; value < 12; ++value) {
      expected.insert(expected.end(), 5, value);
    }
    EXPECT_EQ(read(*result), expected);
    EXPECT_TRUE(result->column(0)->owns_data());
    EXPECT_EQ(result->column(0)->data_location(), MemoryLocation::device(GPUDeviceId{0}));
    EXPECT_EQ(exchange.inputs, 6);
  }
  std::unique_ptr<Table> retained = run(pipelines, input, nullptr);
  input.unregister_table("input");
  EXPECT_EQ(retained->num_rows(), 24);
  EXPECT_EQ(read(*retained).back(), 11);
}

TEST_F(ExchangeTest, BroadcastJoinAcceptsBorrowedAndOwningDeliveries)
{
  Catalog input = catalog();
  input.register_table("build", {{"key", DataType{DataType::INT32}}});
  input.append_partition("build", table(0, {1, 1, 2}, true));
  input.append_partition("build", table(1, {5, 7, 7}, true));
  auto probe = std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"});
  auto build = std::make_shared<BroadcastNode>(
    std::make_shared<TableScanNode>("build", std::vector<std::string>{"key"}));
  auto key  = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto join = std::make_shared<InnerJoinNode>(probe,
                                              build,
                                              std::vector<std::shared_ptr<Expression const>>{key},
                                              std::vector<std::shared_ptr<Expression const>>{key});
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    // The gathered join output reaches its rows through position lists, so copying needs them
    // resolved first.
    auto pipelines = PlanLowering{input, layout_for(delivery)}.lower(GatherNode{join});
    compile(pipelines);
    ObservedExchange exchange{delivery_resources(), delivery};
    auto result = run(pipelines, input, &exchange, 4, 2);
    ASSERT_EQ(result->num_columns(), 2);
    EXPECT_EQ(read(*result), (std::vector<int>{1, 1, 2, 5, 7, 7}));
    std::vector<int> build_values(result->num_rows());
    DBCOMPILER_CUDA_TRY(cudaMemcpy(build_values.data(),
                                   result->column(1)->data(),
                                   build_values.size() * sizeof(int),
                                   cudaMemcpyDefault));
    std::sort(build_values.begin(), build_values.end());
    EXPECT_EQ(build_values, read(*result));
  }
}

TEST_F(ExchangeTest, GatherAndBroadcastChangeScopeAcrossContinuations)
{
  Catalog input = catalog();
  auto scan     = std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"});
  auto gathered = std::make_shared<GatherNode>(scan);
  auto sorted   = std::make_shared<SortNode>(gathered, std::vector<SortNode::Key>{{0}});
  GatherNode plan{std::make_shared<BroadcastNode>(sorted)};
  auto pipelines = PlanLowering{input}.lower(plan);
  ASSERT_EQ(pipelines.size(), 5);
  EXPECT_EQ(pipelines[0].width, PipelineWidth::parallel);
  EXPECT_EQ(pipelines[1].width, PipelineWidth::single);
  EXPECT_EQ(pipelines[2].width, PipelineWidth::single);
  EXPECT_EQ(pipelines[3].width, PipelineWidth::parallel);
  EXPECT_EQ(pipelines[4].width, PipelineWidth::single);
  auto result = run(pipelines, input, nullptr, 3);
  EXPECT_EQ(result->num_rows(), 36);
  EXPECT_EQ(read(*result).back(), 11);
}

TEST_F(ExchangeTest, ProducerPinsSurviveBorrowedExchangeChainsAndBecomeEvictable)
{
  Catalog input  = catalog();
  auto pipelines = broadcast_gather(input, true);
  ObservedExchange exchange{delivery_resources(), ExchangeDeliveryClass::borrow};
  exchange.before_input = [&] {
    for (auto const& runtime : runtimes) {
      CUDADeviceGuard guard{runtime->device()};
      auto* cache              = runtime->input_cache();
      std::size_t const before = cache->stats().num_entries;
      EXPECT_GT(before, 0);
      cache->clear();
      EXPECT_EQ(cache->stats().num_entries, before);
    }
  };
  auto result = run(pipelines, input, &exchange);
  EXPECT_EQ(result->num_rows(), 24);
  for (auto const& runtime : runtimes) {
    CUDADeviceGuard guard{runtime->device()};
    runtime->input_cache()->clear();
    EXPECT_EQ(runtime->input_cache()->stats().num_entries, 0);
  }
  input.unregister_table("input");
  EXPECT_EQ(read(*result).back(), 11);
}

TEST_F(ExchangeTest, SplitShuffleChainsRetainUpstreamOwnersAndCachedInputs)
{
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    SCOPED_TRACE(static_cast<int>(delivery));
    Catalog input = catalog();
    auto scan     = std::make_shared<TableScanNode>(
      "input",
      std::vector<std::string>{"value"},
      std::vector<TableScanNode::CachedColumn>{{"value", data_buffer}});
    auto broadcast = std::make_shared<BroadcastNode>(scan);
    auto first     = std::make_shared<ShuffleNode>(broadcast, SplitPartitioner{});
    auto second    = std::make_shared<ShuffleNode>(first, SplitPartitioner{});
    GatherNode plan{second};
    std::vector<Pipeline> pipelines = PlanLowering{input}.lower(plan);
    ASSERT_EQ(pipelines.size(), 5);
    EXPECT_EQ(pipelines[1].retained_provenance_dependencies, (std::vector<PipelineId>{0}));
    EXPECT_EQ(pipelines[2].retained_provenance_dependencies, (std::vector<PipelineId>{1}));
    ObservedExchange exchange{delivery_resources(), delivery};
    exchange.before_input = [&] {
      for (auto const& runtime : runtimes) {
        CUDADeviceGuard guard{runtime->device()};
        auto* cache               = runtime->input_cache();
        std::size_t const entries = cache->stats().num_entries;
        EXPECT_GT(entries, 0);
        cache->clear();
        EXPECT_EQ(cache->stats().num_entries, entries);
      }
    };
    std::unique_ptr<Table> result = run(pipelines, input, &exchange, 4);
    std::vector<int> expected;
    for (int value = 0; value < 12; ++value) {
      expected.insert(expected.end(), 4, value);
    }
    EXPECT_EQ(read(*result), expected);
    for (auto const& runtime : runtimes) {
      CUDADeviceGuard guard{runtime->device()};
      runtime->input_cache()->clear();
      EXPECT_EQ(runtime->input_cache()->stats().num_entries, 0);
    }
    input.unregister_table("input");
    EXPECT_EQ(read(*result), expected);
  }
}

TEST_F(ExchangeTest, SplitRangesAliasProducerMemoryOrCopyToTheReceivingGpu)
{ expect_split_ranges_alias_or_copy(); }

TEST_F(SingleGPUExchangeTest, SplitRangesAliasProducerMemoryOrCopyCompactCharacters)
{ expect_split_ranges_alias_or_copy(); }

void ExchangeFixture::expect_split_ranges_alias_or_copy()
{
  constexpr SizeType num_rows = 37;
  std::vector<int> values(num_rows);
  std::vector<int32_t> encoded_values(num_rows);
  std::vector<std::string> labels(num_rows);
  std::vector<uint8_t> validity(num_rows);
  std::iota(values.begin(), values.end(), 10);
  std::iota(encoded_values.begin(), encoded_values.end(), 0);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    labels[row_idx]   = row_idx % 3 == 0   ? ""
                        : row_idx % 3 == 1 ? "short"
                                           : "long remote split label " + std::to_string(row_idx);
    validity[row_idx] = row_idx % 7 != 1;
  }
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    bool const borrow = delivery == ExchangeDeliveryClass::borrow;
    SCOPED_TRACE(borrow);
    CUDADeviceGuard producer_guard{GPUDeviceId{0}};
    CUDAExchangeRuntime exchange{delivery_resources(), delivery};
    StageCompletion completion;
    std::array receivers{SizeType{0}, SizeType{1}};
    SplitShuffleSinkOperator split{2, exchange.make_publication(23, 0, receivers, completion)};
    std::unique_ptr<Table> input = table(0, values);
    void const* source_data      = input->column(0)->data();
    std::unique_ptr<Column> strings =
      dbcompiler::test::make_string_column(labels, runtimes[0]->stream(), runtimes[0]->mr());
    ColumnContents contents                      = strings->release();
    contents.type                                = DataType{DataType::STRING, true};
    contents.validity                            = Buffer{std::make_unique<rmm::device_buffer>(
      validity.data(), validity.size(), runtimes[0]->stream(), runtimes[0]->mr())};
    std::vector<std::unique_ptr<Column>> columns = input->release();
    columns.push_back(std::make_unique<Column>(std::move(contents)));
    columns.push_back(dbcompiler::test::make_for_bitpack_int32_column(
      encoded_values, runtimes[0]->stream(), runtimes[0]->mr()));
    input                    = std::make_unique<Table>(num_rows, std::move(columns));
    void const* source_words = input->column(1)->data();
    void const* source_mask  = input->column(1)->validity();
    void const* source_chars = input->column(1)->varlen();
    std::unique_ptr<Table> output;
    split.execute(std::move(input), output, runtimes[0]->stream(), runtimes[0]->mr());
    split.finalize(runtimes[0]->stream(), runtimes[0]->mr());
    runtimes[0]->synchronize();
    completion.wait();
    for (SizeType receiver : receivers) {
      SizeType const start   = receiver == 0 ? 0 : 32;
      SizeType const count   = receiver == 0 ? 32 : num_rows - 32;
      int const receiver_gpu = static_cast<int>(receiver) % num_gpus;
      auto const& runtime    = runtimes[receiver_gpu];
      CUDADeviceGuard receiver_guard{GPUDeviceId{receiver_gpu}};
      auto source                  = exchange.make_input(23, receiver);
      std::unique_ptr<Table> chunk = source->next(runtime->stream());
      ASSERT_NE(chunk, nullptr);
      ASSERT_EQ(chunk->num_rows(), count);
      EXPECT_EQ(chunk->column(0)->owns_data(), !borrow);
      EXPECT_EQ(chunk->column(0)->data_location().device_id(),
                GPUDeviceId{borrow ? 0 : receiver_gpu});
      if (borrow) {
        EXPECT_EQ(chunk->column(0)->data(),
                  static_cast<std::byte const*>(source_data) + start * sizeof(int));
        EXPECT_EQ(chunk->column(1)->data(),
                  static_cast<std::byte const*>(source_words) + start * sizeof(uint64_t));
        EXPECT_EQ(chunk->column(1)->validity(), static_cast<std::byte const*>(source_mask) + start);
        EXPECT_EQ(chunk->column(1)->varlen(), source_chars);
      }
      EXPECT_EQ(chunk->column(1)->owns_varlen(), !borrow);
      if (!borrow) {
        std::size_t expected_chars = 0;
        for (SizeType row_idx = start; row_idx < start + count; ++row_idx) {
          if (row_idx % 3 == 2 && validity[row_idx]) {
            expected_chars += align_up(labels[row_idx].size(), std::size_t{4});
          }
        }
        EXPECT_EQ(chunk->column(1)->varlen_size(), expected_chars);
      }
      EXPECT_EQ(chunk->column(1)->varlen_location().device_id(),
                GPUDeviceId{borrow ? 0 : receiver_gpu});
      EXPECT_EQ(dbcompiler::test::read_validity(chunk->column(1), count, runtime->stream()),
                (std::vector<uint8_t>{validity.begin() + start, validity.begin() + start + count}));
      std::vector<std::string> const actual_labels =
        dbcompiler::test::read_strings(chunk->column(1), count, runtime->stream(), runtime->mr());
      for (SizeType row_idx = 0; row_idx < count; ++row_idx) {
        SizeType const source_row = start + row_idx;
        if (validity[source_row]) { EXPECT_EQ(actual_labels[row_idx], labels[source_row]); }
      }
      EXPECT_EQ(dbcompiler::test::read_int32_column(chunk->column(2), count, runtime->stream()),
                (std::vector<int32_t>{encoded_values.begin() + start,
                                      encoded_values.begin() + start + count}));
      EXPECT_EQ(read(*chunk, receiver_gpu),
                (std::vector<int>{values.begin() + start, values.begin() + start + count}));
      EXPECT_EQ(source->next(runtime->stream()), nullptr);
    }
  }
}

TEST_F(ExchangeTest, CopyingInputsCopyInsideTheConsumingStageAndReportTransferFailures)
{ expect_copies_inside_consuming_stage(); }

TEST_F(SingleGPUExchangeTest, CopyingInputsCopyInsideTheConsumingStageAndReportTransferFailures)
{ expect_copies_inside_consuming_stage(); }

void ExchangeFixture::expect_copies_inside_consuming_stage()
{
  Catalog input  = catalog();
  auto pipelines = broadcast_gather(input);
  ObservedTransport transport;
  transport.delay = true;
  ObservedExchange exchange{delivery_resources(&transport), ExchangeDeliveryClass::copy};
  // Nothing is copied at the broadcast's barrier. Every copy runs later, inside a consumer's
  // next() call. Only the first input is certain to exist before any consumer starts copying,
  // because each GPU starts its workers as soon as it has built its own inputs.
  std::vector<int> submissions_before_input;
  exchange.before_input = [&] { submissions_before_input.push_back(transport.submissions.load()); };
  auto result           = run(pipelines, input, &exchange);
  ASSERT_EQ(submissions_before_input.size(), 3);
  EXPECT_EQ(submissions_before_input[0], 0);
  EXPECT_GT(submissions_before_input[2], 0);
  EXPECT_GT(transport.submissions.load(), submissions_before_input[2]);
  EXPECT_TRUE(transport.delayed_work_finished.load());
  EXPECT_EQ(read(*result).size(), 24);

  transport.submissions           = 0;
  transport.delayed_work_finished = false;
  transport.fail_at               = 2;
  ObservedExchange failed{delivery_resources(&transport), ExchangeDeliveryClass::copy};
  EXPECT_THROW((void)run(pipelines, input, &failed), LogicError);
  EXPECT_GT(failed.inputs, 0);
  EXPECT_TRUE(transport.delayed_work_finished.load());

  transport.fail_at = -1;
  ObservedExchange recovered{delivery_resources(&transport), ExchangeDeliveryClass::copy};
  EXPECT_EQ(run(pipelines, input, &recovered)->num_rows(), 24);
}

TEST_F(ExchangeTest, ConcurrentPublicationAndReceiverWorkersEmitEveryChunkOnce)
{
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    SCOPED_TRACE(static_cast<int>(delivery));
    expect_concurrent_workers_emit_every_chunk_once(delivery);
  }
}

void ExchangeFixture::expect_concurrent_workers_emit_every_chunk_once(
  ExchangeDeliveryClass delivery)
{
  CUDAExchangeRuntime exchange{delivery_resources(), delivery};
  StageCompletion completion;
  std::array receivers{SizeType{0}, SizeType{1}, SizeType{2}};
  auto first  = exchange.make_publication(0, 0, receivers, completion);
  auto second = exchange.make_publication(0, 1, receivers, completion);
  std::vector<std::unique_ptr<Table>> chunks;
  for (int value = 0; value < 80; ++value) {
    chunks.push_back(table(value % num_gpus, {value}));
  }
  std::vector<std::future<void>> publishers;
  for (int worker = 0; worker < 4; ++worker) {
    publishers.push_back(std::async(std::launch::async, [&, worker] {
      for (int chunk = worker; chunk < 80; chunk += 4) {
        auto const& runtime = runtimes[chunk % num_gpus];
        CUDADeviceGuard guard{runtime->device()};
        (chunk % 2 == 0 ? first : second)
          ->append_to_all(std::move(chunks[chunk]), runtime->stream(), runtime->mr());
      }
    }));
  }
  for (auto& publisher : publishers) {
    publisher.get();
  }
  second->finish();
  first->finish();
  completion.wait();
  for (SizeType receiver : receivers) {
    auto source = exchange.make_input(0, receiver);
    std::mutex mutex;
    std::vector<int> values;
    std::vector<std::future<void>> consumers;
    for (int worker = 0; worker < 4; ++worker) {
      consumers.push_back(std::async(std::launch::async, [&] {
        int const gpu = receiver % num_gpus;
        CUDADeviceGuard guard{GPUDeviceId{gpu}};
        while (auto chunk = source->next(runtimes[gpu]->stream())) {
          runtimes[gpu]->stream().sync();
          int value = 0;
          DBCOMPILER_CUDA_TRY(
            cudaMemcpy(&value, chunk->column(0)->data(), sizeof(value), cudaMemcpyDefault));
          std::lock_guard lock{mutex};
          values.push_back(value);
        }
      }));
    }
    for (auto& consumer : consumers) {
      consumer.get();
    }
    std::sort(values.begin(), values.end());
    std::vector<int> expected(80);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT_EQ(values, expected);
  }
}

TEST_F(ExchangeTest, TargetedPublicationDeliversEachChunkOnlyToItsReceiver)
{
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    auto const& producer = runtimes[0];
    CUDAExchangeRuntime exchange{delivery_resources(), delivery};
    StageCompletion completion;
    std::array receivers{SizeType{0}, SizeType{1}};
    auto publication = exchange.make_publication(17, 0, receivers, completion);
    publication->append_to(0, table(0, {10, 11}), producer->stream(), producer->mr());
    publication->append_to(1, table(0, {20, 21, 22}), producer->stream(), producer->mr());
    EXPECT_THROW(publication->append_to(2, table(0, {30}), producer->stream(), producer->mr()),
                 LogicError);
    publication->finish();
    completion.wait();

    for (SizeType receiver : receivers) {
      CUDADeviceGuard guard{runtimes[receiver]->device()};
      auto source = exchange.make_input(17, receiver);
      auto chunk  = source->next(runtimes[receiver]->stream());
      ASSERT_NE(chunk, nullptr);
      EXPECT_EQ(read(*chunk, receiver),
                receiver == 0 ? (std::vector<int>{10, 11}) : (std::vector<int>{20, 21, 22}));
      EXPECT_EQ(source->next(runtimes[receiver]->stream()), nullptr);
    }
  }
}

TEST_F(ExchangeTest, MissingReceiverIsRejectedWithoutConfusingItWithEmptyInput)
{
  CUDAExchangeRuntime exchange{delivery_resources()};
  StageCompletion completion;
  std::array receivers{SizeType{0}};
  auto publication = exchange.make_publication(0, 0, receivers, completion);
  publication->finish();
  completion.wait();

  EXPECT_THROW((void)exchange.make_input(0, 1), LogicError);
  auto empty_input = exchange.make_input(0, 0);
  EXPECT_EQ(empty_input->next(runtimes[0]->stream()), nullptr);
}

TEST_F(ExchangeTest, BorrowedPositionListsArePrivateAndCopyingReceiversRejectThem)
{ expect_private_positions_and_rejected_copies(); }

TEST_F(SingleGPUExchangeTest, BorrowedPositionListsArePrivateAndCopyingReceiversRejectThem)
{ expect_private_positions_and_rejected_copies(); }

void ExchangeFixture::expect_private_positions_and_rejected_copies()
{
  auto const& producer = runtimes[0];
  CUDADeviceGuard producer_guard{producer->device()};
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(
    test::make_for_bitpack_int32_column({10, 20, 30}, producer->stream(), producer->mr()));
  columns.push_back(test::make_string_column(
    {"first long string", "second long string", "third"}, producer->stream(), producer->mr()));
  auto encoded_indices =
    test::make_for_bitpack_int32_column({2, 0, 0}, producer->stream(), producer->mr());
  auto positions = PositionList::from_encoded(encoded_indices->release().data, 3);
  for (auto& column : columns) {
    column->reindex(positions);
  }
  auto original = std::make_unique<Table>(3, std::move(columns));
  producer->synchronize();
  ColumnEncoding const original_encoding = original->column(0)->encoding();

  {
    CUDAExchangeRuntime exchange{delivery_resources(), ExchangeDeliveryClass::borrow};
    StageCompletion completion;
    std::array receivers{SizeType{0}, SizeType{1}};
    auto publication = exchange.make_publication(9, 0, receivers, completion);
    publication->append_to_all(original->view(), producer->stream(), producer->mr());
    publication->finish();
    completion.wait();
    std::array<std::unique_ptr<Table>, 2> received;
    for (SizeType receiver : receivers) {
      auto const& runtime = runtimes[receiver % num_gpus];
      CUDADeviceGuard guard{runtime->device()};
      auto source        = exchange.make_input(9, receiver);
      received[receiver] = source->next(runtime->stream());
      EXPECT_FALSE(source->next(runtime->stream()));
      EXPECT_NE(received[receiver]->column(0)->pos_list().get(), positions.get());
      EXPECT_EQ(received[receiver]->column(0)->pos_list().get(),
                received[receiver]->column(1)->pos_list().get());
      EXPECT_EQ(received[receiver]->column(0)->encoding(), original_encoding);
    }
    for (SizeType receiver : receivers) {
      auto const& runtime = runtimes[receiver % num_gpus];
      CUDADeviceGuard guard{runtime->device()};
      auto& chunk = received[receiver];
      chunk->column(0)->materialize(
        runtime->stream(), runtime->mr(), {AccessClass::plain, RowLayout::dense});
      chunk->column(1)->gather_varlen(runtime->stream(), runtime->mr());
      runtime->synchronize();
      EXPECT_TRUE(positions->is_compressed());
      EXPECT_EQ(read(*chunk, receiver % num_gpus), (std::vector<int>{10, 10, 30}));
      EXPECT_EQ(test::read_strings(chunk->column(1), 3, runtime->stream(), runtime->mr()),
                (std::vector<std::string>{"third", "first long string", "first long string"}));
      chunk.reset();
    }
  }

  // A copy would carry the whole storage behind the position list, so copying receivers refuse
  // such chunks. Plans with the dense exchange layout resolve the lists before publishing.
  CUDAExchangeRuntime exchange{delivery_resources(), ExchangeDeliveryClass::copy};
  StageCompletion completion;
  std::array receivers{SizeType{0}, SizeType{1}};
  auto publication = exchange.make_publication(9, 0, receivers, completion);
  EXPECT_THROW(publication->append_to_all(original->view(), producer->stream(), producer->mr()),
               NotImplementedError);
  EXPECT_THROW(publication->append_to(1, original->view(), producer->stream(), producer->mr()),
               NotImplementedError);
}

TEST_F(ExchangeTest, EmptyGatherPreservesSchemaWithoutAnyPublishedChunks)
{
  Catalog input;
  input.register_table("input", {{"value", DataType{DataType::INT32}}});
  auto pipelines = broadcast_gather(input);
  auto result    = run(pipelines, input, nullptr);
  EXPECT_EQ(result->num_rows(), 0);
  ASSERT_EQ(result->num_columns(), 1);
  EXPECT_EQ(result->column(0)->type(), DataType{DataType::INT32});
}

TEST_F(ExchangeTest, ReplicatedSemiJoinUsesMaskExchangeWithBorrowedAndCopiedDelivery)
{ expect_replicated_semi_join(); }

TEST_F(SingleGPUExchangeTest, ReplicatedSemiJoinUsesMaskExchangeWithBorrowedAndCopiedDelivery)
{ expect_replicated_semi_join(); }

void ExchangeFixture::expect_replicated_semi_join()
{
  Catalog input;
  input.register_table("build", {{"value", DataType{DataType::INT32}}});
  input.register_table("probe", {{"value", DataType{DataType::INT32}}});
  // Repeated keys are distinct build rows. Each probe device has unique and shared matches.
  std::vector<int> build_values(67);
  std::iota(build_values.begin(), build_values.end(), 0);
  for (int gpu = 0; gpu < 2; ++gpu) {
    input.append_partition("build", table(gpu % num_gpus, build_values));
    input.append_partition(
      "probe",
      table(gpu % num_gpus, gpu == 0 ? std::vector<int>{0, 32} : std::vector<int>{16, 32, 66}));
  }
  auto build_scan = std::make_shared<TableScanNode>("build", std::vector<std::string>{"value"});
  auto probe_scan = std::make_shared<TableScanNode>("probe", std::vector<std::string>{"value"});
  auto broadcast  = std::make_shared<BroadcastNode>(build_scan);
  auto key        = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto join = std::make_shared<SemiJoinNode>(broadcast,
                                             probe_scan,
                                             std::vector<std::shared_ptr<Expression const>>{key},
                                             std::vector<std::shared_ptr<Expression const>>{key},
                                             nullptr,
                                             JoinBuildStrategy::build_left,
                                             TmaPreloadConfig{},
                                             TmaPreloadConfig{},
                                             true);
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    std::vector<Pipeline> pipelines =
      PlanLowering{input, layout_for(delivery)}.lower(GatherNode{join});
    compile(pipelines);
    for (SizeType const instances : {2, 4, 8}) {
      SCOPED_TRACE(static_cast<int>(delivery));
      SCOPED_TRACE(instances);
      ObservedExchange exchange{delivery_resources(), delivery};
      auto result = run(pipelines, input, &exchange, instances, 4);
      EXPECT_EQ(read(*result), (std::vector<int>{0, 0, 16, 16, 32, 32, 66, 66}));
      // Broadcast, mask exchange, and final gather all use the runtime's input cursors.
      EXPECT_EQ(exchange.inputs, 2 * instances + 1);
    }
  }
}
TEST_F(ExchangeTest, ReplicatedAntiJoinUsesMaskExchangeWithEmptyInputs)
{
  for (int scenario = 0; scenario < 5; ++scenario) {
    SCOPED_TRACE(scenario);
    Catalog input;
    input.register_table("build", {{"value", DataType{DataType::INT32}}});
    input.register_table("probe", {{"value", DataType{DataType::INT32}}});
    // Repeated keys are distinct build rows. Each probe device has unique and shared matches.
    std::vector<int> build_values(67);
    std::iota(build_values.begin(), build_values.end(), 0);
    for (int gpu = 0; gpu < 2; ++gpu) {
      if (scenario != 3) { input.append_partition("build", table(gpu, build_values)); }
      if (scenario == 4) { input.append_partition("probe", table(gpu, build_values)); }
      if (scenario == 0 || (scenario == 1 && gpu == 1)) {
        input.append_partition(
          "probe", table(gpu, gpu == 0 ? std::vector<int>{0, 32} : std::vector<int>{16, 32, 66}));
      }
    }
    auto build_scan = std::make_shared<TableScanNode>("build", std::vector<std::string>{"value"});
    auto probe_scan = std::make_shared<TableScanNode>("probe", std::vector<std::string>{"value"});
    auto broadcast  = std::make_shared<BroadcastNode>(build_scan);
    auto key        = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
    auto join = std::make_shared<AntiJoinNode>(broadcast,
                                               probe_scan,
                                               std::vector<std::shared_ptr<Expression const>>{key},
                                               std::vector<std::shared_ptr<Expression const>>{key},
                                               nullptr,
                                               JoinBuildStrategy::build_left,
                                               TmaPreloadConfig{},
                                               TmaPreloadConfig{},
                                               true);
    for (ExchangeDeliveryClass const delivery : delivery_classes) {
      std::vector<Pipeline> pipelines =
        PlanLowering{input, layout_for(delivery)}.lower(GatherNode{join});
      compile(pipelines);
      for (SizeType const instances : {2, 4, 8}) {
        SCOPED_TRACE(static_cast<int>(delivery));
        SCOPED_TRACE(instances);
        ObservedExchange exchange{delivery_resources(), delivery};
        auto result = run(pipelines, input, &exchange, instances, 4);
        std::vector<int> expected;
        if (scenario != 3) {
          for (int value : build_values) {
            bool const matched = scenario == 0
                                   ? (value == 0 || value == 16 || value == 32 || value == 66)
                                   : scenario == 1 && (value == 16 || value == 32 || value == 66);
            if (!matched && scenario != 4) {
              expected.push_back(value);
              expected.push_back(value);
            }
          }
        }
        EXPECT_EQ(read(*result), expected);
        // Broadcast, mask exchange, and final gather all use the runtime's input cursors.
        EXPECT_EQ(exchange.inputs, 2 * instances + 1);
      }
    }
  }
}

TEST(ExchangeDeliveryPolicyTest, LayoutAndLinksDecideWhetherReceiversBorrowOrCopy)
{
  // GPUs 0 and 1 share NVLink. GPU 2 reaches both of them only over PCIe.
  std::vector<GPUDeviceTopology> gpus{{GPUDeviceId{0}, std::nullopt, 1024},
                                      {GPUDeviceId{1}, std::nullopt, 1024},
                                      {GPUDeviceId{2}, std::nullopt, 1024}};
  std::vector<std::vector<bool>> peer_access(3, std::vector<bool>(3, true));
  std::vector<std::vector<bool>> nvlink{
    {false, true, false}, {true, false, false}, {false, false, false}};
  MachineTopology const topology{{}, gpus, peer_access, nvlink};
  constexpr ExchangeDeliveryClass borrow = ExchangeDeliveryClass::borrow;
  constexpr ExchangeDeliveryClass copy   = ExchangeDeliveryClass::copy;
  // The matrix follows the selected order, not the device IDs.
  std::array const selected{GPUDeviceId{2}, GPUDeviceId{0}, GPUDeviceId{1}};
  EXPECT_EQ(
    resolve_exchange_delivery(selected, topology, ExchangeLayout::dense, std::nullopt),
    (ExchangeDeliveryMatrix{{borrow, copy, copy}, {copy, borrow, borrow}, {copy, borrow, borrow}}));
  // A requested class applies to every pair, including each GPU paired with itself.
  for (ExchangeDeliveryClass const requested : delivery_classes) {
    EXPECT_EQ(resolve_exchange_delivery(selected, topology, ExchangeLayout::dense, requested),
              ExchangeDeliveryMatrix(3, std::vector<ExchangeDeliveryClass>(3, requested)));
  }
  // A plan that keeps position lists in its exchanged chunks borrows over every link.
  ExchangeDeliveryMatrix const all_borrow(3, std::vector<ExchangeDeliveryClass>(3, borrow));
  EXPECT_EQ(resolve_exchange_delivery(selected, topology, ExchangeLayout::preserve, std::nullopt),
            all_borrow);
  EXPECT_EQ(resolve_exchange_delivery(selected, topology, ExchangeLayout::preserve, borrow),
            all_borrow);
  EXPECT_THROW((void)resolve_exchange_delivery(selected, topology, ExchangeLayout::preserve, copy),
               NotImplementedError);

  // Compiling for GPUs that are all NVLinked, or for one GPU, keeps shapes. Any PCIe pair among
  // the compile GPUs makes the plan dense.
  std::array const nvlinked{GPUDeviceId{0}, GPUDeviceId{1}};
  std::array const one_gpu{GPUDeviceId{2}};
  EXPECT_EQ(choose_exchange_layout(nvlinked, topology), ExchangeLayout::preserve);
  EXPECT_EQ(choose_exchange_layout(one_gpu, topology), ExchangeLayout::preserve);
  EXPECT_EQ(choose_exchange_layout(selected, topology), ExchangeLayout::dense);
  std::vector<CUDAExchangeResource> const resources(
    2, CUDAExchangeResource{GPUDeviceId{0}, rmm::mr::get_current_device_resource_ref()});
  EXPECT_THROW((CUDAExchangeRuntime{resources, ExchangeDeliveryMatrix{{borrow, borrow}}}),
               LogicError);
  EXPECT_THROW((CUDAExchangeRuntime{resources, ExchangeDeliveryMatrix{{borrow}, {borrow}}}),
               LogicError);
}

TEST_F(SingleGPUExchangeTest, CopyingReceiverCopiesInsideNextIntoItsOwnStorage)
{
  auto const& runtime = runtimes[0];
  CUDADeviceGuard guard{runtime->device()};
  ObservedTransport transport;
  CUDAExchangeRuntime exchange{delivery_resources(&transport), ExchangeDeliveryClass::copy};
  StageCompletion completion;
  std::array receivers{SizeType{0}, SizeType{1}};
  auto publication              = exchange.make_publication(3, 0, receivers, completion);
  std::unique_ptr<Table> chunk  = table(0, {4, 5, 6});
  chunk->source_row_range       = Table::SourceRowRange{7, 32};
  void const* const source_data = chunk->column(0)->data();
  publication->append_to_all(std::move(chunk), runtime->stream(), runtime->mr());
  publication->finish();
  completion.wait();
  EXPECT_EQ(transport.submissions.load(), 0);

  int previous_submissions = 0;
  std::vector<std::unique_ptr<Table>> copies;
  for (SizeType receiver : receivers) {
    auto input                      = exchange.make_input(3, receiver);
    std::unique_ptr<Table> received = input->next(runtime->stream());
    ASSERT_NE(received, nullptr);
    EXPECT_GT(transport.submissions.load(), previous_submissions);
    previous_submissions = transport.submissions.load();
    EXPECT_TRUE(received->column(0)->owns_data());
    EXPECT_NE(received->column(0)->data(), source_data);
    EXPECT_EQ(received->column(0)->data_location(), MemoryLocation::device(GPUDeviceId{0}));
    EXPECT_EQ(received->exchange_chunk_id, std::size_t{0});
    ASSERT_TRUE(received->source_row_range.has_value());
    EXPECT_EQ(received->source_row_range->chunk_id, 7);
    EXPECT_EQ(received->source_row_range->offset, 32);
    EXPECT_EQ(read(*received), (std::vector<int>{4, 5, 6}));
    EXPECT_EQ(input->next(runtime->stream()), nullptr);
    copies.push_back(std::move(received));
  }
  // The copies own their storage, so they outlive the publication they were copied from.
  publication.reset();
  for (auto const& copied : copies) {
    EXPECT_EQ(read(*copied), (std::vector<int>{4, 5, 6}));
  }
}

TEST_F(SingleGPUExchangeTest, PublicationCompactsBorrowedCharactersOnlyForCopyingReceivers)
{
  auto const& runtime = runtimes[0];
  CUDADeviceGuard guard{runtime->device()};
  constexpr SizeType num_rows = 64;
  constexpr SizeType start    = 16;
  constexpr SizeType end      = 32;
  std::vector<std::string> labels;
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    labels.push_back("long borrowed character label " + std::to_string(row_idx));
  }
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(test::make_string_column(labels, runtime->stream(), runtime->mr()));
  Table const source{num_rows, std::move(columns)};
  runtime->synchronize();
  void const* const source_chars = source.column(0)->varlen();
  std::size_t const source_bytes = source.column(0)->varlen_size();
  std::size_t compact_bytes      = 0;
  for (SizeType row_idx = start; row_idx < end; ++row_idx) {
    compact_bytes += align_up(labels[row_idx].size(), std::size_t{4});
  }
  ASSERT_LT(compact_bytes, source_bytes);
  std::vector<std::string> const expected_labels{labels.begin() + start, labels.begin() + end};

  // Two resources on the one GPU let receiver 0 borrow while receiver 1 copies.
  constexpr ExchangeDeliveryClass borrow = ExchangeDeliveryClass::borrow;
  constexpr ExchangeDeliveryClass copy   = ExchangeDeliveryClass::copy;
  std::vector<CUDAExchangeResource> const resources(2, delivery_resources().front());
  for (bool const any_copying_receiver : {false, true}) {
    SCOPED_TRACE(any_copying_receiver);
    CUDAExchangeRuntime exchange{resources,
                                 any_copying_receiver
                                   ? ExchangeDeliveryMatrix{{borrow, copy}, {borrow, copy}}
                                   : ExchangeDeliveryMatrix{{borrow, borrow}, {borrow, borrow}}};
    StageCompletion completion;
    std::array receivers{SizeType{0}, SizeType{1}};
    auto publication = exchange.make_publication(5, 0, receivers, completion);
    publication->append_to_all(source.view(start, end, {0}), runtime->stream(), runtime->mr());
    publication->finish();
    completion.wait();
    for (SizeType receiver : receivers) {
      SCOPED_TRACE(receiver);
      auto input                      = exchange.make_input(5, receiver);
      std::unique_ptr<Table> received = input->next(runtime->stream());
      ASSERT_NE(received, nullptr);
      Column const& column = *received->column(0);
      // Only a copying receiver owns its characters. A borrowing receiver of a publication that
      // also serves a copying receiver sees the producer's compact copy instead of the source.
      EXPECT_EQ(column.owns_varlen(), any_copying_receiver && receiver == 1);
      if (any_copying_receiver) {
        EXPECT_NE(column.varlen(), source_chars);
        EXPECT_EQ(column.varlen_size(), compact_bytes);
      } else {
        EXPECT_EQ(column.varlen(), source_chars);
        EXPECT_EQ(column.varlen_size(), source_bytes);
      }
      EXPECT_EQ(test::read_strings(&column, end - start, runtime->stream(), runtime->mr()),
                expected_labels);
    }
  }
}

TEST_F(SingleGPUExchangeTest, ConcurrentCopyingWorkersEmitEveryChunkOnce)
{ expect_concurrent_workers_emit_every_chunk_once(ExchangeDeliveryClass::copy); }

TEST_F(SingleGPUExchangeTest, RunOptionForcesDeliveryThatThePlanLayoutAllows)
{
  Catalog input = catalog();
  std::vector<int> expected;
  for (int value = 0; value < 12; ++value) {
    expected.insert(expected.end(), 3, value);
  }
  auto dense = broadcast_gather(input, false, ExchangeLayout::dense);
  for (std::optional<ExchangeDeliveryClass> const delivery :
       {std::optional<ExchangeDeliveryClass>{},
        std::optional{ExchangeDeliveryClass::borrow},
        std::optional{ExchangeDeliveryClass::copy}}) {
    SCOPED_TRACE(delivery.has_value() ? static_cast<int>(*delivery) : -1);
    ObservedTransport transport;
    std::unique_ptr<Table> result =
      run(dense, input, nullptr, 3, 2, delivery, &transport, ExchangeLayout::dense);
    EXPECT_EQ(read(*result), expected);
    // Every receiver shares the producer's GPU, so only a forced copy moves bytes.
    EXPECT_EQ(transport.submissions.load() > 0, delivery == ExchangeDeliveryClass::copy);
  }

  // A plan that keeps its exchange shapes borrows by default and refuses a forced copy.
  auto preserve = broadcast_gather(input);
  ObservedTransport transport;
  EXPECT_EQ(read(*run(preserve, input, nullptr, 3, 2, std::nullopt, &transport)), expected);
  EXPECT_EQ(transport.submissions.load(), 0);
  EXPECT_THROW((void)run(preserve, input, nullptr, 3, 2, ExchangeDeliveryClass::copy, &transport),
               NotImplementedError);
}

TEST_F(SingleGPUExchangeTest, DenseLayoutResolvesPositionListsBeforeGather)
{
  Catalog input = catalog();
  auto scan     = std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"});
  auto value    = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  // The filter's output reaches its rows through a position list into each scanned partition.
  auto filter = std::make_shared<FilterNode>(
    scan,
    std::make_shared<BinaryExpression>(
      BinaryOperator::LESS, value, std::make_shared<LiteralExpression>(6)));
  GatherNode const plan{filter};
  CUDADeviceGuard const guard{GPUDeviceId{0}};
  initialize_jit_compiler();
  auto ends_with_materialization = [](Pipeline const& pipeline) {
    auto const& operators = pipeline.operators;
    return operators.size() >= 2 && dynamic_cast<MaterializeBlueprint const*>(
                                      operators[operators.size() - 2].get()) != nullptr;
  };
  std::vector<int> const expected{0, 1, 2, 3, 4, 5};

  std::vector<Pipeline> const preserve = PlanLowering{input}.lower(plan);
  EXPECT_FALSE(ends_with_materialization(preserve.front()));
  compile(preserve);
  EXPECT_EQ(read(*run(preserve, input, nullptr, 2, 2)), expected);
  // Copying the preserved chunks would copy every scanned partition behind the position lists.
  ObservedExchange copying{delivery_resources(), ExchangeDeliveryClass::copy};
  EXPECT_THROW((void)run(preserve, input, &copying, 2, 2), NotImplementedError);

  std::vector<Pipeline> const dense = PlanLowering{input, ExchangeLayout::dense}.lower(plan);
  EXPECT_TRUE(ends_with_materialization(dense.front()));
  compile(dense);
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    SCOPED_TRACE(static_cast<int>(delivery));
    EXPECT_EQ(read(*run(dense, input, nullptr, 2, 2, delivery, nullptr, ExchangeLayout::dense)),
              expected);
  }
}

// The case from review: late-materialized join output holds position lists into each instance's
// whole build table, and a gather retains every chunk until it finishes. Copying those chunks as
// they are would hold one build table per probe chunk, about 512 MiB here against a 64 MiB pool.
TEST_F(SingleGPUExchangeTest, DenseLayoutCopiesOnlyTheRowsOfManySmallJoinChunks)
{
  constexpr int num_build_rows   = 1 << 18;
  constexpr int num_probe_chunks = 512;
  std::vector<int> build_keys(num_build_rows);
  std::iota(build_keys.begin(), build_keys.end(), 0);
  Catalog input;
  input.register_table("build", {{"key", DataType{DataType::INT32}}});
  input.register_table("probe", {{"key", DataType{DataType::INT32}}});
  input.append_partition("build", table(0, build_keys));
  std::vector<int> expected;
  for (int chunk_idx = 0; chunk_idx < num_probe_chunks; ++chunk_idx) {
    int const key = (chunk_idx * 7919) % num_build_rows;
    input.append_partition("probe", table(0, {key}));
    expected.push_back(key);
  }
  std::sort(expected.begin(), expected.end());
  auto probe = std::make_shared<TableScanNode>("probe", std::vector<std::string>{"key"});
  auto build = std::make_shared<BroadcastNode>(
    std::make_shared<TableScanNode>("build", std::vector<std::string>{"key"}));
  auto key  = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto join = std::make_shared<InnerJoinNode>(probe,
                                              build,
                                              std::vector<std::shared_ptr<Expression const>>{key},
                                              std::vector<std::shared_ptr<Expression const>>{key});
  auto pipelines = PlanLowering{input, ExchangeLayout::dense}.lower(GatherNode{join});
  compile(pipelines);
  std::unique_ptr<Table> result = run(
    pipelines, input, nullptr, 2, 2, ExchangeDeliveryClass::copy, nullptr, ExchangeLayout::dense);
  ASSERT_EQ(result->num_columns(), 2);
  EXPECT_EQ(read(*result), expected);
}

}  // namespace
