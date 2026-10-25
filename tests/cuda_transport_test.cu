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

#include "test_utils.hpp"

#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <rmm/cuda_stream.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace dbcompiler;

__global__ void add_one(int const* source, int* destination, int count)
{
  int const row_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (row_idx < count) { destination[row_idx] = source[row_idx] + 1; }
}

Buffer make_values(GPURuntime const& runtime, std::vector<int> const& values)
{
  CUDADeviceGuard const guard{runtime.device()};
  Buffer result{std::make_unique<rmm::device_buffer>(
    values.data(), values.size() * sizeof(int), runtime.stream(), runtime.mr())};
  runtime.stream().sync();
  return result;
}

std::vector<int> read_values(Buffer const& buffer, cuda::stream_ref stream)
{
  std::vector<int> result(buffer.size() / sizeof(int));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    result.data(), buffer.data(), buffer.size(), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return result;
}

BufferRange range(Buffer const& buffer, std::size_t offset, std::size_t bytes)
{ return {{buffer.data(), buffer.size(), buffer.location()}, offset, bytes}; }

// A deterministic delay without launching a long-running GPU kernel. Always opens and drains on
// scope exit, including when a test assertion returns early.
class StreamGate {
 public:
  explicit StreamGate(cuda::stream_ref stream) : stream_{stream}
  {
    DBCOMPILER_CUDA_TRY(cudaLaunchHostFunc(
      stream.get(),
      [](void* state) {
        auto* gate = static_cast<StreamGate*>(state);
        while (!gate->open_.load()) {
          std::this_thread::yield();
        }
      },
      this));
  }
  ~StreamGate()
  {
    open();
    static_cast<void>(cudaStreamSynchronize(stream_.get()));
  }
  void open() { open_.store(true); }

 private:
  cuda::stream_ref stream_;
  std::atomic<bool> open_{false};
};

class CountingTransport final : public BufferTransport {
 public:
  explicit CountingTransport(BufferTransport const& backend) : backend_{backend} {}
  void copy_async(std::span<BufferCopy const> copies, TransferContext const& context) const override
  {
    calls += copies.size();
    backend_.copy_async(copies, context);
  }
  mutable std::size_t calls = 0;

 private:
  BufferTransport const& backend_;
};

// Inject a submission error after real CUDA work has been queued. The caller must drain it.
class FailingTransport final : public BufferTransport {
 public:
  explicit FailingTransport(BufferTransport const& backend) : backend_{backend} {}
  void copy_async(std::span<BufferCopy const> copies, TransferContext const& context) const override
  {
    backend_.copy_async(copies.first(1), context);
    throw LogicError{"Injected submission failure"};
  }

 private:
  BufferTransport const& backend_;
};

class CUDATransportTest : public ::testing::TestWithParam<DevicePoolKind> {
 protected:
  void SetUp() override
  {
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&initial_device_));
    int device_count = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));
    if (device_count < 2) { GTEST_SKIP() << "Requires two peer-accessible GPUs"; }
    int gpu_0_can_access_gpu_1 = 0;
    int gpu_1_can_access_gpu_0 = 0;
    DBCOMPILER_CUDA_TRY(cudaDeviceCanAccessPeer(&gpu_0_can_access_gpu_1, 0, 1));
    DBCOMPILER_CUDA_TRY(cudaDeviceCanAccessPeer(&gpu_1_can_access_gpu_0, 1, 0));
    if (gpu_0_can_access_gpu_1 == 0 || gpu_1_can_access_gpu_0 == 0) {
      GTEST_SKIP() << "Requires two mutually peer-accessible GPUs";
    }
    GPURuntimeOptions options;
    options.pool_bytes = 64u << 20;
    options.pool_kind  = GetParam();
    NumaNodeRuntimeOptions const host_options{.host_pool_bytes    = std::size_t{1} << 30,
                                              .staging_pool_bytes = std::size_t{1} << 30};
    runtimes_ =
      GPURuntime::create_group(std::array{GPUDeviceId{0}, GPUDeviceId{1}}, options, host_options);
  }
  void TearDown() override
  {
    for (auto const& runtime : runtimes_) {
      runtime->synchronize();
    }
    runtimes_.clear();
    DBCOMPILER_CUDA_TRY(cudaSetDevice(initial_device_));
  }
  int initial_device_ = 0;
  std::vector<std::shared_ptr<GPURuntime>> runtimes_;
};

TEST_P(CUDATransportTest, PoolPeerReadsAndCopiesWorkInBothDirections)
{
  EXPECT_EQ(&runtimes_[0]->transport(), &runtimes_[1]->transport());
  std::vector<int> const values{3, 17, 41, 99};
  for (int source_idx : {0, 1}) {
    auto const& source_runtime      = runtimes_[source_idx];
    auto const& destination_runtime = runtimes_[1 - source_idx];
    Buffer source                   = make_values(*source_runtime, values);
    CUDADeviceGuard const guard{destination_runtime->device()};
    CUDATransferContext context{destination_runtime->device(), destination_runtime->stream()};
    Buffer copied = source.copy(destination_runtime->stream(),
                                destination_runtime->mr(),
                                destination_runtime->transport(),
                                context);
    EXPECT_EQ(copied.location(), MemoryLocation::device(destination_runtime->device()));
    EXPECT_EQ(read_values(copied, destination_runtime->stream()), values);
    add_one<<<1, 32, 0, destination_runtime->stream().get()>>>(
      static_cast<int const*>(source.data()), static_cast<int*>(copied.mutable_data()), 4);
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
    EXPECT_EQ(read_values(copied, destination_runtime->stream()),
              (std::vector<int>{4, 18, 42, 100}));
  }
}

TEST_P(CUDATransportTest, ContextOrdersDelayedProducerCopyAndConsumer)
{
  auto const& source_runtime      = runtimes_[0];
  auto const& destination_runtime = runtimes_[1];
  // Lazy kernel loading can synchronize the context. Load this test kernel before the gate.
  for (auto const& runtime : runtimes_) {
    CUDADeviceGuard const guard{runtime->device()};
    add_one<<<1, 1, 0, runtime->stream().get()>>>(nullptr, nullptr, 0);
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
    runtime->synchronize();
  }
  Buffer source      = make_values(*source_runtime, {4, 9, 15});
  Buffer destination = make_values(*destination_runtime, {0, 0, 0});
  CUDADeviceGuard const source_guard{source_runtime->device()};
  CUDATransferContext producer{source_runtime->device(), source_runtime->stream()};
  StreamGate gate{source_runtime->stream()};
  add_one<<<1, 32, 0, source_runtime->stream().get()>>>(
    static_cast<int const*>(source.data()), static_cast<int*>(source.mutable_data()), 3);
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
  auto ready = producer.completion();
  CUDATransferContext receiver{destination_runtime->device(), destination_runtime->stream()};
  receiver.wait_on(*ready);
  BufferCopy copy{range(source, 0, source.size()), range(destination, 0, destination.size())};
  destination_runtime->transport().copy_async(std::span{&copy, 1}, receiver);
  {
    CUDADeviceGuard const destination_guard{destination_runtime->device()};
    add_one<<<1, 32, 0, destination_runtime->stream().get()>>>(
      static_cast<int const*>(destination.data()),
      static_cast<int*>(destination.mutable_data()),
      3);
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
  }
  auto completed = receiver.completion();
  EXPECT_EQ(ready->status(), TransferStatus::pending);
  EXPECT_EQ(completed->status(), TransferStatus::pending);
  gate.open();
  completed->wait();
  EXPECT_EQ(completed->status(), TransferStatus::succeeded);
  int selected = -1;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&selected));
  EXPECT_EQ(selected, source_runtime->device().value);
  CUDADeviceGuard const destination_guard{destination_runtime->device()};
  EXPECT_EQ(read_values(destination, destination_runtime->stream()), (std::vector<int>{6, 11, 17}));
}

TEST_P(CUDATransportTest, HostRangesRoundTripAndInvalidBatchesSubmitNothing)
{
  auto const& runtime = runtimes_[1];
  CUDADeviceGuard const guard{runtime->device()};
  {
    CUDADeviceGuard const caller{runtimes_[0]->device()};
    CUDATransferContext inferred{runtime->stream()};
    EXPECT_EQ(inferred.device(), runtime->device());
    inferred.completion()->wait();
    EXPECT_THROW((CUDATransferContext{runtimes_[0]->device(), runtime->stream()}), LogicError);
    int current_device = -1;
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&current_device));
    EXPECT_EQ(current_device, runtimes_[0]->device().value);
  }
  CUDATransferContext context{runtime->device(), runtime->stream()};
  Buffer host{std::make_unique<rmm::device_buffer>(
    32, runtime->stream(), runtime->host_runtime()->host_mr())};
  std::memset(host.mutable_data(), 7, host.size());
  Buffer device = make_values(*runtime, std::vector<int>(8, 0));
  BufferCopy copy{range(host, 8, 16), range(device, 4, 16)};
  runtime->transport().copy_async(std::span{&copy, 1}, context);
  BufferCopy back{range(device, 4, 16), range(host, 0, 16)};
  runtime->transport().copy_async(std::span{&back, 1}, context);
  context.completion()->wait();
  auto const* bytes = static_cast<unsigned char const*>(host.data());
  EXPECT_TRUE(std::all_of(bytes, bytes + 16, [](unsigned char value) { return value == 7; }));
  EXPECT_EQ(host.location().numa_node_id(), runtime->host_runtime()->node());

  DBCOMPILER_CUDA_TRY(
    cudaMemsetAsync(device.mutable_data(), 0, device.size(), runtime->stream().get()));
  BufferCopy invalid         = copy;
  invalid.destination.offset = device.size();
  std::array batch{copy, invalid};
  EXPECT_THROW(runtime->transport().copy_async(batch, context), LogicError);
  EXPECT_EQ(read_values(device, runtime->stream()), std::vector<int>(8, 0));
  invalid              = copy;
  invalid.source.bytes = 1;
  EXPECT_THROW(runtime->transport().copy_async(std::span{&invalid, 1}, context), LogicError);
  invalid               = copy;
  invalid.source.offset = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW(runtime->transport().copy_async(std::span{&invalid, 1}, context), LogicError);
  invalid = {range(device, 0, 8), range(device, 4, 8)};
  EXPECT_THROW(runtime->transport().copy_async(std::span{&invalid, 1}, context), LogicError);
  invalid                             = copy;
  invalid.destination.buffer.location = MemoryLocation::device(GPUDeviceId{99});
  EXPECT_THROW(runtime->transport().copy_async(std::span{&invalid, 1}, context), LogicError);
  invalid                       = copy;
  invalid.source.buffer.address = std::make_shared<RemoteBufferDescriptor>();
  EXPECT_THROW(runtime->transport().copy_async(std::span{&invalid, 1}, context),
               NotImplementedError);
  BufferCopy empty{{{nullptr, 0, {}}, 0, 0}, {{nullptr, 0, {}}, 0, 0}};
  EXPECT_NO_THROW(runtime->transport().copy_async(std::span{&empty, 1}, context));
  EXPECT_NO_THROW(context.synchronize());
  Buffer empty_owned{std::make_unique<rmm::device_buffer>(0, runtime->stream(), runtime->mr())};
  EXPECT_NO_THROW(empty_owned.order_release_after(runtime->stream()));
}

std::unique_ptr<Table> encoded_table(GPURuntime const& runtime, bool compressed_positions = false)
{
  CUDADeviceGuard const guard{runtime.device()};
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(
    test::make_for_bitpack_int32_column({10, 20, 30, 40, 50, 60}, runtime.stream(), runtime.mr()));
  std::vector<int64_t> run_values(64, 11);
  run_values[0] = run_values[1] = 3;
  run_values[2] = run_values[3] = 7;
  columns.push_back(test::make_rle_int64_column(run_values, runtime.stream(), runtime.mr(), true));
  columns.push_back(test::make_string_column(
    {"a", std::string(4096, 'x'), "", "three", "long value", "z"}, runtime.stream(), runtime.mr()));
  std::vector<int32_t> const nullable_values{1, 2, 3, 4, 5, 6};
  std::vector<uint8_t> const validity{1, 0, 1, 1, 1, 1};
  auto nullable_data =
    std::make_unique<rmm::device_buffer>(nullable_values.data(),
                                         nullable_values.size() * sizeof(int32_t),
                                         runtime.stream(),
                                         runtime.mr());
  auto nullable_validity = std::make_unique<rmm::device_buffer>(
    validity.data(), validity.size() * sizeof(uint8_t), runtime.stream(), runtime.mr());
  columns.push_back(std::make_unique<Column>(DataType{DataType::INT32, /*nullable=*/true},
                                             static_cast<SizeType>(nullable_values.size()),
                                             Buffer{std::move(nullable_data)},
                                             Buffer{std::move(nullable_validity)}));
  std::shared_ptr<PositionList> positions =
    compressed_positions
      ? test::make_for_bitpack_pos_list({4, 1, 4}, runtime.stream(), runtime.mr())
      : test::make_pos_list({4, 1, 4}, runtime.stream(), runtime.mr());
  for (std::unique_ptr<Column>& column : columns) {
    column->reindex(positions);
  }
  runtime.stream().sync();
  return test::make_table(std::move(columns));
}

void check_encoded_values(Table& table, GPURuntime const& runtime)
{
  for (SizeType column_idx = 0; column_idx < table.num_columns(); ++column_idx) {
    table.column(column_idx)
      ->materialize(runtime.stream(), runtime.mr(), {AccessClass::plain, RowLayout::dense});
  }
  EXPECT_EQ(test::read_int32_column(table.column(0), 3, runtime.stream()),
            (std::vector<int>{50, 20, 50}));
  EXPECT_EQ(test::read_int64_column(table.column(1), 3, runtime.stream()),
            (std::vector<int64_t>{11, 3, 11}));
  EXPECT_EQ(test::read_strings(table.column(2), 3, runtime.stream(), runtime.mr()),
            (std::vector<std::string>{"long value", std::string(4096, 'x'), "long value"}));
  EXPECT_EQ(test::read_validity(table.column(3), 3, runtime.stream()),
            (std::vector<uint8_t>{1, 0, 1}));
}

TEST_P(CUDATransportTest, PeerRelocationPreservesEncodingAndSharedPositions)
{
  auto source        = encoded_table(*runtimes_[0], true);
  auto const& target = runtimes_[1];
  CUDADeviceGuard const guard{target->device()};
  CountingTransport transport{target->transport()};
  MaterializeOperator relocate{
    {{0, all_buffers}, {1, all_buffers}, {2, all_buffers}, {3, all_buffers}}, {}, {}, &transport};
  std::unique_ptr<Table> output;
  relocate.execute(source->view(), output, target->stream(), target->mr());
  CUDATransferContext context{target->device(), target->stream()};
  context.completion()->wait();
  EXPECT_EQ(transport.calls,
            8u);  // One shared position list, five data slots, and character/validity bytes.
  EXPECT_EQ(output->column(0)->pos_list(), output->column(1)->pos_list());
  EXPECT_EQ(output->column(1)->pos_list(), output->column(2)->pos_list());
  EXPECT_EQ(output->column(2)->pos_list(), output->column(3)->pos_list());
  for (SizeType column_idx = 0; column_idx < source->num_columns(); ++column_idx) {
    EXPECT_EQ(output->column(column_idx)->encoding(), source->column(column_idx)->encoding());
    auto const& sequence = output->column(column_idx)->data_sequence();
    for (unsigned int slot_idx = 0; slot_idx < sequence.num_slots(); ++slot_idx) {
      if (!sequence.slot(slot_idx).buffer.empty()) {
        EXPECT_EQ(sequence.slot(slot_idx).buffer.location(),
                  MemoryLocation::device(target->device()));
      }
    }
  }
  source.reset();
  check_encoded_values(*output, *target);
}

TEST_P(CUDATransportTest, DeepCopyIsIndependentAndPartialRelocationKeepsBorrows)
{
  auto source        = encoded_table(*runtimes_[0]);
  auto const& target = runtimes_[1];
  CUDADeviceGuard const guard{target->device()};
  CUDATransferContext context{target->device(), target->stream()};
  auto copied  = source->copy(target->stream(), target->mr(), target->transport(), context);
  auto partial = source->view();
  std::array requests{BufferRelocationRequest{0, data_buffer},
                      BufferRelocationRequest{2, data_buffer}};
  partial->relocate_to_gpu(
    requests, target->device(), target->stream(), target->mr(), target->transport(), context);
  context.completion()->wait();
  EXPECT_NE(partial->column(0)->data(), source->column(0)->data());
  EXPECT_EQ(partial->column(0)->pos_list(), source->column(0)->pos_list());
  EXPECT_EQ(partial->column(2)->varlen(), source->column(2)->varlen());
  EXPECT_EQ(partial->column(2)->varlen_location(), MemoryLocation::device(runtimes_[0]->device()));
  check_encoded_values(*partial, *target);
  partial.reset();
  source.reset();
  check_encoded_values(*copied, *target);
}

TEST_P(CUDATransportTest, LocalBorrowedBuffersAreReusedAcrossAllocators)
{
  auto source        = encoded_table(*runtimes_[0]);
  auto const& target = runtimes_[0];
  CUDADeviceGuard const guard{target->device()};
  CudaAsyncMemoryResource other_pool{4u << 20};
  CountingTransport transport{target->transport()};
  MaterializeOperator relocate{{{0, all_buffers}, {2, all_buffers}}, {}, {}, &transport};
  std::unique_ptr<Table> output;
  relocate.execute(source->view(), output, target->stream(), other_pool);
  EXPECT_EQ(transport.calls, 0u);
  EXPECT_EQ(output->column(0)->data(), source->column(0)->data());
  EXPECT_EQ(output->column(0)->pos_list(), source->column(0)->pos_list());
  EXPECT_EQ(output->column(2)->varlen(), source->column(2)->varlen());
  EXPECT_FALSE(output->column(0)->data_sequence().slot(0).buffer.owns());
  check_encoded_values(*output, *target);
}

TEST_P(CUDATransportTest, OwningPeerInputCanBeReplacedWithoutForeignStreamFrees)
{
  auto source        = encoded_table(*runtimes_[0]);
  auto const& target = runtimes_[1];
  CUDADeviceGuard const guard{target->device()};
  MaterializeOperator relocate{
    {{0, all_buffers}, {1, all_buffers}, {2, all_buffers}, {3, all_buffers}},
    {},
    {},
    &target->transport()};
  std::unique_ptr<Table> output;
  relocate.execute(std::move(source), output, target->stream(), target->mr());
  target->synchronize();
  check_encoded_values(*output, *target);
}

TEST_P(CUDATransportTest, SeveralHostWorkersSubmitIndependentCopies)
{
  std::vector<Buffer> sources;
  for (auto const& runtime : runtimes_) {
    sources.push_back(make_values(*runtime, {2, 7, 11, 19}));
  }
  std::vector<std::future<void>> workers;
  for (int worker_idx = 0; worker_idx < 4; ++worker_idx) {
    workers.push_back(std::async(std::launch::async, [&, worker_idx] {
      int const destination_idx = worker_idx % 2;
      auto const& runtime       = runtimes_[destination_idx];
      CUDADeviceGuard const guard{runtime->device()};
      rmm::cuda_stream stream;
      CUDATransferContext context{runtime->device(), cuda::stream_ref{stream}};
      for (int iteration = 0; iteration < 12; ++iteration) {
        Buffer copied = sources[1 - destination_idx].copy(
          cuda::stream_ref{stream}, runtime->mr(), runtime->transport(), context);
        EXPECT_EQ(read_values(copied, cuda::stream_ref{stream}), (std::vector<int>{2, 7, 11, 19}));
      }
      context.synchronize();
    }));
  }
  for (auto& worker : workers) {
    worker.get();
  }
}

TEST_P(CUDATransportTest, ExistingCachePinProtectsPeerCopyUntilCompletion)
{
  auto const& owner    = runtimes_[0];
  auto const& receiver = runtimes_[1];
  CUDADeviceGuard const guard{owner->device()};
  auto device_table =
    test::single_col_table(test::make_int32_column({2, 4, 6, 8}, owner->stream()));
  auto host_table = device_table->copy(owner->stream(), owner->host_runtime()->host_mr());
  owner->synchronize();
  DeviceInputCache cache{{.budget_bytes = 16, .minimum_failure_eviction_bytes = 16}};
  cache.bind_memory_resource(owner->mr());
  auto pin = cache.get_or_copy(host_table.get(), 0, data_buffer, owner->stream());
  ASSERT_TRUE(pin);
  owner->synchronize();
  Buffer destination = make_values(*receiver, {0, 0, 0, 0});
  {
    CUDADeviceGuard const receiver_guard{receiver->device()};
    CUDATransferContext context{receiver->device(), receiver->stream()};
    StreamGate gate{receiver->stream()};
    BufferCopy copy{range(pin.column()->data_sequence().slot(0).buffer, 0, 16),
                    range(destination, 0, 16)};
    receiver->transport().copy_async(std::span{&copy, 1}, context);
    auto completed = context.completion();
    {
      CUDADeviceGuard const owner_guard{owner->device()};
      EXPECT_FALSE(cache.handle_allocation_failure(16));
      EXPECT_EQ(cache.stats().resident_bytes, 16u);
    }
    gate.open();
    completed->wait();
  }
  pin.reset();
  EXPECT_TRUE(cache.handle_allocation_failure(16));
  EXPECT_EQ(cache.stats().resident_bytes, 0u);
  CUDADeviceGuard const receiver_guard{receiver->device()};
  EXPECT_EQ(read_values(destination, receiver->stream()), (std::vector<int>{2, 4, 6, 8}));
}

TEST_P(CUDATransportTest, EncodedHostTableCanBeCopiedToAnotherGpu)
{
  auto const& owner    = runtimes_[0];
  auto const& receiver = runtimes_[1];
  auto source          = encoded_table(*owner, true);
  std::unique_ptr<Table> host;
  {
    CUDADeviceGuard const guard{owner->device()};
    CUDATransferContext context{owner->device(), owner->stream()};
    host =
      source->copy(owner->stream(), owner->host_runtime()->host_mr(), owner->transport(), context);
    context.completion()->wait();
  }
  source.reset();
  EXPECT_EQ(host->column(2)->varlen_location(),
            MemoryLocation::host(owner->host_runtime()->node()));
  EXPECT_TRUE(host->column(0)->pos_list()->is_compressed());
  CUDADeviceGuard const guard{receiver->device()};
  CUDATransferContext context{receiver->device(), receiver->stream()};
  auto copied = host->copy(receiver->stream(), receiver->mr(), receiver->transport(), context);
  context.completion()->wait();
  EXPECT_EQ(copied->column(0)->pos_list(), copied->column(3)->pos_list());
  host.reset();
  check_encoded_values(*copied, *receiver);
}

TEST_P(CUDATransportTest, SubmissionFailureDrainsBeforeOwnedStorageIsReleased)
{
  auto const& owner    = runtimes_[0];
  auto const& receiver = runtimes_[1];
  Buffer source        = make_values(*owner, {2, 4, 6, 8});
  Buffer first         = make_values(*receiver, {0, 0, 0, 0});
  Buffer second        = make_values(*receiver, {0, 0, 0, 0});
  CUDADeviceGuard const guard{receiver->device()};
  CUDATransferContext context{receiver->device(), receiver->stream()};
  FailingTransport transport{receiver->transport()};
  {
    StreamGate gate{receiver->stream()};
    std::array copies{BufferCopy{range(source, 0, source.size()), range(first, 0, first.size())},
                      BufferCopy{range(source, 0, source.size()), range(second, 0, second.size())}};
    EXPECT_THROW(transport.copy_async(copies, context), LogicError);
    auto submitted = context.completion();
    EXPECT_EQ(submitted->status(), TransferStatus::pending);
    // Both the caller's owners and its execution context remain alive during failure cleanup.
    gate.open();
    context.synchronize();
    EXPECT_EQ(submitted->status(), TransferStatus::succeeded);
  }
  EXPECT_EQ(read_values(first, receiver->stream()), (std::vector<int>{2, 4, 6, 8}));
  EXPECT_EQ(read_values(second, receiver->stream()), (std::vector<int>{0, 0, 0, 0}));

  auto input = test::single_col_table(
    std::make_unique<Column>(DataType{DataType::INT32}, 4, std::move(source)));
  MaterializeOperator relocate{{{0, all_buffers}}, {}, {}, &transport};
  std::unique_ptr<Table> output;
  EXPECT_THROW(relocate.execute(std::move(input), output, receiver->stream(), receiver->mr()),
               LogicError);
  EXPECT_EQ(output, nullptr);
  EXPECT_EQ(cudaStreamQuery(receiver->stream().get()), cudaSuccess);
  int selected_device = -1;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&selected_device));
  EXPECT_EQ(selected_device, receiver->device().value);
}

INSTANTIATE_TEST_SUITE_P(PoolKinds,
                         CUDATransportTest,
                         ::testing::Values(DevicePoolKind::cuda_async, DevicePoolKind::rmm));
}  // namespace
