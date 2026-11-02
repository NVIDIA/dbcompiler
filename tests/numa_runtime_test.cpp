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

#include "compile_utilities.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/scan_work_queue.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <gtest/gtest.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <numeric>

namespace {
using namespace dbcompiler;
using dbcompiler::test::compile_plan;

void expect_physical_home(void const* pointer, CpuNumaNodeId home)
{
  int node = -1;
  ASSERT_EQ(::syscall(SYS_get_mempolicy, &node, nullptr, 0UL, pointer, MPOL_F_ADDR | MPOL_F_NODE),
            0);
  EXPECT_EQ(node, home.value);
}

std::unique_ptr<Table> integer_partition(Buffer buffer, SizeType rows = 1)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::make_unique<Column>(DataType{DataType::INT32}, rows, std::move(buffer)));
  return std::make_unique<Table>(rows, std::move(columns));
}

Catalog host_catalog(GPURuntime const& runtime)
{
  CUDADeviceGuard const guard{runtime.device()};
  Catalog catalog;
  catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
  for (int partition_idx = 0; partition_idx < 24; ++partition_idx) {
    auto buffer = std::make_unique<rmm::device_buffer>(
      sizeof(int), runtime.stream(), runtime.host_runtime()->host_mr());
    std::memcpy(buffer->data(), &partition_idx, sizeof(int));
    catalog.append_partition("input", integer_partition(Buffer{std::move(buffer)}));
  }
  return catalog;
}

std::shared_ptr<PlanNode> sort_plan(bool cached = false)
{
  auto scan = std::make_shared<TableScanNode>(
    "input",
    std::vector<std::string>{"value"},
    cached ? std::vector<TableScanNode::CachedColumn>{{"value", data_buffer}}
           : std::vector<TableScanNode::CachedColumn>{});
  return std::make_shared<SortNode>(scan, std::vector<SortNode::Key>{{0}});
}

class NumaRuntimeTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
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
    ASSERT_NE(runtimes[0]->host_runtime(), nullptr);
    ASSERT_NE(runtimes[1]->host_runtime(), nullptr);
  }
  void TearDown() override
  {
    runtimes.clear();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
  std::vector<std::shared_ptr<GPURuntime>> runtimes;
};

TEST_F(NumaRuntimeTest, HostAndPinnedPoolBuffersHaveTheirActualHome)
{
  for (auto const& runtime : runtimes) {
    // RMM creates stream-ordering events during allocation. Initialize each pool and stream's
    // allocator bookkeeping on the stream's GPU, then test placement under another current GPU.
    CUDADeviceGuard const guard{runtime->device()};
    auto host               = runtime->host_runtime();
    std::size_t const bytes = 3 * static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    auto allocation =
      std::make_unique<rmm::device_buffer>(bytes, runtime->stream(), host->host_mr());
    Buffer buffer;
    {
      CUDADeviceGuard const other_gpu{GPUDeviceId{1 - runtime->device().value}};
      buffer = Buffer{std::move(allocation)};
      EXPECT_EQ(buffer.location(), MemoryLocation::host(host->node()));
      EXPECT_EQ(buffer.view().slice(64, 128).location(), buffer.location());
    }
    for (std::size_t offset : {std::size_t{0}, bytes / 2, bytes - 1}) {
      expect_physical_home(static_cast<std::byte const*>(buffer.data()) + offset, host->node());
    }
    Buffer copied;
    {
      CUDADeviceGuard const other_gpu{GPUDeviceId{1 - runtime->device().value}};
      copied = buffer.copy(runtime->stream(), host->host_mr());
    }
    runtime->stream().sync();
    EXPECT_EQ(copied.location(), buffer.location());
    expect_physical_home(copied.data(), host->node());

    rmm::device_buffer staging{bytes, runtime->stream(), host->staging_mr()};
    EXPECT_EQ(pointer_memory_location(staging.data()), buffer.location());
    expect_physical_home(staging.data(), host->node());
    cudaPointerAttributes attributes{};
    DBCOMPILER_CUDA_TRY(cudaPointerGetAttributes(&attributes, staging.data()));
    EXPECT_EQ(attributes.type, cudaMemoryTypeHost);
  }
}

TEST_F(NumaRuntimeTest, RepeatedLocalQueriesRestoreAffinityAndRejectRemoteInput)
{
  std::vector<Catalog> catalogs;
  for (auto const& runtime : runtimes) {
    catalogs.push_back(host_catalog(*runtime));
  }
  CompiledQuery query                      = compile_plan(*sort_plan(true), catalogs[0], runtimes);
  std::vector<int> const original_affinity = current_cpu_affinity();
  for (int iteration = 0; iteration < 4; ++iteration) {
    int const device    = iteration % 2;
    auto const& runtime = runtimes[device];
    CUDADeviceGuard const caller{GPUDeviceId{1 - device}};
    auto result = query.execute(catalogs[device], *runtime, {.num_threads = 3});
    EXPECT_EQ(current_cpu_affinity(), original_affinity);
    auto converted = to_cudf(std::move(result), *runtime);
    std::vector<int> values(24);
    {
      CUDADeviceGuard const read_guard{runtime->device()};
      DBCOMPILER_CUDA_TRY(cudaMemcpy(values.data(),
                                     converted->view().column(0).data<int>(),
                                     values.size() * sizeof(int),
                                     cudaMemcpyDeviceToHost));
    }
    std::vector<int> expected(24);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT_EQ(values, expected);
  }
  if (runtimes[0]->host_runtime()->node() != runtimes[1]->host_runtime()->node()) {
    EXPECT_THROW((void)query.execute(catalogs[0], *runtimes[1], {.num_threads = 3}),
                 NotImplementedError);
    EXPECT_EQ(current_cpu_affinity(), original_affinity);
  }
  for (auto const& runtime : runtimes) {
    runtime->clear_input_cache();
  }
}

TEST_F(NumaRuntimeTest, UnknownHostPlacementIsRejected)
{
  int value = 7;
  Catalog catalog;
  catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
  catalog.append_partition(
    "input",
    integer_partition(Buffer{&value, sizeof(value), runtimes[0]->mr(), MemoryLocation::host()}));
  CompiledQuery query = compile_plan(*sort_plan(), catalog, runtimes);
  EXPECT_THROW((void)query.execute(catalog, *runtimes[0]), NotImplementedError);
}

class AffinitySource : public Operator {
 public:
  OperatorState execute(std::unique_ptr<Table>,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref,
                        rmm::device_async_resource_ref) override
  {
    output.reset();
    std::lock_guard const lock{mutex};
    observed.push_back(current_cpu_affinity());
    return OperatorState::finished;
  }
  std::mutex mutex;
  std::vector<std::vector<int>> observed;
};

TEST_F(NumaRuntimeTest, EveryWorkerRunsOnNearbyAllowedCPUs)
{
  for (auto const& runtime : runtimes) {
    AffinitySource source;
    AffinitySource sink;
    std::array<Operator*, 2> pipeline{&source, &sink};
    std::vector<int> const before = current_cpu_affinity();
    runtime->workers().execute(pipeline, 4, runtime->stream(), runtime->mr());
    ASSERT_EQ(source.observed.size(), 4);
    for (auto const& observed : source.observed) {
      EXPECT_FALSE(observed.empty());
      for (int cpu : observed) {
        auto const& cpus = runtime->host_runtime()->cpus();
        EXPECT_NE(std::find(cpus.begin(), cpus.end(), cpu), cpus.end());
      }
    }
    EXPECT_EQ(current_cpu_affinity(), before);
  }
}

TEST_F(NumaRuntimeTest, RawFileCacheUsesNodeLocalStagingWithoutNvcomp)
{
  std::filesystem::path const path = std::filesystem::temp_directory_path() /
                                     ("dbcompiler-numa-cache-" + std::to_string(::getpid()));
  std::vector<char> const contents(65536, 'n');
  {
    std::ofstream file{path, std::ios::binary};
    file.write(contents.data(), contents.size());
  }
  for (auto const& runtime : runtimes) {
    CUDADeviceGuard const guard{runtime->device()};
    io::IOCacheConfig config;
    config.budget_bytes = contents.size() * 2;
    io::IOCache cache{config, runtime->host_runtime()->staging_mr()};
    auto first  = cache.get_chunk(path.string(), 0, contents.size());
    auto second = cache.get_chunk(path.string(), 0, contents.size());
    EXPECT_EQ(first.data(), second.data());
    EXPECT_EQ(std::memcmp(first.data(), contents.data(), contents.size()), 0);
    EXPECT_EQ(pointer_memory_location(first.data()).numa_node_id(),
              runtime->host_runtime()->node());
    expect_physical_home(first.data(), runtime->host_runtime()->node());
  }
  std::filesystem::remove(path);
}

MachineTopology shared_node_topology()
{
  CpuNumaTopology cpus{{{CpuNumaNodeId{3}, {0, 1}, 1024}, {CpuNumaNodeId{11}, {2, 3}, 1024}}, 16};
  return MachineTopology{std::move(cpus),
                         {{GPUDeviceId{5}, CpuNumaNodeId{3}, 1024},
                          {GPUDeviceId{9}, CpuNumaNodeId{3}, 1024},
                          {GPUDeviceId{13}, CpuNumaNodeId{11}, 1024}},
                         {{true, true, true}, {true, true, true}, {true, true, true}}};
}

// Synthetic placement metadata is used only to test assignment. These buffers are never read by
// a GPU. Physical NUMA placement is checked separately with real node-bound allocations above.
Catalog synthetic_catalog(std::vector<int> const& values)
{
  Catalog catalog;
  catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
  for (std::size_t partition_idx = 0; partition_idx < values.size(); ++partition_idx) {
    CpuNumaNodeId const node{partition_idx % 3 == 2 ? 11 : 3};
    catalog.append_partition("input",
                             integer_partition(Buffer{&values[partition_idx],
                                                      sizeof(int),
                                                      rmm::mr::get_current_device_resource_ref(),
                                                      MemoryLocation::host(node)}));
  }
  return catalog;
}

TEST(ScanWorkAssignmentTest, SeveralGPUsAndWorkersClaimEachPartitionOnce)
{
  std::vector<int> values(3000);
  std::iota(values.begin(), values.end(), 0);
  Catalog catalog                = synthetic_catalog(values);
  MachineTopology const topology = shared_node_topology();
  std::array const devices{GPUDeviceId{5}, GPUDeviceId{9}, GPUDeviceId{13}};
  ScanWorkAssignment assignment{catalog, "input", devices, topology};
  std::vector<std::unique_ptr<TableScanOperator>> scans;
  for (GPUDeviceId device : devices) {
    scans.push_back(std::make_unique<TableScanOperator>(
      &catalog, "input", std::vector<SizeType>{0}, assignment.for_device(device)));
  }
  std::vector<std::future<std::vector<int>>> workers;
  for (std::size_t worker_idx = 0; worker_idx < 12; ++worker_idx) {
    std::size_t const device_idx = worker_idx % devices.size();
    workers.push_back(std::async(std::launch::async, [&, device_idx] {
      std::vector<int> claimed;
      while (true) {
        std::unique_ptr<Table> result;
        OperatorState const state =
          scans[device_idx]->execute(nullptr,
                                     result,
                                     cuda::stream_ref{cudaStream_t{nullptr}},
                                     rmm::mr::get_current_device_resource_ref());
        if (result != nullptr) {
          int const value = *static_cast<int const*>(result->column(0)->data());
          EXPECT_EQ(static_cast<std::size_t>(value % 3), device_idx);
          claimed.push_back(value);
        }
        if (state == OperatorState::finished) { break; }
      }
      return claimed;
    }));
  }
  std::vector<int> combined;
  for (auto& worker : workers) {
    auto claimed = worker.get();
    combined.insert(combined.end(), claimed.begin(), claimed.end());
  }
  std::sort(combined.begin(), combined.end());
  EXPECT_EQ(combined, values);
}

TEST(ScanWorkAssignmentTest, LogicalScansAndQueryRunsHaveIndependentProgress)
{
  std::vector<int> const values{0, 1, 2, 3, 4, 5};
  Catalog catalog                = synthetic_catalog(values);
  MachineTopology const topology = shared_node_topology();
  std::array const devices{GPUDeviceId{5}, GPUDeviceId{9}, GPUDeviceId{13}};
  for (int iteration = 0; iteration < 3; ++iteration) {
    ScanWorkAssignment left{catalog, "input", devices, topology};
    ScanWorkAssignment right{catalog, "input", devices, topology};
    EXPECT_EQ(left.for_device(devices[0]).claim(), 0);
    EXPECT_EQ(left.for_device(devices[1]).claim(), 1);
    EXPECT_EQ(right.for_device(devices[0]).claim(), 0);
    EXPECT_EQ(right.for_device(devices[1]).claim(), 1);
    EXPECT_EQ(left.for_device(devices[2]).claim(), 2);
  }
}

TEST(ScanWorkAssignmentTest, MissingCoverageAndUnknownAffinityFail)
{
  std::vector<int> const values{0, 1, 2};
  Catalog catalog                = synthetic_catalog(values);
  MachineTopology const topology = shared_node_topology();
  std::array const local_only{GPUDeviceId{5}, GPUDeviceId{9}};
  EXPECT_THROW((ScanWorkAssignment{catalog, "input", local_only, topology}), NotImplementedError);
  std::array const duplicate{GPUDeviceId{5}, GPUDeviceId{5}};
  EXPECT_THROW((ScanWorkAssignment{catalog, "input", duplicate, topology}), LogicError);
  EXPECT_THROW((ScanWorkAssignment{catalog, "input", {}, topology}), LogicError);
  MachineTopology unknown{
    topology.cpu_topology(), {{GPUDeviceId{5}, std::nullopt, 1024}}, {{true}}};
  std::array const one{GPUDeviceId{5}};
  EXPECT_THROW((ScanWorkAssignment{catalog, "input", one, unknown}), NotImplementedError);
}

TEST(ScanWorkAssignmentTest, EmptyInputHasNoWork)
{
  Catalog catalog;
  catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
  MachineTopology const topology = shared_node_topology();
  std::array const devices{GPUDeviceId{5}, GPUDeviceId{9}};
  ScanWorkAssignment assignment{catalog, "input", devices, topology};
  EXPECT_FALSE(assignment.for_device(devices[0]).claim());
  EXPECT_FALSE(assignment.for_device(devices[1]).has_more());
}
}  // namespace
