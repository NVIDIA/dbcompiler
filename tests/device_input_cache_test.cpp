/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Tests of the device cache for host-resident input columns. They set up the memory stack the
// cache is designed for -- catalog partitions in host memory, execution in a device pool wrapped
// in the failure-callback adaptor -- and then drive it both directly and through compiled queries.
// The device pool is deliberately small so that eviction, pinning, and the give-up path are
// reachable without allocating gigabytes.

#include "compile_utilities.hpp"
#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/cached_table_scan.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/failure_callback_resource_adaptor.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace dbcompiler;
using dbcompiler::test::compile_plan;
using dbcompiler::test::read_column;
using dbcompiler::test::read_strings;

using DevicePool            = CudaAsyncMemoryResource;
using LimitedDevicePool     = rmm::mr::limiting_resource_adaptor;
using CacheEvictingResource = rmm::mr::failure_callback_resource_adaptor<>;

constexpr std::size_t mebibyte = std::size_t{1} << 20;

TEST(PercentOfTotalDeviceMemoryTest, UsesTotalDeviceMemory)
{
  std::pair<std::size_t, std::size_t> const device_memory = rmm::available_device_memory();
  std::size_t const total_bytes                           = device_memory.second;
  std::size_t const expected_bytes                        = rmm::align_down(
    (total_bytes / 100) * 90 + ((total_bytes % 100) * 90) / 100, rmm::CUDA_ALLOCATION_ALIGNMENT);

  EXPECT_EQ(percent_of_total_device_memory(90), expected_bytes);
}

TEST(PercentOfTotalDeviceMemoryTest, RejectsInvalidPercentages)
{
  EXPECT_THROW(static_cast<void>(percent_of_total_device_memory(0)), LogicError);
  EXPECT_THROW(static_cast<void>(percent_of_total_device_memory(101)), LogicError);
}

TEST(CudaAsyncMemoryResourceTest, EnforcesRequestedCap)
{
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  constexpr std::size_t pool_bytes = 64 * mebibyte;
  CudaAsyncMemoryResource pool(pool_bytes);

  void* const allocation = pool.allocate(cuda::stream_ref{cudaStream_t{nullptr}}, pool_bytes);
  EXPECT_THROW(
    static_cast<void>(pool.allocate(cuda::stream_ref{cudaStream_t{nullptr}}, pool_bytes)),
    rmm::bad_alloc);
  pool.deallocate(cuda::stream_ref{cudaStream_t{nullptr}}, allocation, pool_bytes);
}

/**
 * @brief The memory stack the cache is designed for, sized by the derived fixture.
 *
 * Input columns live in pinned host memory, which the GPU reads zero-copy exactly as it reads the
 * THP-backed host pool of a `--input-location host` run. Execution allocates from a CUDA async pool
 * behind a test-only fixed-size limiter and the failure-callback adaptor, so an allocation the
 * limit cannot satisfy shrinks the cache and retries rather than failing outright.
 */
class DeviceInputCacheTestBase : public ::testing::Test {
 protected:
  /// Size of the device pool. Small enough that the tests can fill it on purpose.
  [[nodiscard]] virtual std::size_t pool_bytes() const = 0;
  [[nodiscard]] virtual std::size_t cache_budget_bytes() const { return 0; }

  void SetUp() override
  {
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
    device_pool_         = std::make_unique<DevicePool>(pool_bytes());
    limited_device_pool_ = std::make_unique<LimitedDevicePool>(*device_pool_, pool_bytes());
    DeviceInputCacheConfig cache_config;
    cache_config.budget_bytes                   = cache_budget_bytes();
    cache_config.minimum_failure_eviction_bytes = pool_bytes() / 5;
    cache_                                      = std::make_unique<DeviceInputCache>(cache_config);
    device_mr_                                  = std::make_unique<CacheEvictingResource>(
      *limited_device_pool_, &evict_on_allocation_failure, cache_.get());
    cache_->bind_memory_resource(*device_mr_);
    previous_mr_ = rmm::mr::set_current_device_resource(*device_mr_);
    int device = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
    auto const node = MachineTopology::discover().host_node(GPUDeviceId{device});
    ASSERT_TRUE(node.has_value());
    host_mr_ = std::make_unique<THPHostMemoryResource>(*node, 2 * mebibyte, true);
  }

  void TearDown() override
  {
    if (previous_mr_.has_value()) {
      rmm::mr::set_current_device_resource(std::move(*previous_mr_));
    }
    // Reverse construction order: the cache hands its device memory back through the adaptor and
    // pool, so those have to still exist.
    catalog_.reset();
    cache_.reset();
    device_mr_.reset();
    limited_device_pool_.reset();
    device_pool_.reset();
    host_mr_.reset();
  }

  [[nodiscard]] cuda::stream_ref stream() const { return cuda::stream_ref{cudaStream_t{nullptr}}; }
  /// The resource execution allocates from: the adaptor, never the pool it wraps.
  [[nodiscard]] rmm::device_async_resource_ref mr() const { return *device_mr_; }
  /// Where the catalog partitions live, standing in for host-resident input.
  [[nodiscard]] rmm::device_async_resource_ref host_mr() const { return *host_mr_; }
  [[nodiscard]] DeviceInputCache& cache() const { return *cache_; }

  /// Copies host values into a host-resident buffer. The resource is host-accessible, so this is a
  /// plain memcpy rather than a CUDA copy.
  template <typename T>
  [[nodiscard]] Buffer make_host_buffer(std::vector<T> const& values) const
  {
    auto storage =
      std::make_unique<rmm::device_buffer>(values.size() * sizeof(T), stream(), host_mr());
    std::memcpy(storage->data(), values.data(), values.size() * sizeof(T));
    return Buffer{std::move(storage)};
  }

  [[nodiscard]] std::unique_ptr<Column> make_host_int64_column(
    std::vector<std::int64_t> const& values) const
  {
    return std::make_unique<Column>(
      DataType{DataType::INT64}, static_cast<SizeType>(values.size()), make_host_buffer(values));
  }

  /// Registers a two-column table whose partitions live in host memory.
  Catalog& make_sales_catalog(std::vector<std::vector<std::int64_t>> const& store_partitions,
                              std::vector<std::vector<std::int64_t>> const& amount_partitions)
  {
    catalog_ = std::make_unique<Catalog>();
    catalog_->register_table(
      "sales", {{"store", DataType{DataType::INT64}}, {"amount", DataType{DataType::INT64}}});
    for (std::size_t partition_idx = 0; partition_idx < store_partitions.size(); ++partition_idx) {
      std::vector<std::unique_ptr<Column>> columns;
      columns.push_back(make_host_int64_column(store_partitions[partition_idx]));
      columns.push_back(make_host_int64_column(amount_partitions[partition_idx]));
      catalog_->append_partition("sales", dbcompiler::test::make_table(std::move(columns)));
    }
    return *catalog_;
  }

  [[nodiscard]] Table const* partition(std::string const& table_name, std::size_t idx) const
  { return catalog_->get_partitions(table_name)[idx].get(); }

  std::unique_ptr<Catalog> catalog_;

 private:
  std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> previous_mr_;
  std::unique_ptr<DevicePool> device_pool_;
  std::unique_ptr<LimitedDevicePool> limited_device_pool_;
  std::unique_ptr<DeviceInputCache> cache_;
  std::unique_ptr<CacheEvictingResource> device_mr_;
  std::unique_ptr<THPHostMemoryResource> host_mr_;
};

/// A pool small enough that one cached column plus one scratch allocation cannot both fit.
class TinyPoolTest : public DeviceInputCacheTestBase {
 protected:
  /// Each column is half the pool, so caching one leaves too little for a three-quarter-pool
  /// scratch allocation, and evicting it leaves enough.
  static constexpr std::size_t entry_bytes   = 2 * mebibyte;
  static constexpr std::size_t entry_rows    = entry_bytes / sizeof(std::int64_t);
  static constexpr std::size_t scratch_bytes = 3 * mebibyte;

  [[nodiscard]] std::size_t pool_bytes() const override { return 4 * mebibyte; }

  /// One partition of two `entry_bytes` INT64 columns.
  Catalog& make_half_pool_catalog()
  {
    std::vector<std::int64_t> values(entry_rows);
    std::iota(values.begin(), values.end(), 0);
    return make_sales_catalog({values}, {values});
  }
};

/// A tiny pool whose cache may consume at most one half-pool column.
class HardBudgetTest : public TinyPoolTest {
 protected:
  [[nodiscard]] std::size_t cache_budget_bytes() const override { return entry_bytes; }
};

/// A pool with room for ordinary query execution, for the end-to-end comparisons.
class QueryPoolTest : public DeviceInputCacheTestBase {
 protected:
  [[nodiscard]] std::size_t pool_bytes() const override { return 512 * mebibyte; }
};

// SELECT store, SUM(amount), COUNT(*) FROM sales GROUP BY store, with `cached` naming the scan
// columns to keep device-resident.
std::shared_ptr<AggregationNode const> make_sales_plan(
  std::vector<TableScanNode::CachedColumn> cached)
{
  auto scan = std::make_shared<TableScanNode>(
    "sales", std::vector<std::string>{"store", "amount"}, std::move(cached));
  auto store  = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  auto amount = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT64});
  return std::make_shared<AggregationNode>(
    scan,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{amount, AggregationNode::AggregateFunction::SUM},
                                            {nullptr, AggregationNode::AggregateFunction::COUNT}},
    std::vector<std::shared_ptr<Expression const>>{store},
    AggregationNode::Tuning{});
}

struct GroupRow {
  std::int64_t sum;
  std::int64_t count;
  bool operator==(GroupRow const&) const = default;
};

std::map<std::int64_t, GroupRow> read_groups(Table const& result, cuda::stream_ref stream)
{
  std::vector<std::int64_t> const keys =
    read_column<std::int64_t>(result.column(0), result.num_rows(), stream);
  std::vector<std::int64_t> const sums =
    read_column<std::int64_t>(result.column(1), result.num_rows(), stream);
  std::vector<std::int64_t> const counts =
    read_column<std::int64_t>(result.column(2), result.num_rows(), stream);
  std::map<std::int64_t, GroupRow> groups;
  for (SizeType row_idx = 0; row_idx < result.num_rows(); ++row_idx) {
    groups[keys[row_idx]] = GroupRow{sums[row_idx], counts[row_idx]};
  }
  return groups;
}

TEST_F(TinyPoolTest, HitReturnsTheSameDeviceBuffers)
{
  make_sales_catalog({{1, 2, 3, 4}}, {{10, 20, 30, 40}});
  Table const* const sales = partition("sales", 0);

  CachedDeviceColumnHandle first = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(first);
  void const* const cached_data = first.column()->data();
  EXPECT_NE(cached_data, sales->column(0)->data());
  EXPECT_TRUE(first.column()->data_memory_resource() == mr());

  CachedDeviceColumnHandle second = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(second);
  EXPECT_EQ(second.column()->data(), cached_data);

  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.misses, 1u);
  EXPECT_EQ(stats.hits, 1u);
  EXPECT_EQ(stats.num_entries, 1u);
}

TEST_F(TinyPoolTest, AlreadyLocalBufferDoesNotCreateCacheEntry)
{
  std::unique_ptr<Table> device_table =
    dbcompiler::test::single_col_table(dbcompiler::test::make_int64_column({1, 2, 3, 4}, stream()));

  CachedDeviceColumnHandle const handle =
    cache().get_or_copy(device_table.get(), 0, data_buffer, stream());

  EXPECT_FALSE(handle);
  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.misses, 0u);
  EXPECT_EQ(stats.resident_bytes, 0u);
  EXPECT_EQ(stats.num_entries, 0u);
}

TEST_F(TinyPoolTest, DifferentColumnsAreDifferentEntries)
{
  make_sales_catalog({{1, 2, 3, 4}}, {{10, 20, 30, 40}});
  Table const* const sales = partition("sales", 0);

  CachedDeviceColumnHandle store  = cache().get_or_copy(sales, 0, data_buffer, stream());
  CachedDeviceColumnHandle amount = cache().get_or_copy(sales, 1, data_buffer, stream());
  ASSERT_TRUE(store);
  ASSERT_TRUE(amount);
  EXPECT_NE(store.column()->data(), amount.column()->data());
  EXPECT_EQ(cache().stats().misses, 2u);
  EXPECT_EQ(cache().stats().num_entries, 2u);
}

TEST_F(TinyPoolTest, CacheEntryKeyRequiresOneBufferBit)
{
  make_sales_catalog({{1, 2, 3, 4}}, {{10, 20, 30, 40}});
  Table const* const sales = partition("sales", 0);

  EXPECT_THROW(static_cast<void>(cache().get_or_copy(sales, 0, all_buffers, stream())), LogicError);
}

TEST_F(TinyPoolTest, MemoryResourceMustBeBoundBeforeUse)
{
  make_sales_catalog({{1, 2, 3, 4}}, {{10, 20, 30, 40}});
  Table const* const sales = partition("sales", 0);
  DeviceInputCache unbound_cache;

  EXPECT_FALSE(unbound_cache.is_bound_to(mr()));
  EXPECT_THROW(static_cast<void>(unbound_cache.get_or_copy(sales, 0, data_buffer, stream())),
               LogicError);
}

TEST_F(TinyPoolTest, MemoryResourceCannotBeRebound)
{
  EXPECT_TRUE(cache().is_bound_to(mr()));
  EXPECT_FALSE(cache().is_bound_to(host_mr()));
  EXPECT_THROW(cache().bind_memory_resource(host_mr()), LogicError);

  EXPECT_TRUE(cache().is_bound_to(mr()));
  EXPECT_FALSE(cache().is_bound_to(host_mr()));
}

TEST_F(TinyPoolTest, AllocationFailureEvictsConfiguredByteBatch)
{
  constexpr std::size_t entry_bytes = mebibyte / 4;
  constexpr std::size_t entry_rows  = entry_bytes / sizeof(std::int64_t);
  constexpr std::size_t num_entries = 10;
  std::vector<std::int64_t> values(entry_rows, 7);
  std::vector<std::vector<std::int64_t>> partitions(num_entries, values);
  make_sales_catalog(partitions, partitions);

  for (std::size_t partition_idx = 0; partition_idx < num_entries; ++partition_idx) {
    CachedDeviceColumnHandle const pin =
      cache().get_or_copy(partition("sales", partition_idx), 0, data_buffer, stream());
    ASSERT_TRUE(pin);
  }
  ASSERT_EQ(cache().stats().resident_bytes, num_entries * entry_bytes);

  // The one-byte failure still reclaims the configured 20% floor: four 256-KiB entries.
  EXPECT_TRUE(cache().handle_allocation_failure(1));
  DeviceInputCacheStats stats = cache().stats();
  EXPECT_EQ(stats.evictions, 4u);
  EXPECT_EQ(stats.resident_bytes, 6 * entry_bytes);

  // A request larger than the floor drives the target and removes five more entries in one batch.
  EXPECT_TRUE(cache().handle_allocation_failure(5 * entry_bytes));
  stats = cache().stats();
  EXPECT_EQ(stats.evictions, 9u);
  EXPECT_EQ(stats.resident_bytes, entry_bytes);
  EXPECT_EQ(stats.num_entries, 1u);
}

TEST_F(HardBudgetTest, PinnedEntryPreventsAdmissionPastBudget)
{
  make_half_pool_catalog();
  Table const* const sales = partition("sales", 0);

  CachedDeviceColumnHandle const store = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(store);
  CachedDeviceColumnHandle const amount = cache().get_or_copy(sales, 1, data_buffer, stream());
  EXPECT_FALSE(amount);

  DeviceInputCacheStats stats = cache().stats();
  EXPECT_EQ(stats.misses, 1u);
  EXPECT_EQ(stats.fallbacks, 1u);
  EXPECT_EQ(stats.evictions, 0u);
  EXPECT_EQ(stats.resident_bytes, entry_bytes);
  EXPECT_EQ(stats.num_entries, 1u);

  CachedDeviceColumnHandle const store_hit = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(store_hit);
  stats = cache().stats();
  EXPECT_EQ(stats.hits, 1u);
  EXPECT_EQ(stats.resident_bytes, entry_bytes);
}

TEST_F(HardBudgetTest, UnpinnedEntryIsEvictedBeforeAdmission)
{
  make_half_pool_catalog();
  Table const* const sales = partition("sales", 0);

  CachedDeviceColumnHandle store = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(store);
  store.reset();

  CachedDeviceColumnHandle const amount = cache().get_or_copy(sales, 1, data_buffer, stream());
  ASSERT_TRUE(amount);

  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.misses, 2u);
  EXPECT_EQ(stats.fallbacks, 0u);
  EXPECT_EQ(stats.evictions, 1u);
  EXPECT_EQ(stats.resident_bytes, entry_bytes);
  EXPECT_EQ(stats.num_entries, 1u);
}

TEST_F(HardBudgetTest, OversizedEntryDoesNotEvictExistingEntries)
{
  constexpr std::size_t small_bytes = mebibyte;
  constexpr std::size_t large_bytes = 3 * mebibyte;
  constexpr std::size_t small_rows  = small_bytes / sizeof(std::int64_t);
  constexpr std::size_t large_rows  = large_bytes / sizeof(std::int64_t);
  std::vector<std::int64_t> const small_values(small_rows, 1);
  std::vector<std::int64_t> const large_values(large_rows, 2);
  make_sales_catalog({small_values, large_values}, {small_values, large_values});

  CachedDeviceColumnHandle small =
    cache().get_or_copy(partition("sales", 0), 0, data_buffer, stream());
  ASSERT_TRUE(small);
  small.reset();
  ASSERT_EQ(cache().stats().resident_bytes, small_bytes);

  CachedDeviceColumnHandle const oversized =
    cache().get_or_copy(partition("sales", 1), 0, data_buffer, stream());
  EXPECT_FALSE(oversized);

  DeviceInputCacheStats stats = cache().stats();
  EXPECT_EQ(stats.misses, 1u);
  EXPECT_EQ(stats.fallbacks, 1u);
  EXPECT_EQ(stats.evictions, 0u);
  EXPECT_EQ(stats.resident_bytes, small_bytes);
  EXPECT_EQ(stats.num_entries, 1u);

  CachedDeviceColumnHandle const small_hit =
    cache().get_or_copy(partition("sales", 0), 0, data_buffer, stream());
  ASSERT_TRUE(small_hit);
  stats = cache().stats();
  EXPECT_EQ(stats.hits, 1u);
}

TEST_F(HardBudgetTest, ImpossibleAdmissionDoesNotPartiallyEvict)
{
  constexpr std::size_t small_bytes = mebibyte;
  constexpr std::size_t small_rows  = small_bytes / sizeof(std::int64_t);
  std::vector<std::int64_t> const small_values(small_rows, 1);
  std::vector<std::int64_t> const large_values(entry_rows, 2);
  make_sales_catalog({small_values, small_values, large_values},
                     {small_values, small_values, large_values});

  CachedDeviceColumnHandle first =
    cache().get_or_copy(partition("sales", 0), 0, data_buffer, stream());
  ASSERT_TRUE(first);
  first.reset();
  CachedDeviceColumnHandle const pinned =
    cache().get_or_copy(partition("sales", 1), 0, data_buffer, stream());
  ASSERT_TRUE(pinned);
  ASSERT_EQ(cache().stats().resident_bytes, entry_bytes);

  CachedDeviceColumnHandle const rejected =
    cache().get_or_copy(partition("sales", 2), 0, data_buffer, stream());
  EXPECT_FALSE(rejected);

  DeviceInputCacheStats stats = cache().stats();
  EXPECT_EQ(stats.misses, 2u);
  EXPECT_EQ(stats.fallbacks, 1u);
  EXPECT_EQ(stats.evictions, 0u);
  EXPECT_EQ(stats.resident_bytes, entry_bytes);
  EXPECT_EQ(stats.num_entries, 2u);

  CachedDeviceColumnHandle const first_hit =
    cache().get_or_copy(partition("sales", 0), 0, data_buffer, stream());
  ASSERT_TRUE(first_hit);
  stats = cache().stats();
  EXPECT_EQ(stats.hits, 1u);
}

TEST_F(TinyPoolTest, CachedScanPerBufferPoliciesReuseEntries)
{
  std::vector<std::string> const regions = {"northern-hemisphere-region",
                                            "southern-hemisphere-region"};
  catalog_                               = std::make_unique<Catalog>();
  catalog_->register_table("regions", {{"name", DataType{DataType::STRING}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_string_column(regions, stream(), host_mr()));
    catalog_->append_partition("regions", dbcompiler::test::make_table(std::move(columns)));
  }

  CachedColumnPinSet escaping_pins;
  {
    CachedTableScanOperator combined_scan{
      catalog_.get(),
      "regions",
      {0},
      {CachedBufferReleasePolicy{/* data */ CachedBufferReleaseClass::escaping,
                                 /* varlen */ CachedBufferReleaseClass::escaping,
                                 /* position list */ std::nullopt,
                                 /* validity */ std::nullopt}},
      &cache(),
      &escaping_pins};
    std::unique_ptr<Table> output;
    EXPECT_EQ(combined_scan.execute(nullptr, output, stream(), mr()), OperatorState::finished);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(read_strings(output->column(0), output->num_rows(), stream(), mr()), regions);
    output.reset();
    combined_scan.finalize(stream(), mr());
  }

  DeviceInputCacheStats const combined_stats = cache().stats();
  EXPECT_EQ(combined_stats.misses, 2u);
  EXPECT_EQ(combined_stats.hits, 0u);
  EXPECT_EQ(combined_stats.num_entries, 2u);
  escaping_pins.clear();

  {
    CachedTableScanOperator split_scan{
      catalog_.get(),
      "regions",
      {0},
      {CachedBufferReleasePolicy{/* data */ CachedBufferReleaseClass::streaming,
                                 /* varlen */ CachedBufferReleaseClass::escaping,
                                 /* position list */ std::nullopt,
                                 /* validity */ std::nullopt}},
      &cache(),
      &escaping_pins};
    std::unique_ptr<Table> output;
    EXPECT_EQ(split_scan.execute(nullptr, output, stream(), mr()), OperatorState::finished);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(read_strings(output->column(0), output->num_rows(), stream(), mr()), regions);
    output.reset();
    split_scan.finalize(stream(), mr());
  }

  DeviceInputCacheStats const split_stats = cache().stats();
  EXPECT_EQ(split_stats.misses, 2u);
  EXPECT_EQ(split_stats.hits, 2u);
  EXPECT_EQ(split_stats.num_entries, 2u);
  EXPECT_EQ(split_stats.resident_bytes, combined_stats.resident_bytes);
}

TEST_F(TinyPoolTest, CachedScanRoutesEachReleaseClassIndependently)
{
  std::vector<std::vector<std::string>> const region_partitions = {
    {"northern-hemisphere-region", "southern-hemisphere-region"},
    {"equatorial-region-of-earth", "northern-hemisphere-region"}};
  catalog_ = std::make_unique<Catalog>();
  catalog_->register_table(
    "regions", {{"name", DataType{DataType::STRING}}, {"id", DataType{DataType::INT64}}});
  for (std::vector<std::string> const& regions : region_partitions) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_string_column(regions, stream(), host_mr()));
    columns.push_back(make_host_int64_column({10, 20}));
    catalog_->append_partition("regions", dbcompiler::test::make_table(std::move(columns)));
  }

  CachedColumnPinSet escaping_pins;
  {
    CachedTableScanOperator scan{
      catalog_.get(),
      "regions",
      {0, 1},
      {CachedBufferReleasePolicy{/* data */ CachedBufferReleaseClass::streaming,
                                 /* varlen */ CachedBufferReleaseClass::escaping,
                                 /* position list */ std::nullopt,
                                 /* validity */ std::nullopt},
       CachedBufferReleasePolicy{/* data */ CachedBufferReleaseClass::pipeline_retained,
                                 /* varlen */ std::nullopt,
                                 /* position list */ std::nullopt,
                                 /* validity */ std::nullopt}},
      &cache(),
      &escaping_pins};

    std::unique_ptr<Table> output;
    EXPECT_EQ(scan.execute(nullptr, output, stream(), mr()), OperatorState::has_more_output);
    ASSERT_NE(output, nullptr);
    EXPECT_NE(output->column(0)->data(), partition("regions", 0)->column(0)->data());
    EXPECT_NE(output->column(0)->varlen(), partition("regions", 0)->column(0)->varlen());
    EXPECT_NE(output->column(1)->data(), partition("regions", 0)->column(1)->data());
    EXPECT_EQ(read_strings(output->column(0), output->num_rows(), stream(), mr()),
              region_partitions[0]);
    output.reset();

    EXPECT_EQ(scan.execute(nullptr, output, stream(), mr()), OperatorState::finished);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(read_strings(output->column(0), output->num_rows(), stream(), mr()),
              region_partitions[1]);
    output.reset();
    scan.finalize(stream(), mr());

    ASSERT_EQ(cache().stats().num_entries, 3 * region_partitions.size());
    cache().clear();
    EXPECT_EQ(cache().stats().num_entries, 2 * region_partitions.size());
  }

  cache().clear();
  EXPECT_EQ(cache().stats().num_entries, region_partitions.size());

  escaping_pins.clear();
  cache().clear();
  EXPECT_EQ(cache().stats().num_entries, 0u);
}

// A cached scan borrows the catalog's position list, or the cache's copy of it when that buffer is
// cached. Decoding the scanned list must leave both compressed, because later queries are compiled
// against the catalog's encoding.
TEST_F(TinyPoolTest, DecodingCachedScanPositionListLeavesStoredListsEncoded)
{
  std::vector<std::string> const dictionary{"northern-hemisphere-region", "south"};
  std::vector<SizeType> const codes{1u, 0u, 0u, 1u, 0u};
  std::vector<std::string> expected;
  for (SizeType const code : codes) {
    expected.push_back(dictionary[code]);
  }
  catalog_ = std::make_unique<Catalog>();
  {
    std::unique_ptr<Column> names =
      dbcompiler::test::make_string_column(dictionary, stream(), host_mr());
    names->reindex(dbcompiler::test::make_for_bitpack_pos_list(codes, stream(), host_mr()));
    catalog_->register_table("regions", {{"name", DataType{DataType::STRING}, names->encoding()}});
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(std::move(names));
    catalog_->append_partition("regions", dbcompiler::test::make_table(std::move(columns)));
  }
  Table const* const stored              = partition("regions", 0);
  PositionList const* const stored_codes = stored->column(0)->pos_list().get();
  void const* const stored_bytes         = stored_codes->raw_data();

  for (std::optional<CachedBufferReleaseClass> const pos_list_release :
       {std::optional<CachedBufferReleaseClass>{},
        std::optional<CachedBufferReleaseClass>{CachedBufferReleaseClass::streaming}}) {
    SCOPED_TRACE(pos_list_release.has_value() ? "cached codes" : "catalog codes");
    CachedColumnPinSet escaping_pins;
    {
      CachedTableScanOperator scan{catalog_.get(),
                                   "regions",
                                   {0},
                                   {CachedBufferReleasePolicy{/* data */ std::nullopt,
                                                              /* varlen */ std::nullopt,
                                                              /* position list */ pos_list_release,
                                                              /* validity */ std::nullopt}},
                                   &cache(),
                                   &escaping_pins};
      std::unique_ptr<Table> output;
      EXPECT_EQ(scan.execute(nullptr, output, stream(), mr()), OperatorState::finished);
      ASSERT_NE(output, nullptr);
      ASSERT_NE(output->column(0)->pos_list(), nullptr);
      EXPECT_EQ(output->column(0)->pos_list()->raw_data() == stored_bytes,
                !pos_list_release.has_value());
      ASSERT_TRUE(output->column(0)->pos_list()->is_compressed());

      output->column(0)->gather_varlen(stream(), mr());
      EXPECT_EQ(read_strings(output->column(0), output->num_rows(), stream(), mr()), expected);
      output.reset();
      scan.finalize(stream(), mr());
    }

    EXPECT_EQ(stored->column(0)->pos_list().get(), stored_codes);
    EXPECT_EQ(stored->column(0)->encoding(), catalog_->get_schema("regions")[0].encoding);
    EXPECT_EQ(stored_codes->raw_data(), stored_bytes);
    if (pos_list_release.has_value()) {
      CachedDeviceColumnHandle const cached =
        cache().get_or_copy(stored, 0, pos_list_buffer, stream());
      ASSERT_TRUE(cached);
      EXPECT_TRUE(cached.column()->pos_list()->is_compressed());
    }
  }
}

TEST_F(TinyPoolTest, FailedAllocationEvictsAnUnpinnedEntry)
{
  make_half_pool_catalog();
  Table const* const sales = partition("sales", 0);
  {
    CachedDeviceColumnHandle const pin = cache().get_or_copy(sales, 0, data_buffer, stream());
    ASSERT_TRUE(pin);
  }
  ASSERT_EQ(cache().stats().resident_bytes, entry_bytes);

  // Too large for what the entry leaves free, but not for the whole pool: the adaptor's callback
  // has to give the cache's memory back before this can succeed.
  rmm::device_buffer const scratch(scratch_bytes, stream(), mr());
  EXPECT_NE(scratch.data(), nullptr);

  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.evictions, 1u);
  EXPECT_EQ(stats.resident_bytes, 0u);
  EXPECT_EQ(stats.num_entries, 0u);
}

TEST_F(TinyPoolTest, PinnedEntriesSurviveEvictionPressure)
{
  make_half_pool_catalog();
  Table const* const sales           = partition("sales", 0);
  CachedDeviceColumnHandle const pin = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(pin);

  // Nothing is evictable while the pin is alive, so the out-of-memory has to propagate.
  EXPECT_THROW(rmm::device_buffer(scratch_bytes, stream(), mr()), rmm::out_of_memory);

  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.evictions, 0u);
  EXPECT_EQ(stats.resident_bytes, entry_bytes);
}

TEST_F(TinyPoolTest, InvalidatePartitionsPreservesUnrelatedEntries)
{
  std::vector<std::int64_t> values(entry_rows);
  std::iota(values.begin(), values.end(), 0);
  catalog_ = std::make_unique<Catalog>();
  catalog_->register_table("removed", {{"value", DataType{DataType::INT64}}});
  catalog_->register_table("retained", {{"value", DataType{DataType::INT64}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_host_int64_column(values));
    catalog_->append_partition("removed", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_host_int64_column(values));
    catalog_->append_partition("retained", dbcompiler::test::make_table(std::move(columns)));
  }

  Table const* const removed  = partition("removed", 0);
  Table const* const retained = partition("retained", 0);
  CachedDeviceColumnHandle const retained_handle =
    cache().get_or_copy(retained, 0, data_buffer, stream());
  ASSERT_TRUE(retained_handle);
  {
    CachedDeviceColumnHandle const removed_handle =
      cache().get_or_copy(removed, 0, data_buffer, stream());
    ASSERT_TRUE(removed_handle);
  }
  ASSERT_EQ(cache().stats().num_entries, 2u);

  std::vector<Table const*> const partitions_to_invalidate{removed};
  EXPECT_TRUE(cache().invalidate_partitions(partitions_to_invalidate));

  DeviceInputCacheStats stats = cache().stats();
  EXPECT_EQ(stats.evictions, 1u);
  EXPECT_EQ(stats.num_entries, 1u);
  EXPECT_EQ(stats.resident_bytes, entry_bytes);

  CachedDeviceColumnHandle const retained_hit =
    cache().get_or_copy(retained, 0, data_buffer, stream());
  ASSERT_TRUE(retained_hit);
  stats = cache().stats();
  EXPECT_EQ(stats.hits, 1u);
  EXPECT_EQ(stats.misses, 2u);
}

TEST_F(TinyPoolTest, InvalidatePartitionsDoesNothingWhenAMatchingEntryIsPinned)
{
  make_half_pool_catalog();
  Table const* const sales        = partition("sales", 0);
  CachedDeviceColumnHandle pinned = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(pinned);
  {
    CachedDeviceColumnHandle const unpinned_after_scope =
      cache().get_or_copy(sales, 1, data_buffer, stream());
    ASSERT_TRUE(unpinned_after_scope);
  }
  ASSERT_EQ(cache().stats().num_entries, 2u);

  std::vector<Table const*> const partitions_to_invalidate{sales};
  EXPECT_FALSE(cache().invalidate_partitions(partitions_to_invalidate));
  DeviceInputCacheStats stats = cache().stats();
  EXPECT_EQ(stats.evictions, 0u);
  EXPECT_EQ(stats.num_entries, 2u);

  pinned.reset();
  EXPECT_TRUE(cache().invalidate_partitions(partitions_to_invalidate));
  stats = cache().stats();
  EXPECT_EQ(stats.evictions, 2u);
  EXPECT_EQ(stats.num_entries, 0u);
}

TEST_F(TinyPoolTest, CopyIsNotSatisfiableWhenNothingIsEvictable)
{
  make_half_pool_catalog();
  Table const* const sales           = partition("sales", 0);
  CachedDeviceColumnHandle const pin = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(pin);
  // Hold most of what is left, so the second column has nowhere to go and nothing to evict.
  rmm::device_buffer const scratch(mebibyte, stream(), mr());

  CachedDeviceColumnHandle const amount = cache().get_or_copy(sales, 1, data_buffer, stream());
  EXPECT_FALSE(amount);
  EXPECT_EQ(cache().stats().fallbacks, 1u);
  // The give-up leaves nothing behind for the next attempt to trip over.
  EXPECT_EQ(cache().stats().num_entries, 1u);
}

TEST_F(TinyPoolTest, ConcurrentRequestsCopyOnce)
{
  make_sales_catalog({{1, 2, 3, 4}}, {{10, 20, 30, 40}});
  Table const* const sales = partition("sales", 0);

  constexpr int num_workers = 4;
  std::vector<rmm::cuda_stream> streams(num_workers);
  std::vector<CachedDeviceColumnHandle> handles(num_workers);
  std::vector<std::thread> workers;
  workers.reserve(num_workers);
  for (int worker_idx = 0; worker_idx < num_workers; ++worker_idx) {
    workers.emplace_back([&, worker_idx]() {
      handles[worker_idx] =
        cache().get_or_copy(sales, 0, data_buffer, cuda::stream_ref{streams[worker_idx]});
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  ASSERT_TRUE(handles[0]);
  for (int worker_idx = 1; worker_idx < num_workers; ++worker_idx) {
    ASSERT_TRUE(handles[worker_idx]);
    EXPECT_EQ(handles[worker_idx].column()->data(), handles[0].column()->data());
  }
  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.misses, 1u);
  EXPECT_EQ(stats.hits, static_cast<std::size_t>(num_workers - 1));

  // Drop the entry while the streams that read it are still alive, so its release can be ordered
  // against them.
  handles.clear();
  cache().clear();
}

TEST_F(TinyPoolTest, PinSetReleasesOnlyRequestedStream)
{
  make_sales_catalog({{1, 2, 3, 4}}, {{10, 20, 30, 40}});
  Table const* const sales = partition("sales", 0);

  std::vector<rmm::cuda_stream> streams(2);
  std::vector<CachedDeviceColumnHandle> handles;
  handles.push_back(cache().get_or_copy(sales, 0, data_buffer, cuda::stream_ref{streams[0]}));
  handles.push_back(cache().get_or_copy(sales, 1, data_buffer, cuda::stream_ref{streams[1]}));
  ASSERT_TRUE(handles[0]);
  ASSERT_TRUE(handles[1]);

  CachedColumnPinSet pins;
  pins.add(std::move(handles));

  pins.release_for_stream(cuda::stream_ref{streams[0]});
  cache().clear();
  EXPECT_EQ(cache().stats().num_entries, 1u);

  pins.release_for_stream(cuda::stream_ref{streams[1]});
  cache().clear();
  EXPECT_EQ(cache().stats().num_entries, 0u);
}

TEST_F(TinyPoolTest, PreloadingACachedColumnCopiesNothing)
{
  make_sales_catalog({{1, 2, 3, 4}}, {{10, 20, 30, 40}});
  Table const* const sales = partition("sales", 0);

  CachedDeviceColumnHandle const pin = cache().get_or_copy(sales, 0, data_buffer, stream());
  ASSERT_TRUE(pin);
  void const* const cached_data = pin.column()->data();

  // A materialize preload relocates into the execution resource. The cached copy is already there,
  // by the same resource reference, so the preload must leave the buffer exactly where it is --
  // this is what makes the cache free for the operators that already preload.
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(pin.column()->view());
  columns.push_back(sales->column(1)->view());
  auto chunk = std::make_unique<Table>(sales->num_rows(), std::move(columns));

  MaterializeOperator preloader{
    std::vector<BufferRelocationRequest>{{0, all_buffers}, {1, all_buffers}},
    std::vector<MaterializeRequest>{}};
  std::unique_ptr<Table> output;
  preloader.execute(std::move(chunk), output, stream(), mr());
  stream().sync();

  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->column(0)->data(), cached_data);
  // The control: an uncached column is host-resident, so the same preload does copy it.
  EXPECT_NE(output->column(1)->data(), sales->column(1)->data());
}

TEST_F(QueryPoolTest, CachedScanMatchesUncachedResults)
{
  Catalog& catalog = make_sales_catalog({{1, 2, 1, 3}, {2, 2, 3}}, {{10, 20, 30, 40}, {5, 6, 7}});
  std::shared_ptr<AggregationNode const> const uncached_plan = make_sales_plan({});
  std::shared_ptr<AggregationNode const> const cached_plan =
    make_sales_plan({{"store"}, {"amount"}});

  CompiledQuery uncached_query                 = compile_plan(*uncached_plan, catalog);
  std::unique_ptr<Table> const uncached_result = uncached_query.execute(catalog, stream(), mr());
  stream().sync();
  ASSERT_NE(uncached_result, nullptr);
  std::map<std::int64_t, GroupRow> const expected = read_groups(*uncached_result, stream());
  ASSERT_EQ(expected.size(), 3u);

  CompiledQuery cached_query = compile_plan(*cached_plan, catalog);
  ExecuteOptions options;
  options.num_threads = 2;
  options.input_cache = &cache();
  for (int run_idx = 0; run_idx < 2; ++run_idx) {
    std::unique_ptr<Table> const result = cached_query.execute(catalog, stream(), mr(), options);
    stream().sync();
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(read_groups(*result, stream()), expected);
  }

  // Two partitions times two cached columns are copied once, and the second run reads every one of
  // them back out of the cache instead of copying again.
  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.misses, 4u);
  EXPECT_EQ(stats.hits, 4u);
  EXPECT_EQ(stats.fallbacks, 0u);
}

TEST_F(QueryPoolTest, ExecuteRejectsCacheBoundToDifferentResource)
{
  Catalog& catalog = make_sales_catalog({{1, 2, 1, 3}}, {{10, 20, 30, 40}});
  std::shared_ptr<AggregationNode const> const plan = make_sales_plan({{"store"}});
  CompiledQuery query                               = compile_plan(*plan, catalog);
  ExecuteOptions options;
  options.input_cache = &cache();

  EXPECT_THROW(static_cast<void>(query.execute(catalog, stream(), host_mr(), options)), LogicError);

  EXPECT_EQ(cache().stats().num_entries, 0u);
  EXPECT_EQ(cache().stats().misses, 0u);
}

TEST_F(QueryPoolTest, CachedScanEmitsTheSameDeviceBuffersOnEveryRun)
{
  Catalog& catalog = make_sales_catalog({{1, 2, 1, 3}}, {{10, 20, 30, 40}});
  std::shared_ptr<AggregationNode const> const plan = make_sales_plan({{"store"}, {"amount"}});
  CompiledQuery query                               = compile_plan(*plan, catalog);
  ExecuteOptions options;
  options.num_threads = 2;
  options.input_cache = &cache();

  static_cast<void>(query.execute(catalog, stream(), mr(), options));
  stream().sync();
  // Reaching into the cache the way the scan does shows what the second run's scan will see.
  CachedDeviceColumnHandle const first =
    cache().get_or_copy(partition("sales", 0), 0, data_buffer, stream());
  ASSERT_TRUE(first);
  void const* const cached_data = first.column()->data();

  static_cast<void>(query.execute(catalog, stream(), mr(), options));
  stream().sync();
  CachedDeviceColumnHandle const second =
    cache().get_or_copy(partition("sales", 0), 0, data_buffer, stream());
  ASSERT_TRUE(second);
  EXPECT_EQ(second.column()->data(), cached_data);
}

TEST_F(QueryPoolTest, CachedLongStringKeysMatchUncachedResults)
{
  // The keys are longer than a StringView can hold inline, so the group keys the aggregation
  // carries are only offsets into the cached variable-length buffer. That is the case pin
  // lifetimes exist for: the bytes have to stay put well past the scan that read them.
  std::vector<std::string> const regions = {"northern-hemisphere-region",
                                            "southern-hemisphere-region",
                                            "northern-hemisphere-region",
                                            "equatorial-region-of-earth"};
  catalog_                               = std::make_unique<Catalog>();
  catalog_->register_table(
    "sales", {{"region", DataType{DataType::STRING}}, {"amount", DataType{DataType::INT64}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_string_column(regions, stream(), host_mr()));
    columns.push_back(make_host_int64_column({10, 20, 30, 40}));
    catalog_->append_partition("sales", dbcompiler::test::make_table(std::move(columns)));
  }

  auto make_plan = [](std::vector<TableScanNode::CachedColumn> cached) {
    auto scan = std::make_shared<TableScanNode>(
      "sales", std::vector<std::string>{"region", "amount"}, std::move(cached));
    auto region = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
    auto amount = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT64});
    return std::make_shared<AggregationNode>(
      scan,
      /*predicate=*/nullptr,
      std::vector<AggregationNode::Aggregate>{{amount, AggregationNode::AggregateFunction::SUM}},
      std::vector<std::shared_ptr<Expression const>>{region},
      AggregationNode::Tuning{});
  };

  auto read_region_sums = [&](Table& result) {
    result.column(0)->materialize(stream(),
                                  mr(),
                                  dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                    dbcompiler::RowLayout::dense});
    result.column(1)->materialize(stream(),
                                  mr(),
                                  dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                    dbcompiler::RowLayout::dense});
    std::vector<std::string> const keys =
      read_strings(result.column(0), result.num_rows(), stream(), mr());
    std::vector<std::int64_t> const sums =
      read_column<std::int64_t>(result.column(1), result.num_rows(), stream());
    std::map<std::string, std::int64_t> sums_by_region;
    for (SizeType row_idx = 0; row_idx < result.num_rows(); ++row_idx) {
      sums_by_region[keys[row_idx]] = sums[row_idx];
    }
    return sums_by_region;
  };

  CompiledQuery uncached_query           = compile_plan(*make_plan({}), *catalog_);
  std::unique_ptr<Table> uncached_result = uncached_query.execute(*catalog_, stream(), mr());
  stream().sync();
  ASSERT_NE(uncached_result, nullptr);
  std::map<std::string, std::int64_t> const expected = read_region_sums(*uncached_result);
  ASSERT_EQ(expected.size(), 3u);
  EXPECT_EQ(expected.at("northern-hemisphere-region"), 40);

  CompiledQuery cached_query = compile_plan(*make_plan({{"region"}, {"amount"}}), *catalog_);
  ExecuteOptions options;
  options.input_cache = &cache();
  for (int run_idx = 0; run_idx < 2; ++run_idx) {
    std::unique_ptr<Table> result = cached_query.execute(*catalog_, stream(), mr(), options);
    stream().sync();
    ASSERT_NE(result, nullptr);
    // Every pin is gone once the query returns, so this destroys the cached buffers the group keys
    // were built from. A result that still pointed into them would read freed memory here.
    cache().clear();
    EXPECT_EQ(cache().stats().num_entries, 0u);
    EXPECT_EQ(read_region_sums(*result), expected);
  }
  EXPECT_EQ(cache().stats().fallbacks, 0u);
}

TEST_F(QueryPoolTest, CachedStringsRetainedAcrossPipelinesMatchUncachedResults)
{
  // A semi join spreads the work over three pipelines: the build sink keeps the scanned rows, a
  // probe pipeline marks them, and an emit pipeline hands the surviving ones to the group-by. The
  // long priority strings are only offsets into the cached variable-length buffer the whole way, so
  // the scan's pins have to outlive the pipeline that took them.
  catalog_ = std::make_unique<Catalog>();
  catalog_->register_table(
    "orders",
    {{"o_orderkey", DataType{DataType::INT64}}, {"o_orderpriority", DataType{DataType::STRING}}});
  catalog_->register_table(
    "lineitem",
    {{"l_orderkey",
      DataType{DataType::INT64},
      ColumnEncoding{.value_spec = rle_spec(plain_spec(), delta_bitpack_spec())}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_host_int64_column({1, 2, 3, 4}));
    columns.push_back(dbcompiler::test::make_string_column(
      {"1-URGENT-PRIORITY", "2-HIGH-PRIORITY", "1-URGENT-PRIORITY", "3-MEDIUM-PRIORITY"},
      stream(),
      host_mr()));
    catalog_->append_partition("orders", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_rle_int64_column(
      {1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 99, 99, 99, 99, 99, 99},
      stream(),
      host_mr(),
      /*delta_run_ends=*/true));
    catalog_->append_partition("lineitem", dbcompiler::test::make_table(std::move(columns)));
  }

  auto make_plan = [](std::vector<TableScanNode::CachedColumn> cached_orders,
                      std::vector<TableScanNode::CachedColumn> cached_lineitem) {
    auto orders =
      std::make_shared<TableScanNode>("orders",
                                      std::vector<std::string>{"o_orderkey", "o_orderpriority"},
                                      std::move(cached_orders));
    auto lineitem = std::make_shared<TableScanNode>(
      "lineitem", std::vector<std::string>{"l_orderkey"}, std::move(cached_lineitem));
    auto semi_join = std::make_shared<SemiJoinNode>(
      orders,
      lineitem,
      std::vector<std::shared_ptr<Expression const>>{
        std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64})},
      std::vector<std::shared_ptr<Expression const>>{
        std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64})});
    auto priority = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING});
    return std::make_shared<AggregationNode>(
      semi_join,
      /*predicate=*/nullptr,
      std::vector<AggregationNode::Aggregate>{{nullptr, AggregationNode::AggregateFunction::COUNT}},
      std::vector<std::shared_ptr<Expression const>>{priority},
      AggregationNode::Tuning{});
  };

  auto read_priority_counts = [&](Table& result) {
    result.column(0)->materialize(stream(),
                                  mr(),
                                  dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                    dbcompiler::RowLayout::dense});
    result.column(1)->materialize(stream(),
                                  mr(),
                                  dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                    dbcompiler::RowLayout::dense});
    std::vector<std::string> const keys =
      read_strings(result.column(0), result.num_rows(), stream(), mr());
    std::vector<std::int64_t> const counts =
      read_column<std::int64_t>(result.column(1), result.num_rows(), stream());
    std::map<std::string, std::int64_t> counts_by_priority;
    for (SizeType row_idx = 0; row_idx < result.num_rows(); ++row_idx) {
      counts_by_priority[keys[row_idx]] = counts[row_idx];
    }
    return counts_by_priority;
  };

  CompiledQuery uncached_query           = compile_plan(*make_plan({}, {}), *catalog_);
  std::unique_ptr<Table> uncached_result = uncached_query.execute(*catalog_, stream(), mr());
  stream().sync();
  ASSERT_NE(uncached_result, nullptr);
  std::map<std::string, std::int64_t> const expected = read_priority_counts(*uncached_result);
  // Orders 1, 3 and 4 have a matching lineitem; a semi join emits each of them once.
  EXPECT_EQ(
    expected,
    (std::map<std::string, std::int64_t>{{"1-URGENT-PRIORITY", 2}, {"3-MEDIUM-PRIORITY", 1}}));

  CompiledQuery cached_query =
    compile_plan(*make_plan({{"o_orderkey"}, {"o_orderpriority"}}, {{"l_orderkey"}}), *catalog_);
  ExecuteOptions options;
  options.input_cache = &cache();
  for (int run_idx = 0; run_idx < 2; ++run_idx) {
    std::unique_ptr<Table> result = cached_query.execute(*catalog_, stream(), mr(), options);
    stream().sync();
    ASSERT_NE(result, nullptr);
    cache().clear();
    EXPECT_EQ(read_priority_counts(*result), expected);
  }
  EXPECT_EQ(cache().stats().fallbacks, 0u);
}

TEST_F(TinyPoolTest, StreamingEntriesAreEvictedAndRepopulatedMidPipeline)
{
  constexpr SizeType num_partitions = 4;
  std::vector<std::vector<std::int64_t>> const store_partitions(
    num_partitions, std::vector<std::int64_t>(entry_rows, 1));
  std::vector<std::vector<std::int64_t>> const amount_partitions(
    num_partitions, std::vector<std::int64_t>(entry_rows, 2));
  Catalog& catalog = make_sales_catalog(store_partitions, amount_partitions);

  std::shared_ptr<TableScanNode> scan =
    std::make_shared<TableScanNode>("sales",
                                    std::vector<std::string>{"amount"},
                                    std::vector<TableScanNode::CachedColumn>{{"amount"}});
  std::shared_ptr<ColumnRefExpression> amount =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  AggregationNode const plan{
    scan,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{amount, AggregationNode::AggregateFunction::SUM}},
    std::vector<std::shared_ptr<Expression const>>{},
    AggregationNode::Tuning{}};

  CompiledQuery query = compile_plan(plan, catalog);
  ExecuteOptions options;
  options.input_cache                 = &cache();
  std::unique_ptr<Table> const result = query.execute(catalog, stream(), mr(), options);
  stream().sync();

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1u);
  std::int64_t const expected_sum =
    static_cast<std::int64_t>(num_partitions) * static_cast<std::int64_t>(entry_rows) * 2;
  EXPECT_EQ(read_column<std::int64_t>(result->column(0), 1, stream()).front(), expected_sum);

  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.misses, num_partitions);
  EXPECT_EQ(stats.fallbacks, 0u);
  EXPECT_GT(stats.evictions, 0u);
  EXPECT_EQ(stats.num_entries + stats.evictions, stats.misses);
}

TEST_F(TinyPoolTest, PipelineRetainedEntryIsEvictableBeforeALaterPipeline)
{
  std::vector<std::int64_t> const repeated_keys(entry_rows, 7);
  catalog_ = std::make_unique<Catalog>();
  catalog_->register_table("group_input", {{"key", DataType{DataType::INT64}}});
  catalog_->register_table("probe_input", {{"key", DataType{DataType::INT64}}});
  catalog_->register_table("group_bound", {{"key", DataType{DataType::INT64}}});
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_host_int64_column(repeated_keys));
    catalog_->append_partition("group_input", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_host_int64_column(repeated_keys));
    catalog_->append_partition("probe_input", dbcompiler::test::make_table(std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_host_int64_column({7}));
    catalog_->append_partition("group_bound", dbcompiler::test::make_table(std::move(columns)));
  }

  std::shared_ptr<TableScanNode> group_scan =
    std::make_shared<TableScanNode>("group_input",
                                    std::vector<std::string>{"key"},
                                    std::vector<TableScanNode::CachedColumn>{{"key"}});
  std::shared_ptr<ColumnRefExpression> group_key =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  AggregationNode::Tuning group_tuning;
  group_tuning.strategy                      = AggregationNode::GroupbyStrategy::global_only;
  group_tuning.cardinality_upper_bound_table = "group_bound";
  std::shared_ptr<AggregationNode> grouped   = std::make_shared<AggregationNode>(
    group_scan,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{nullptr, AggregationNode::AggregateFunction::COUNT}},
    std::vector<std::shared_ptr<Expression const>>{group_key},
    group_tuning);

  std::shared_ptr<TableScanNode> probe_scan =
    std::make_shared<TableScanNode>("probe_input",
                                    std::vector<std::string>{"key"},
                                    std::vector<TableScanNode::CachedColumn>{{"key"}});
  std::shared_ptr<ColumnRefExpression> grouped_key =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  std::shared_ptr<ColumnRefExpression> probe_key =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  std::shared_ptr<SemiJoinNode> join =
    std::make_shared<SemiJoinNode>(grouped,
                                   probe_scan,
                                   std::vector<std::shared_ptr<Expression const>>{grouped_key},
                                   std::vector<std::shared_ptr<Expression const>>{probe_key},
                                   /*residual_predicate=*/nullptr,
                                   JoinBuildStrategy::build_left);
  AggregationNode const plan{
    join,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{nullptr, AggregationNode::AggregateFunction::COUNT}},
    std::vector<std::shared_ptr<Expression const>>{},
    AggregationNode::Tuning{}};

  CompiledQuery query = compile_plan(plan, *catalog_);
  ExecuteOptions options;
  options.input_cache                 = &cache();
  std::unique_ptr<Table> const result = query.execute(*catalog_, stream(), mr(), options);
  stream().sync();

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1u);
  EXPECT_EQ(read_column<std::int64_t>(result->column(0), 1, stream()).front(), 1);

  DeviceInputCacheStats const stats = cache().stats();
  EXPECT_EQ(stats.misses, 2u);
  EXPECT_EQ(stats.fallbacks, 0u);
  EXPECT_GT(stats.evictions, 0u);
}

TEST_F(TinyPoolTest, QuerySucceedsWhenTheCacheCannotHoldTheColumn)
{
  // One column larger than the whole pool. No amount of eviction can make room for it, so every
  // partition falls back to the host buffer and the query has to come out right anyway.
  std::size_t const oversized_rows = 2 * pool_bytes() / sizeof(std::int64_t);
  std::vector<std::int64_t> values(oversized_rows, 2);
  make_sales_catalog({values}, {values});

  auto scan = std::make_shared<TableScanNode>("sales",
                                              std::vector<std::string>{"amount"},
                                              std::vector<TableScanNode::CachedColumn>{{"amount"}});
  auto amount = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  AggregationNode const plan{
    scan,
    /*predicate=*/nullptr,
    std::vector<AggregationNode::Aggregate>{{amount, AggregationNode::AggregateFunction::SUM}},
    std::vector<std::shared_ptr<Expression const>>{},
    AggregationNode::Tuning{}};

  CompiledQuery query = compile_plan(plan, *catalog_);
  ExecuteOptions options;
  options.input_cache                 = &cache();
  std::unique_ptr<Table> const result = query.execute(*catalog_, stream(), mr(), options);
  stream().sync();

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), 1);
  EXPECT_EQ(read_column<std::int64_t>(result->column(0), 1, stream()).front(),
            static_cast<std::int64_t>(2 * oversized_rows));
  EXPECT_EQ(cache().stats().fallbacks, 1u);
  EXPECT_EQ(cache().stats().num_entries, 0u);
}

TEST_F(QueryPoolTest, CachedColumnListIsValidatedByThePlanNode)
{
  EXPECT_THROW(TableScanNode("sales",
                             std::vector<std::string>{"store"},
                             std::vector<TableScanNode::CachedColumn>{{"amount"}}),
               LogicError);
  EXPECT_THROW(TableScanNode("sales",
                             std::vector<std::string>{"store"},
                             std::vector<TableScanNode::CachedColumn>{{"store"}, {"store"}}),
               LogicError);
  EXPECT_THROW(
    TableScanNode("sales",
                  std::vector<std::string>{"store"},
                  std::vector<TableScanNode::CachedColumn>{{"store", static_cast<BufferMask>(0)}}),
    LogicError);
}

}  // namespace
