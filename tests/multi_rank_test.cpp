/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs queries across several ranks. Most cases form the cluster inside this process, with one
// thread, runtime, pool, and catalog per rank, and let ranks read each other's memory directly
// through a stand-in for NIXL. That covers placement, barriers, announcements, ordering, leases,
// and failure propagation in every build. Builds with NIXL also run the same scenarios as separate
// processes that share the GPU and read each other's pools through NIXL over UCX.

#include "../src/runtime/cluster_exchange.hpp"
#include "../src/runtime/plan_lowering.hpp"
#include "../src/runtime/query_execution.hpp"
#include "../src/runtime/remote_memory.hpp"
#include "../src/runtime/stage_completion.hpp"
#include "../src/runtime/stage_schedule.hpp"
#include "child_test_process.hpp"
#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/exchange.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/singleton_join.hpp>
#include <dbcompiler/plan/string_id_mapping.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/cluster_control_plane.hpp>
#include <dbcompiler/runtime/cluster_runtime.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <rmm/aligned.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#ifdef DBCOMPILER_ENABLE_PARQUET
#include <cudf/column/column.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#endif

#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace {
using namespace dbcompiler;
using namespace std::chrono_literals;

constexpr GPUDeviceId gpu{0};
constexpr std::size_t pool_bytes = std::size_t{256} << 20;

NumaNodeRuntimeOptions test_host_options()
{
  std::size_t const bytes = std::max(pool_bytes, THPHostMemoryResource{}.huge_page_size());
  return {.host_pool_bytes = bytes, .staging_pool_bytes = bytes};
}

// ------------------------------------------------------------------------------------------------
// Scenarios shared by the in-process and the multi-process tests.

std::unique_ptr<Column> device_column(DataType type,
                                      void const* host_data,
                                      std::size_t bytes,
                                      SizeType num_rows,
                                      cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr,
                                      std::vector<std::uint8_t> const& validity = {})
{
  auto data = std::make_unique<rmm::device_buffer>(host_data, bytes, stream, mr);
  Buffer validity_buffer;
  if (!validity.empty()) {
    validity_buffer =
      Buffer{std::make_unique<rmm::device_buffer>(validity.data(), validity.size(), stream, mr)};
  }
  stream.sync();
  return std::make_unique<Column>(
    type, num_rows, Buffer{std::move(data)}, std::move(validity_buffer));
}

std::unique_ptr<Table> int32_table(std::vector<std::int32_t> const& values,
                                   cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(device_column(DataType{DataType::INT32},
                                  values.data(),
                                  values.size() * sizeof(std::int32_t),
                                  static_cast<SizeType>(values.size()),
                                  stream,
                                  mr));
  return std::make_unique<Table>(static_cast<SizeType>(values.size()), std::move(columns));
}

std::vector<std::int32_t> sequence(std::int32_t first, std::int32_t count)
{
  std::vector<std::int32_t> values(static_cast<std::size_t>(count));
  for (std::int32_t value_idx = 0; value_idx < count; ++value_idx) {
    values[static_cast<std::size_t>(value_idx)] = first + value_idx;
  }
  return values;
}

/// Each rank holds two partitions of distinct values, so a result shows which rank each row
/// came from.
void load_values(Catalog& catalog,
                 int rank,
                 cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr)
{
  catalog.register_table("input", {{"value", DataType{DataType::INT32}}});
  catalog.append_partition("input", int32_table(sequence(rank * 1000, 100), stream, mr));
  catalog.append_partition("input", int32_table(sequence(rank * 1000 + 100, 150), stream, mr));
}

std::vector<std::int32_t> all_values(int world_size)
{
  std::vector<std::int32_t> values;
  for (int rank = 0; rank < world_size; ++rank) {
    std::vector<std::int32_t> const own = sequence(rank * 1000, 250);
    values.insert(values.end(), own.begin(), own.end());
  }
  return values;
}

std::vector<std::int32_t> sorted_int32(Table const& table,
                                       SizeType column_idx,
                                       cuda::stream_ref stream)
{
  std::vector<std::int32_t> values =
    test::read_int32_column(table.column(column_idx), table.num_rows(), stream);
  std::sort(values.begin(), values.end());
  return values;
}

std::shared_ptr<PlanNode const> scan_values()
{ return std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"}); }

/// A row of the table that the hash shuffle scenario sends across ranks.
using MixedRow = std::tuple<std::int64_t, std::optional<std::int32_t>, std::string>;

std::vector<MixedRow> mixed_rows(int rank)
{
  std::vector<MixedRow> rows;
  for (std::int32_t row_idx = 0; row_idx < 300; ++row_idx) {
    std::int64_t const key = std::int64_t{rank} * 100000 + row_idx * 7;
    std::optional<std::int32_t> const flag =
      row_idx % 3 == 0 ? std::nullopt : std::optional{row_idx};
    // Longer than a string word holds inline, so the characters travel in a separate buffer.
    rows.emplace_back(key, flag, "row-" + std::to_string(key) + "-with-a-long-suffix");
  }
  return rows;
}

void load_mixed(Catalog& catalog,
                int rank,
                cuda::stream_ref stream,
                rmm::device_async_resource_ref mr)
{
  catalog.register_table("mixed",
                         {{"key", DataType{DataType::INT64}},
                          {"flag", DataType{DataType::INT32, true}},
                          {"name", DataType{DataType::STRING}}});
  std::vector<MixedRow> const rows = mixed_rows(rank);
  for (std::size_t first : {std::size_t{0}, std::size_t{150}}) {
    std::vector<std::int64_t> keys;
    std::vector<std::int32_t> flags;
    std::vector<std::uint8_t> valid;
    std::vector<std::string> names;
    for (std::size_t row_idx = first; row_idx < first + 150; ++row_idx) {
      auto const& [key, flag, name] = rows[row_idx];
      keys.push_back(key);
      flags.push_back(flag.value_or(0));
      valid.push_back(flag.has_value() ? 1 : 0);
      names.push_back(name);
    }
    SizeType const num_rows = static_cast<SizeType>(keys.size());
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(
      device_column(DataType{DataType::INT64}, keys.data(), keys.size() * 8, num_rows, stream, mr));
    columns.push_back(device_column(DataType{DataType::INT32, true},
                                    flags.data(),
                                    flags.size() * 4,
                                    num_rows,
                                    stream,
                                    mr,
                                    valid));
    columns.push_back(test::make_string_column(names, stream, mr));
    catalog.append_partition("mixed", std::make_unique<Table>(num_rows, std::move(columns)));
  }
}

std::vector<MixedRow> read_mixed(Table const& table,
                                 cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr)
{
  SizeType const num_rows = table.num_rows();
  auto const keys         = test::read_int64_column(table.column(0), num_rows, stream);
  auto const flags        = test::read_int32_column(table.column(1), num_rows, stream);
  auto const valid        = test::read_validity(table.column(1), num_rows, stream);
  auto const names        = test::read_strings(table.column(2), num_rows, stream, mr);
  std::vector<MixedRow> rows;
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    bool const is_valid = valid.empty() || valid[row_idx] != 0;
    rows.emplace_back(
      keys[row_idx], is_valid ? std::optional{flags[row_idx]} : std::nullopt, names[row_idx]);
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

void load_semi_join(Catalog& catalog,
                    int rank,
                    cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr)
{
  catalog.register_table("build", {{"value", DataType{DataType::INT32}}});
  catalog.register_table("probe", {{"value", DataType{DataType::INT32}}});
  // Each rank's build chunk holds different values, and each rank probes both, so a receiver that
  // numbered the broadcast chunks differently from another would merge masks into the wrong chunk.
  catalog.append_partition("build", int32_table(sequence(rank * 100, 67), stream, mr));
  catalog.append_partition("probe",
                           int32_table(rank == 0 ? std::vector<std::int32_t>{0, 32, 116, 32}
                                                 : std::vector<std::int32_t>{16, 132, 166, 999},
                                       stream,
                                       mr));
}

std::shared_ptr<PlanNode const> replicated_semi_join(int)
{
  auto build_scan = std::make_shared<TableScanNode>("build", std::vector<std::string>{"value"});
  auto probe_scan = std::make_shared<TableScanNode>("probe", std::vector<std::string>{"value"});
  auto key        = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  // A broadcast build side whose matches every instance reports back through a mask exchange.
  // Merging those masks needs every receiver to number the broadcast chunks the same way.
  auto join = std::make_shared<SemiJoinNode>(std::make_shared<BroadcastNode>(build_scan),
                                             probe_scan,
                                             std::vector<std::shared_ptr<Expression const>>{key},
                                             std::vector<std::shared_ptr<Expression const>>{key},
                                             nullptr,
                                             JoinBuildStrategy::build_left,
                                             TmaPreloadConfig{},
                                             TmaPreloadConfig{},
                                             true);
  return std::make_shared<GatherNode>(join);
}

#ifdef DBCOMPILER_ENABLE_PARQUET
/// Names the custom Parquet file that every rank of the file scenario registers.
constexpr char const* file_variable        = "DBCOMPILER_MULTI_RANK_FILE";
constexpr std::int32_t file_row_groups     = 10;
constexpr std::int32_t file_rows_per_group = 1000;

/// Writes 10,000 consecutive values from `first_value` in ten row groups as custom Parquet at
/// `path`.
void write_row_group_file(std::string const& path, std::int32_t first_value = 0)
{
  std::string const plain_path = path + ".plain";
  {
    cuda::stream_ref const stream{cudaStream_t{nullptr}};
    std::vector<std::int32_t> const values =
      sequence(first_value, file_row_groups * file_rows_per_group);
    auto column = std::make_unique<cudf::column>(
      cudf::data_type{cudf::type_id::INT32},
      static_cast<cudf::size_type>(values.size()),
      rmm::device_buffer{values.data(), values.size() * sizeof(std::int32_t), stream},
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
      0);
    stream.sync();
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(column));
    cudf::table const table{std::move(columns)};
    cudf::io::table_input_metadata metadata{table.view()};
    metadata.column_metadata[0].set_name("value");
    auto options =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{plain_path}, table.view())
        .metadata(std::move(metadata))
        .row_group_size_rows(file_rows_per_group)
        .row_group_size_bytes(std::size_t{file_rows_per_group} * sizeof(std::int32_t))
        .build();
    cudf::io::write_parquet(options);
  }
  std::string const command = std::string{"\""} + DBCOMPILER_PARQUET_WRITER_PATH + "\" \"" +
                              plain_path + "\" \"" + path + "\" > /dev/null";
  DBCOMPILER_EXPECTS(std::system(command.c_str()) == 0, "parquet_writer failed");
}

/// Every rank registers the same file and scans every other row group, so that the gathered
/// result holds each value exactly once.
void load_file(Catalog& catalog, int, cuda::stream_ref, rmm::device_async_resource_ref)
{
  char const* path = std::getenv(file_variable);
  DBCOMPILER_EXPECTS(path != nullptr, "The file scenario needs its file");
  catalog.register_file_table("input", {{"value", DataType{DataType::INT32}}}, {path});
}

/// Registers two files that share a name, a row-group layout, and sizes but live in different
/// directories, in the opposite order on rank 1. Slicing row groups by index would then scan one
/// file's rows twice and the other's never.
void load_files_out_of_order(Catalog& catalog,
                             int rank,
                             cuda::stream_ref,
                             rmm::device_async_resource_ref)
{
  char const* directory = std::getenv(file_variable);
  DBCOMPILER_EXPECTS(directory != nullptr, "The file scenario needs its files");
  std::vector<std::string> paths{std::string{directory} + "/first/values.parquet",
                                 std::string{directory} + "/second/values.parquet"};
  if (rank == 1) { std::swap(paths[0], paths[1]); }
  catalog.register_file_table("input", {{"value", DataType{DataType::INT32}}}, paths);
}
#endif

/// Adds a table whose row count, which bounds the aggregate scenario's groups, differs by rank.
void load_values_with_uneven_bound(Catalog& catalog,
                                   int rank,
                                   cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  load_values(catalog, rank, stream, mr);
  catalog.register_table("bound", {{"value", DataType{DataType::INT32}}});
  catalog.append_partition("bound", int32_table(sequence(0, 1000 + 1000 * rank), stream, mr));
}

/// Each rank holds a table with two columns of the same type.
void load_pair(Catalog& catalog,
               int rank,
               cuda::stream_ref stream,
               rmm::device_async_resource_ref mr)
{
  catalog.register_table("pair",
                         {{"x", DataType{DataType::INT32}}, {"y", DataType{DataType::INT32}}});
  std::vector<std::int32_t> const x = sequence(rank * 100, 10);
  std::vector<std::int32_t> const y = sequence(rank * 100 + 50, 10);
  std::vector<std::unique_ptr<Column>> columns;
  for (auto const* values : {&x, &y}) {
    columns.push_back(device_column(DataType{DataType::INT32},
                                    values->data(),
                                    values->size() * sizeof(std::int32_t),
                                    static_cast<SizeType>(values->size()),
                                    stream,
                                    mr));
  }
  catalog.append_partition("pair", std::make_unique<Table>(SizeType{10}, std::move(columns)));
}

/// One query that runs across ranks, with the data each rank holds and what rank 0 must return.
struct Scenario {
  std::function<void(Catalog&, int, cuda::stream_ref, rmm::device_async_resource_ref)> load;
  /// Builds the plan that `rank` runs. Every scenario except the mismatch ones ignores the rank.
  std::function<std::shared_ptr<PlanNode const>(int)> plan;
  /// Parallel instances per GPU.
  SizeType instances_per_gpu = 1;
  std::function<void(Table const&, int, cuda::stream_ref, rmm::device_async_resource_ref)> check;
  /// When set, every rank's run must fail with a message containing this text.
  std::string expected_failure;
};

Scenario scenario(std::string_view name)
{
  if (name == "gather") {
    return {load_values,
            [](int) { return std::make_shared<GatherNode>(scan_values()); },
            1,
            [](Table const& result, int world_size, cuda::stream_ref stream, auto) {
              EXPECT_EQ(sorted_int32(result, 0, stream), all_values(world_size));
            }};
  }
  if (name == "broadcast") {
    return {load_values,
            [](int) {
              return std::make_shared<GatherNode>(std::make_shared<BroadcastNode>(scan_values()));
            },
            2,
            [](Table const& result, int world_size, cuda::stream_ref stream, auto) {
              std::vector<std::int32_t> expected;
              for (std::int32_t value : all_values(world_size)) {
                expected.insert(expected.end(), 2 * world_size, value);
              }
              std::sort(expected.begin(), expected.end());
              EXPECT_EQ(sorted_int32(result, 0, stream), expected);
            }};
  }
  if (name == "split_shuffle") {
    return {load_values,
            [](int) {
              return std::make_shared<GatherNode>(
                std::make_shared<ShuffleNode>(scan_values(), SplitPartitioner{}));
            },
            2,
            [](Table const& result, int world_size, cuda::stream_ref stream, auto) {
              EXPECT_EQ(sorted_int32(result, 0, stream), all_values(world_size));
            }};
  }
  if (name == "hash_shuffle") {
    return {load_mixed,
            [](int) {
              auto scan = std::make_shared<TableScanNode>(
                "mixed", std::vector<std::string>{"key", "flag", "name"});
              auto key = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64});
              return std::make_shared<GatherNode>(
                std::make_shared<ShuffleNode>(scan, HashPartitioner{{key}}));
            },
            2,
            [](Table const& result,
               int world_size,
               cuda::stream_ref stream,
               rmm::device_async_resource_ref mr) {
              std::vector<MixedRow> expected;
              for (int rank = 0; rank < world_size; ++rank) {
                std::vector<MixedRow> const own = mixed_rows(rank);
                expected.insert(expected.end(), own.begin(), own.end());
              }
              std::sort(expected.begin(), expected.end());
              EXPECT_EQ(read_mixed(result, stream, mr), expected);
            }};
  }
  if (name == "aggregate") {
    // The grouped aggregation owns its output, so its pipeline does not keep the shuffle's
    // publications alive. Only the lease protects them from being freed while another rank reads.
    return {
      load_values,
      [](int) {
        auto value    = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
        auto shuffled = std::make_shared<ShuffleNode>(scan_values(), HashPartitioner{{value}});
        auto grouped  = std::make_shared<AggregationNode>(
          shuffled,
          nullptr,
          std::vector<AggregationNode::Aggregate>{{value, AggregationNode::AggregateFunction::SUM}},
          std::vector<std::shared_ptr<Expression const>>{value},
          AggregationNode::Tuning{});
        return std::make_shared<GatherNode>(grouped);
      },
      1,
      [](Table const& result, int world_size, cuda::stream_ref stream, auto) {
        std::vector<std::int32_t> keys =
          test::read_int32_column(result.column(0), result.num_rows(), stream);
        std::vector<std::int64_t> sums =
          test::read_int64_column(result.column(1), result.num_rows(), stream);
        std::vector<std::pair<std::int32_t, std::int64_t>> groups;
        for (std::size_t row_idx = 0; row_idx < keys.size(); ++row_idx) {
          groups.emplace_back(keys[row_idx], sums[row_idx]);
        }
        std::sort(groups.begin(), groups.end());
        std::vector<std::pair<std::int32_t, std::int64_t>> expected;
        for (std::int32_t value : all_values(world_size)) {
          expected.emplace_back(value, value);
        }
        EXPECT_EQ(groups, expected);
      }};
  }
  if (name == "semi_join") {
    return {load_semi_join,
            replicated_semi_join,
            2,
            [](Table const& result, int world_size, cuda::stream_ref stream, auto) {
              ASSERT_EQ(world_size, 2);
              EXPECT_EQ(sorted_int32(result, 0, stream),
                        (std::vector<std::int32_t>{0, 16, 32, 116, 132, 166}));
            }};
  }
#ifdef DBCOMPILER_ENABLE_PARQUET
  if (name == "file_gather") {
    return {load_file,
            [](int) { return std::make_shared<GatherNode>(scan_values()); },
            1,
            [](Table const& result, int, cuda::stream_ref stream, auto) {
              EXPECT_EQ(sorted_int32(result, 0, stream),
                        sequence(0, file_row_groups * file_rows_per_group));
            }};
  }
  if (name == "file_order") {
    return {load_files_out_of_order,
            [](int) { return std::make_shared<GatherNode>(scan_values()); },
            1,
            {},
            "different plan"};
  }
#endif
  if (name == "uneven_bound") {
    // Every rank's bound exceeds the groups its instances see, but the ranks resolve different
    // bounds from their own catalogs. That is the same plan, so the run must succeed.
    Scenario aggregate = scenario("aggregate");
    aggregate.load     = load_values_with_uneven_bound;
    aggregate.plan     = [](int) {
      auto value    = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
      auto shuffled = std::make_shared<ShuffleNode>(scan_values(), HashPartitioner{{value}});
      AggregationNode::Tuning tuning;
      tuning.cardinality_upper_bound_table = "bound";
      auto grouped                         = std::make_shared<AggregationNode>(
        shuffled,
        nullptr,
        std::vector<AggregationNode::Aggregate>{{value, AggregationNode::AggregateFunction::SUM}},
        std::vector<std::shared_ptr<Expression const>>{value},
        tuning);
      return std::make_shared<GatherNode>(grouped);
    };
    return aggregate;
  }
  if (name == "scan_mismatch") {
    // The plans have the same shape and no generated code, and differ only in the scanned column.
    return {load_pair,
            [](int rank) {
              return std::make_shared<GatherNode>(std::make_shared<TableScanNode>(
                "pair", std::vector<std::string>{rank == 0 ? "x" : "y"}));
            },
            1,
            {},
            "different plan"};
  }
  throw LogicError{"Unknown multi-rank scenario " + std::string{name}};
}

/// A port that nothing listens on, outside the range the kernel picks source ports from.
std::uint16_t unused_port()
{
  std::mt19937 generator{std::random_device{}()};
  std::uniform_int_distribution<int> distribution{20000, 29999};
  for (int attempt = 0; attempt < 100; ++attempt) {
    auto const port = static_cast<std::uint16_t>(distribution(generator));
    int const fd    = socket(AF_INET6, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) { continue; }
    int const v6_only = 0;
    setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6_only, sizeof(v6_only));
    sockaddr_in6 address{};
    address.sin6_family = AF_INET6;
    address.sin6_addr   = in6addr_any;
    address.sin6_port   = htons(port);
    bool const free = bind(fd, reinterpret_cast<sockaddr const*>(&address), sizeof(address)) == 0;
    close(fd);
    if (free) { return port; }
  }
  throw SystemError{"multi-rank test: no unused port"};
}

std::string random_token()
{
  std::random_device device;
  return std::to_string(device()) + "-" + std::to_string(device());
}

void compile(std::vector<Pipeline> const& pipelines)
{
  CUDADeviceGuard const guard{gpu};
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
    container->prepare(gpu);
  }
}

// ------------------------------------------------------------------------------------------------
// Ranks inside one process.

/// Allocations that are live in any rank of a cluster formed inside this process.
class LiveAllocations {
 public:
  void add(void const* pointer, std::size_t bytes)
  {
    std::lock_guard const lock{mutex_};
    allocations_[reinterpret_cast<std::uintptr_t>(pointer)] = bytes;
  }
  void remove(void const* pointer)
  {
    std::lock_guard const lock{mutex_};
    allocations_.erase(reinterpret_cast<std::uintptr_t>(pointer));
  }
  [[nodiscard]] bool contains(void const* address, std::size_t bytes) const
  {
    auto const start = reinterpret_cast<std::uintptr_t>(address);
    std::lock_guard const lock{mutex_};
    auto allocation = allocations_.upper_bound(start);
    if (allocation == allocations_.begin()) { return false; }
    --allocation;
    return start + bytes <= allocation->first + allocation->second;
  }

 private:
  mutable std::mutex mutex_;
  std::map<std::uintptr_t, std::size_t> allocations_;
};

/**
 * @brief Stands in for NIXL between ranks that share this process.
 *
 * A descriptor is an address, which every rank here can read directly. Like NIXL, it describes only
 * memory inside the rank's registered pool. Unlike NIXL, a read checks that the memory it reads is
 * still allocated, so a chunk freed while another rank needs it fails the test instead of reading
 * stale bytes. Reads can also be delayed or made to fail.
 */
class LoopbackRemoteMemory final : public RemoteMemory {
 public:
  struct Descriptor final : RemoteBufferDescriptor {
    Descriptor(void const* address, std::size_t bytes) : address{address}, bytes{bytes} {}
    void const* address;
    std::size_t bytes;
  };

  LoopbackRemoteMemory(std::span<std::byte> registered, LiveAllocations const& live)
    : registered_{registered}, live_{live}
  {
  }

  void describe(void const* address,
                std::size_t bytes,
                std::vector<std::byte>& output) const override
  {
    auto const* start = static_cast<std::byte const*>(address);
    DBCOMPILER_EXPECTS(bytes > 0 && start >= registered_.data() &&
                         start + bytes <= registered_.data() + registered_.size(),
                       "loopback: described range is not inside registered memory");
    auto const fields =
      std::array{reinterpret_cast<std::uint64_t>(address), static_cast<std::uint64_t>(bytes)};
    auto const encoded = std::as_bytes(std::span{fields});
    output.insert(output.end(), encoded.begin(), encoded.end());
  }

  std::shared_ptr<RemoteBufferDescriptor const> deserialize_descriptor(
    std::span<std::byte const>& input) const override
  {
    std::array<std::uint64_t, 2> fields{};
    DBCOMPILER_EXPECTS(input.size() >= sizeof(fields), "loopback: descriptor ends early");
    std::memcpy(fields.data(), input.data(), sizeof(fields));
    input = input.subspan(sizeof(fields));
    return std::make_shared<Descriptor const>(reinterpret_cast<void const*>(fields[0]),
                                              static_cast<std::size_t>(fields[1]));
  }

  void read(std::span<RemoteRead const> batch) const override
  {
    std::this_thread::sleep_for(read_delay);
    if (fail_reads) { throw std::runtime_error{"injected remote read failure"}; }
    for (RemoteRead const& request : batch) {
      auto const* descriptor = dynamic_cast<Descriptor const*>(&request.source);
      DBCOMPILER_EXPECTS(descriptor != nullptr, "loopback: foreign descriptor");
      DBCOMPILER_EXPECTS(live_.contains(descriptor->address, request.bytes),
                         "loopback: read of memory that its owner already freed");
      DBCOMPILER_EXPECTS(live_.contains(request.destination, request.bytes),
                         "loopback: destination freed before its read completed");
      DBCOMPILER_CUDA_TRY(
        cudaMemcpy(request.destination, descriptor->address, request.bytes, cudaMemcpyDefault));
      ++reads;
    }
  }

  std::chrono::milliseconds read_delay{0};
  bool fail_reads = false;
  mutable std::atomic<SizeType> reads{0};

 private:
  std::span<std::byte> registered_;
  LiveAllocations const& live_;
};

/// One rank of a cluster inside this process: its own runtime, pool, catalog, and plan.
class InProcessRank {
 public:
  explicit InProcessRank(LiveAllocations& live) : live_{live}
  {
    GPURuntimeOptions options;
    options.pool_kind                         = DevicePoolKind::rmm;
    options.pool_bytes                        = pool_bytes;
    options.device_cache_percent_of_pool      = 0;
    NumaNodeRuntimeOptions const host_options = test_host_options();
    runtimes_ = GPURuntime::create_group(std::span{&gpu, 1}, options, host_options);
    upstream_ = runtimes_.front()->mr();
    tracked_  = std::make_unique<rmm::mr::callback_memory_resource>(
      [this](std::size_t bytes, cuda::stream_ref stream, void*) {
        void* pointer = upstream_->allocate(stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
        live_.add(pointer, bytes);
        return pointer;
      },
      [this](void* pointer, std::size_t bytes, cuda::stream_ref stream, void*) {
        live_.remove(pointer);
        upstream_->deallocate(stream, pointer, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      });
    memory_ = std::make_unique<LoopbackRemoteMemory>(*runtimes_.front()->pool_allocation(), live_);
  }

  // Members go in reverse order: the plan and catalog release their buffers through the tracked
  // resource before the runtime and its pool.
  ~InProcessRank() { runtimes_.front()->synchronize(); }

  [[nodiscard]] GPURuntime& runtime() const { return *runtimes_.front(); }
  [[nodiscard]] rmm::device_async_resource_ref mr() const { return *tracked_; }
  [[nodiscard]] Catalog& catalog() { return catalog_; }
  [[nodiscard]] LoopbackRemoteMemory& memory() const { return *memory_; }
  [[nodiscard]] std::vector<Pipeline>& pipelines() { return pipelines_; }

  /// Runs this rank's pipelines as `rank` of `world_size`, and returns its result.
  std::unique_ptr<Table> execute(int rank,
                                 int world_size,
                                 std::uint16_t port,
                                 std::string const& token,
                                 SizeType instances_per_gpu,
                                 std::uint64_t fingerprint)
  {
    ClusterControlPlaneOptions control;
    control.bootstrap_timeout = 30s;
    control.barrier_timeout   = 60s;
    std::unique_ptr<ClusterControlPlane> control_plane =
      ClusterControlPlane::connect({rank, world_size, rank, "localhost", port, token}, {}, control);
    ExecuteOptions options;
    options.num_instances = instances_per_gpu * static_cast<SizeType>(world_size);
    options.num_threads   = 4;
    RunPlacement const placement{
      std::span{&gpu, 1}, options, static_cast<SizeType>(rank), static_cast<SizeType>(world_size)};
    GPURuntime& runtime = this->runtime();
    ExecutionResource const resource{gpu,
                                     runtime.stream(),
                                     mr(),
                                     &runtime.workers(),
                                     runtime.host_runtime()->cpus(),
                                     runtime.host_runtime()->staging_mr(),
                                     nullptr,
                                     runtime.host_runtime()->io_cache()};
    ClusterRunContext const cluster{control_plane.get(), memory_.get(), fingerprint};
    std::unique_ptr<Table> result = execute_pipeline_stages(pipelines_,
                                                            make_stages(pipelines_),
                                                            catalog_,
                                                            placement,
                                                            std::span{&resource, 1},
                                                            runtime.topology(),
                                                            ExchangeLayout::dense,
                                                            nullptr,
                                                            &cluster);
    runtime.synchronize();
    return result;
  }

 private:
  LiveAllocations& live_;
  std::vector<std::shared_ptr<GPURuntime>> runtimes_;
  std::optional<rmm::device_async_resource_ref> upstream_;
  std::unique_ptr<rmm::mr::callback_memory_resource> tracked_;
  std::unique_ptr<LoopbackRemoteMemory> memory_;
  Catalog catalog_;
  std::vector<Pipeline> pipelines_;
};

class MultiRankTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    int count = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&count));
    if (count < 1) { GTEST_SKIP() << "Requires a GPU"; }
  }

  /// Creates `world_size` ranks, loads their data, and lowers and compiles their plans.
  void prepare(int world_size, Scenario const& scenario)
  {
    for (int rank = 0; rank < world_size; ++rank) {
      auto& created = ranks_.emplace_back(std::make_unique<InProcessRank>(live_));
      CUDADeviceGuard const guard{gpu};
      scenario.load(created->catalog(), rank, created->runtime().stream(), created->mr());
      std::shared_ptr<PlanNode const> const plan = scenario.plan(rank);
      created->pipelines() = PlanLowering{created->catalog(), ExchangeLayout::dense}.lower(*plan);
      require_node_local_dependencies(created->pipelines());
      compile(created->pipelines());
    }
  }

  /// Runs every rank on its own thread and returns their results, or the exception each threw.
  std::vector<std::future<std::unique_ptr<Table>>> run(SizeType instances_per_gpu,
                                                       std::vector<std::uint64_t> fingerprints = {})
  {
    fingerprints.resize(ranks_.size(), 42);
    std::uint16_t const port = unused_port();
    std::string const token  = random_token();
    std::vector<std::future<std::unique_ptr<Table>>> results;
    for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
      InProcessRank& executing   = *ranks_[rank];
      int const world_size       = static_cast<int>(ranks_.size());
      std::uint64_t const marker = fingerprints[rank];
      results.push_back(std::async(std::launch::async, [=, &executing] {
        CUDADeviceGuard const guard{gpu};
        return executing.execute(
          static_cast<int>(rank), world_size, port, token, instances_per_gpu, marker);
      }));
    }
    for (auto& result : results) {
      EXPECT_EQ(result.wait_for(120s), std::future_status::ready);
    }
    return results;
  }

  /// Runs a scenario and checks rank 0's result and every other rank's null result.
  void run_scenario(std::string_view name, int world_size)
  {
    Scenario const selected = scenario(name);
    prepare(world_size, selected);
    auto results = run(selected.instances_per_gpu);
    for (int rank = 0; rank < world_size; ++rank) {
      std::unique_ptr<Table> const result = results[rank].get();
      if (rank != 0) {
        EXPECT_EQ(result, nullptr);
        continue;
      }
      ASSERT_NE(result, nullptr);
      CUDADeviceGuard const guard{gpu};
      selected.check(*result, world_size, ranks_[0]->runtime().stream(), ranks_[0]->mr());
    }
  }

  void TearDown() override { ranks_.clear(); }

  LiveAllocations live_;
  std::vector<std::unique_ptr<InProcessRank>> ranks_;
};

TEST_F(MultiRankTest, GatherCollectsEveryRanksRowsOnRankZero)
{
  for (int world_size : {2, 3}) {
    SCOPED_TRACE(world_size);
    run_scenario("gather", world_size);
    for (std::size_t rank = 1; rank < ranks_.size(); ++rank) {
      EXPECT_EQ(ranks_[rank]->memory().reads.load(), 0) << "only rank 0 receives a gather";
    }
    EXPECT_GT(ranks_[0]->memory().reads.load(), 0);
    ranks_.clear();
  }
}

TEST_F(MultiRankTest, BroadcastReachesEveryInstanceOnEveryRank) { run_scenario("broadcast", 2); }

TEST_F(MultiRankTest, SplitShuffleBalancesRowsAcrossRanks) { run_scenario("split_shuffle", 2); }

TEST_F(MultiRankTest, HashShuffleCarriesNullsAndLongStringsAcrossRanks)
{ run_scenario("hash_shuffle", 2); }

TEST_F(MultiRankTest, ReplicatedSemiJoinNumbersBroadcastChunksAlikeOnEveryRank)
{ run_scenario("semi_join", 2); }

#ifdef DBCOMPILER_ENABLE_PARQUET
TEST_F(MultiRankTest, EachRankScansItsShareOfTheRowGroups)
{
  std::filesystem::path const directory =
    std::filesystem::temp_directory_path() / ("multi-rank-" + random_token());
  std::filesystem::create_directories(directory);
  std::string const path = (directory / "values.parquet").string();
  write_row_group_file(path);
  setenv(file_variable, path.c_str(), 1);
  run_scenario("file_gather", 2);
  unsetenv(file_variable);
  ranks_.clear();
  std::filesystem::remove_all(directory);
}
#endif

TEST_F(MultiRankTest, PublicationsOutliveRemoteReadsUntilTheConsumingStageEnds)
{
  Scenario const selected = scenario("aggregate");
  prepare(2, selected);
  // Without the lease, rank 0 would free the shuffle partitions for rank 1 as soon as its own
  // aggregation finishes, which is before rank 1's delayed reads.
  std::vector<Pipeline> const& pipelines = ranks_[0]->pipelines();
  PipelineId const shuffle_producer      = 0;
  for (PipelineId pipeline_id = 1; pipeline_id < pipelines.size(); ++pipeline_id) {
    auto const& retained = pipelines[pipeline_id].retained_provenance_dependencies;
    ASSERT_EQ(std::count(retained.begin(), retained.end(), shuffle_producer), 0)
      << "the scenario needs a consumer that does not retain the shuffle's storage";
  }
  ranks_[1]->memory().read_delay      = 300ms;
  auto results                        = run(selected.instances_per_gpu);
  std::unique_ptr<Table> const result = results[0].get();
  EXPECT_EQ(results[1].get(), nullptr);
  ASSERT_NE(result, nullptr);
  CUDADeviceGuard const guard{gpu};
  selected.check(*result, 2, ranks_[0]->runtime().stream(), ranks_[0]->mr());
  EXPECT_GT(ranks_[1]->memory().reads.load(), 0);
}

TEST_F(MultiRankTest, RanksWithDifferentPlansFailAtTheirFirstBarrier)
{
  prepare(2, scenario("gather"));
  auto results = run(1, {1, 2});
  for (auto& result : results) {
    try {
      (void)result.get();
      ADD_FAILURE() << "a rank ran a mismatched plan";
    } catch (std::exception const& error) {
      EXPECT_NE(std::string{error.what()}.find("different plan"), std::string::npos)
        << error.what();
    }
  }
}

TEST_F(MultiRankTest, AFailedReadFailsEveryRankWithinTheStage)
{
  prepare(2, scenario("broadcast"));
  ranks_[1]->memory().fail_reads = true;
  auto results                   = run(2);
  EXPECT_THROW(
    {
      try {
        (void)results[1].get();
      } catch (std::runtime_error const& error) {
        EXPECT_NE(std::string{error.what()}.find("injected"), std::string::npos) << error.what();
        throw;
      }
    },
    std::runtime_error);
  EXPECT_THROW(
    {
      try {
        (void)results[0].get();
      } catch (ClusterError const& error) {
        EXPECT_NE(std::string{error.what()}.find("injected"), std::string::npos) << error.what();
        throw;
      }
    },
    ClusterError);
}

TEST_F(MultiRankTest, ChunksOutsideTheRegisteredPoolAreStagedForRemoteReads)
{
  // Rank 1's input lives outside its pool. Publication stages it before announcing it.
  rmm::mr::cuda_memory_resource outside_pool;
  ranks_.push_back(std::make_unique<InProcessRank>(live_));
  ranks_.push_back(std::make_unique<InProcessRank>(live_));
  for (int rank = 0; rank < 2; ++rank) {
    CUDADeviceGuard const guard{gpu};
    InProcessRank& created = *ranks_[rank];
    rmm::device_async_resource_ref const mr =
      rank == 0 ? created.mr() : rmm::device_async_resource_ref{outside_pool};
    load_values(created.catalog(), rank, created.runtime().stream(), mr);
    created.pipelines() = PlanLowering{created.catalog(), ExchangeLayout::dense}.lower(
      *std::make_shared<GatherNode>(scan_values()));
    compile(created.pipelines());
  }
  auto results                  = run(1);
  std::unique_ptr<Table> result = results[0].get();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(sorted_int32(*result, 0, ranks_[0]->runtime().stream()), all_values(2));
  EXPECT_EQ(results[1].get(), nullptr);
  // Results and catalogs must release their buffers before their resources go away.
  result.reset();
  ranks_.clear();
}

TEST_F(MultiRankTest, PlacementPutsInstancesNodeMajorAndSingletonsOnRankZero)
{
  std::vector<GPUDeviceId> const gpus{GPUDeviceId{0}, GPUDeviceId{1}};
  ExecuteOptions options;
  options.num_instances = 6;
  RunPlacement const rank_zero{gpus, options, 0, 2};
  RunPlacement const rank_one{gpus, options, 1, 2};
  // Four GPUs in all: rank 0 holds global GPUs 0 and 1, rank 1 holds 2 and 3.
  std::vector<SizeType> ranks;
  for (SizeType instance = 0; instance < 6; ++instance) {
    ranks.push_back(rank_zero.rank_of(instance));
    EXPECT_NE(rank_zero.is_local(instance), rank_one.is_local(instance));
  }
  EXPECT_EQ(ranks, (std::vector<SizeType>{0, 0, 1, 1, 0, 0}));
  EXPECT_EQ(rank_one.gpu_index(3), 1);
  EXPECT_EQ(RunPlacement(gpus, {}, 1, 2).num_instances, 4);
  ExecuteOptions too_few;
  too_few.num_instances = 3;
  EXPECT_THROW(RunPlacement(gpus, too_few, 0, 2), LogicError);
}

TEST(MultiNodeLoweringTest, RejectsDependenciesAcrossWidthsWithoutAnExchange)
{
  Catalog catalog;
  catalog.register_table("input", {{"value", DataType{DataType::INT64}}});
  DataType const int64_type{DataType::INT64};
  auto scan  = std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"});
  auto total = std::make_shared<AggregationNode>(
    std::make_shared<GatherNode>(scan),
    nullptr,
    std::vector<AggregationNode::Aggregate>{{std::make_shared<ColumnRefExpression>(0u, int64_type),
                                             AggregationNode::AggregateFunction::SUM}},
    std::vector<std::shared_ptr<Expression const>>{},
    AggregationNode::Tuning{});
  auto value = std::make_shared<ColumnRefExpression>(0u, int64_type, ExpressionInputSide::left);
  auto sum   = std::make_shared<ColumnRefExpression>(0u, int64_type, ExpressionInputSide::right);
  auto above = std::make_shared<BinaryExpression>(BinaryOperator::GREATER, value, sum);
  // Every parallel probe instance reads the single total directly, which only one node holds.
  GatherNode const direct{std::make_shared<SingletonJoinNode>(scan, total, above)};
  std::vector<Pipeline> const pipelines =
    PlanLowering{catalog, ExchangeLayout::dense}.lower(direct);
  EXPECT_THROW(require_node_local_dependencies(pipelines), NotImplementedError);
  // Broadcasting the total gives every instance its own copy through an exchange.
  GatherNode const broadcast{
    std::make_shared<SingletonJoinNode>(scan, std::make_shared<BroadcastNode>(total), above)};
  EXPECT_NO_THROW(
    require_node_local_dependencies(PlanLowering{catalog, ExchangeLayout::dense}.lower(broadcast)));
}

using MultiNodeDictionaryTest = test::TestWithRmm;

TEST_F(MultiNodeDictionaryTest, RejectsConversionsBetweenStringsAndDictionaryIds)
{
  Catalog catalog;
  auto names = test::make_string_column({"apple", "banana"}, stream(), mr());
  names->reindex(test::make_pos_list({0, 1, 1, 0}, stream(), mr()));
  catalog.register_table("fruit", {{"name", names->type(), names->encoding()}});
  SizeType const num_rows = names->num_rows();
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(names));
  catalog.append_partition("fruit", std::make_unique<Table>(num_rows, std::move(columns)));
  catalog.maintain_dictionaries({{GPUDeviceId{0}, stream(), mr(), mr()}}, 10);
  ASSERT_TRUE(catalog.get_schema("fruit")[0].dict_is_global);
  catalog.register_table("orders", {{"fruit_id", DataType{DataType::INT32}}});

  // A rank's dictionary is global only within its own process, so neither direction may run
  // across nodes. Lowering accepts both plans, and only the multi-node check rejects them.
  PlanLowering const lowering{catalog, ExchangeLayout::dense};
  std::vector<StringIdMappingColumn> const fruit_name{{0, "fruit", "name"}};
  auto fruit  = std::make_shared<TableScanNode>("fruit", std::vector<std::string>{"name"});
  auto orders = std::make_shared<TableScanNode>("orders", std::vector<std::string>{"fruit_id"});
  for (bool const to_string : {false, true}) {
    SCOPED_TRACE(to_string ? "IDs to strings" : "strings to IDs");
    GatherNode const plan{
      std::make_shared<StringIdMappingNode>(to_string ? orders : fruit, fruit_name, to_string)};
    std::vector<Pipeline> const pipelines = lowering.lower(plan);
    try {
      reject_dictionary_id_conversions(pipelines);
      ADD_FAILURE() << "a multi-node compile accepted a dictionary ID conversion";
    } catch (NotImplementedError const& error) {
      EXPECT_NE(std::string{error.what()}.find("fruit.name"), std::string::npos) << error.what();
    }
  }
  EXPECT_NO_THROW(reject_dictionary_id_conversions(lowering.lower(GatherNode{fruit})));
}

// ------------------------------------------------------------------------------------------------
// Ranks in separate processes, reading each other's memory through NIXL.

constexpr char const* scenario_variable = "DBCOMPILER_MULTI_RANK_SCENARIO";

// Both ranks publish a string slice. Only a slice that needs staging should compact its characters.
void check_dense_vmm_string_slice(ClusterRuntime& cluster, bool registered_source)
{
  GPURuntime& runtime = *cluster.runtimes().front();
  CUDADeviceGuard const guard{runtime.device()};
  std::array const devices{runtime.device()};
  SizeType const rank = static_cast<SizeType>(cluster.rank());
  SizeType const peer = 1 - rank;
  RunPlacement const placement{devices, {}, rank, 2};
  std::array const resources{CUDAExchangeResource{runtime.device(), runtime.mr()}};
  ClusterExchangeBackend exchange{resources,
                                  {{ExchangeDeliveryClass::borrow}},
                                  placement,
                                  *cluster.remote_memory(),
                                  cluster.control_plane()};
  std::vector<std::string> const labels{std::string(4096, 'x'),
                                        "second long string on rank " + std::to_string(rank),
                                        "another long string from rank " + std::to_string(rank)};
  rmm::mr::cuda_memory_resource outside_pool;
  std::vector<std::unique_ptr<Column>> columns;
  rmm::device_async_resource_ref const source_mr =
    registered_source ? runtime.mr() : rmm::device_async_resource_ref{outside_pool};
  columns.push_back(test::make_string_column(labels, runtime.stream(), source_mr));
  Table const source{3, std::move(columns)};
  StageCompletion completion;
  std::array const receivers{rank, peer};
  auto publication = exchange.make_publication(0, rank, receivers, completion);
  publication->append_to(peer, source.view(1, 3, {0}), runtime.stream(), runtime.mr());
  runtime.synchronize();
  publication->finish();
  completion.wait();
  auto messages = cluster.control_plane().barrier(exchange.take_announcements());
  exchange.receive_announcements(peer, messages[peer]);
  auto input = exchange.make_input(0, rank);
  auto chunk = input->next(runtime.stream());
  ASSERT_NE(chunk, nullptr);
  Column const* label = chunk->column(0);
  std::size_t const expected_bytes =
    registered_source
      ? source.column(0)->varlen_size()
      : align_up(labels[1].size(), std::size_t{4}) + align_up(labels[2].size(), std::size_t{4});
  EXPECT_EQ(label->varlen_size(), expected_bytes);
  EXPECT_EQ(test::read_strings(label, 2, runtime.stream(), runtime.mr()),
            (std::vector<std::string>{"second long string on rank " + std::to_string(peer),
                                      "another long string from rank " + std::to_string(peer)}));
  // Split the peer's chunk between the two receivers and publish it again.
  auto split = exchange.make_publication(1, rank, receivers, completion);
  split->append_to(rank, chunk->view(0, 1, {0}), runtime.stream(), runtime.mr());
  split->append_to(peer, chunk->view(1, 2, {0}), runtime.stream(), runtime.mr());
  runtime.synchronize();
  split->finish();
  completion.wait();
  messages = cluster.control_plane().barrier(exchange.take_announcements());
  exchange.receive_announcements(peer, messages[peer]);
  auto partitions = exchange.make_input(1, rank);
  // Inputs are ordered by producer. Our own producer kept row 0 from the peer; the peer's
  // producer sent back row 1 from our original chunk.
  for (SizeType producer = 0; producer < 2; ++producer) {
    auto partition = partitions->next(runtime.stream());
    ASSERT_NE(partition, nullptr);
    std::string const expected =
      producer == rank ? "second long string on rank " + std::to_string(peer) : labels[2];
    Column const* value = partition->column(0);
    EXPECT_EQ(value->varlen_size(), align_up(expected.size(), std::size_t{4}));
    EXPECT_EQ(test::read_strings(value, 1, runtime.stream(), runtime.mr()),
              std::vector<std::string>{expected});
  }
  cluster.control_plane().barrier();
}

/// Runs one rank of a scenario. MultiRankProcessTest starts this test in one process per rank.
TEST(MultiRankProcess, Run)
{
  char const* name = std::getenv(scenario_variable);
  if (name == nullptr) { GTEST_SKIP() << "Runs only as a rank started by MultiRankProcessTest"; }
  ClusterEnvironment const environment = ClusterEnvironment::from_environment();
  Scenario const selected              = scenario(name);
  GPURuntimeOptions options;
  options.pool_kind                         = DevicePoolKind::rmm;
  options.pool_bytes                        = pool_bytes;
  options.device_cache_percent_of_pool      = 0;
  NumaNodeRuntimeOptions const host_options = test_host_options();
  std::vector<std::shared_ptr<GPURuntime>> runtimes;
  ClusterRuntimeOptions cluster_options;
  cluster_options.num_threads                     = 4;
  cluster_options.control_plane.bootstrap_timeout = 60s;
  cluster_options.control_plane.barrier_timeout   = 60s;
  if (std::getenv("DBCOMPILER_TEST_POOL_AUTOMATIC") != nullptr) {
    options.pool_kind = DevicePoolKind::automatic;
  }
  bool const vmm = std::getenv("DBCOMPILER_TEST_VMM") != nullptr;
  if (vmm) {
    options.pool_kind = DevicePoolKind::rmm_fabric;
  } else {
    cluster_options.transport = ClusterTransport::nixl;
  }
  if (std::getenv("DBCOMPILER_TEST_TRANSPORT_MISMATCH")) {
    cluster_options.transport =
      environment.rank == 0 ? ClusterTransport::vmm : ClusterTransport::nixl;
    try {
      (void)ClusterRuntime::create(
        environment, std::span{&gpu, 1}, options, cluster_options, host_options);
      FAIL() << "Cluster accepted mismatched transports";
    } catch (ClusterError const& error) {
      std::string const message = error.what();
      EXPECT_NE(message.find("same GPU pool kind, transport, and protocol version"),
                std::string::npos)
        << message;
    }
    return;
  }
  if (std::getenv("DBCOMPILER_TEST_VMM_RMM")) {
    cluster_options.transport = ClusterTransport::vmm;
    EXPECT_THROW((void)ClusterRuntime::create(
                   environment, std::span{&gpu, 1}, options, cluster_options, host_options),
                 LogicError);
    return;
  }
  std::vector<GPUDeviceId> devices{gpu};
  bool const check_vmm_buffers = std::getenv("DBCOMPILER_TEST_VMM_BUFFERS") != nullptr;
  if (check_vmm_buffers) {
    int count = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&count));
    if (count >= 2) { devices.push_back(GPUDeviceId{1}); }
  }
  auto cluster =
    ClusterRuntime::create(environment, devices, options, cluster_options, host_options);
  ASSERT_EQ(cluster->num_threads(), 4);
  if (check_vmm_buffers) {
    RemoteMemory const& memory = *cluster->remote_memory();
    ASSERT_TRUE(memory.supports_borrow());
    check_dense_vmm_string_slice(*cluster, /*registered_source=*/true);
    check_dense_vmm_string_slice(*cluster, /*registered_source=*/false);
    auto const& owner = *cluster->runtimes().back();
    CUDADeviceGuard const owner_guard{owner.device()};
    constexpr std::size_t source_bytes = 2 * sizeof(int);
    rmm::device_buffer source{source_bytes, owner.stream(), owner.mr()};
    owner.stream().sync();
    ClusterPayload descriptor;
    // Publish only the first value so a two-value borrow is in the pool but outside the slice.
    memory.describe(source.data(), sizeof(int), descriptor);
    auto messages = cluster->control_plane().barrier(
      std::vector<ClusterPayload>(environment.world_size, descriptor));
    int const peer = 1 - environment.rank;
    std::span<std::byte const> bytes{messages.at(peer)};
    auto remote = memory.deserialize_descriptor(bytes);
    ASSERT_TRUE(bytes.empty());
    for (auto const& receiver : cluster->runtimes()) {
      CUDADeviceGuard const guard{receiver->device()};
      Buffer view = memory.borrow(*remote, peer, sizeof(int), receiver->mr());
      EXPECT_FALSE(view.owns());
      EXPECT_EQ(view.location(), MemoryLocation::remote_device(peer, owner.device()));
      EXPECT_THROW((void)memory.borrow(*remote, peer, source_bytes, receiver->mr()), LogicError);
      EXPECT_THROW((void)memory.borrow(*remote, peer, SIZE_MAX, receiver->mr()), LogicError);
      EXPECT_THROW((void)memory.borrow(*remote, environment.rank, sizeof(int), receiver->mr()),
                   LogicError);
    }
    cluster->control_plane().barrier();
    return;
  }
  runtimes.assign(cluster->runtimes().begin(), cluster->runtimes().end());
  Catalog catalog;
  {
    CUDADeviceGuard const guard{gpu};
    selected.load(catalog, environment.rank, runtimes.front()->stream(), runtimes.front()->mr());
  }
  JitCompileService service{4};
  CompileOptions compile_options;
  compile_options.multi_node                 = true;
  std::shared_ptr<PlanNode const> const plan = selected.plan(environment.rank);
  CompiledQuery const query =
    compile_plan_async(*plan, catalog, std::span{&gpu, 1}, service, compile_options).get();
  ASSERT_EQ(query.exchange_layout(), ExchangeLayout::dense);
  ExecuteOptions execute_options;
  execute_options.num_instances =
    selected.instances_per_gpu * static_cast<SizeType>(environment.world_size);
  if (!selected.expected_failure.empty()) {
    try {
      (void)query.execute(catalog, *cluster, execute_options);
      ADD_FAILURE() << "the run should have failed";
    } catch (std::exception const& error) {
      EXPECT_NE(std::string{error.what()}.find(selected.expected_failure), std::string::npos)
        << error.what();
    }
    // The peer may still read chunks that the failed run freed, so no later work on this rank may
    // reuse their memory, not even a run outside the cluster.
    for (auto const& runtime : runtimes) {
      EXPECT_THROW((void)runtime->acquire_execution(), ClusterError);
    }
    EXPECT_THROW((void)query.execute(catalog, runtimes, {.num_threads = 1}), ClusterError);
    return;
  }
  // Every run reuses the UCX workers made for the cluster's four threads. Rank 0 alone uses fewer
  // threads, and then more, whose extra threads share workers.
  std::array<std::optional<SizeType>, 5> const thread_counts{std::nullopt, 2, 1, 6, std::nullopt};
  for (std::optional<SizeType> num_threads : thread_counts) {
    execute_options.num_threads = environment.rank == 0 ? num_threads : std::optional<SizeType>{};
    std::unique_ptr<Table> const result = query.execute(catalog, *cluster, execute_options);
    if (environment.rank != 0) {
      EXPECT_EQ(result, nullptr);
      continue;
    }
    ASSERT_NE(result, nullptr);
    CUDADeviceGuard const guard{gpu};
    selected.check(
      *result, environment.world_size, runtimes.front()->stream(), runtimes.front()->mr());
  }
}

/// Starts one process per rank on this host and returns their exit statuses.
std::vector<std::optional<int>> run_processes(int world_size,
                                              std::string const& name,
                                              std::vector<std::string> const& extra = {})
{
  std::string const port  = std::to_string(unused_port());
  std::string const token = random_token();
  std::vector<std::unique_ptr<test::ChildTestProcess>> ranks(static_cast<std::size_t>(world_size));
  for (int rank = world_size - 1; rank >= 0; --rank) {
    std::vector<std::string> const environment{"RANK=" + std::to_string(rank),
                                               "WORLD_SIZE=" + std::to_string(world_size),
                                               "LOCAL_RANK=" + std::to_string(rank),
                                               "MASTER_ADDR=localhost",
                                               "MASTER_PORT=" + port,
                                               "DBCOMPILER_JOB_TOKEN=" + token,
                                               std::string{scenario_variable} + "=" + name};
    std::vector<std::string> combined = environment;
    combined.insert(combined.end(), extra.begin(), extra.end());
    ranks[static_cast<std::size_t>(rank)] =
      std::make_unique<test::ChildTestProcess>("MultiRankProcess.Run", combined);
  }
  std::vector<std::optional<int>> statuses;
  for (auto& rank : ranks) {
    statuses.push_back(rank->wait_for_exit(5min));
  }
  return statuses;
}

#ifdef DBCOMPILER_ENABLE_NIXL
TEST(MultiRankProcessPoolTest, RejectsMismatchedTransports)
{
  EXPECT_EQ(run_processes(2, "gather", {"DBCOMPILER_TEST_TRANSPORT_MISMATCH=1"}),
            (std::vector<std::optional<int>>{0, 0}));
}
#else
TEST(MultiRankProcessPoolTest, RejectsUnavailableNIXLBeforeConnecting)
{
  ClusterEnvironment environment;
  environment.world_size     = 2;
  environment.master_address = "localhost";
  environment.master_port    = unused_port();
  environment.job_token      = random_token();
  ClusterRuntimeOptions options;
  options.transport                       = ClusterTransport::nixl;
  options.control_plane.bootstrap_timeout = 100ms;
  EXPECT_THROW((void)ClusterRuntime::create(environment, std::span{&gpu, 1}, {}, options),
               NotImplementedError);
}
#endif

TEST(MultiRankProcessPoolTest, RejectsNonexportablePoolForVMM)
{
  EXPECT_EQ(run_processes(2, "gather", {"DBCOMPILER_TEST_VMM_RMM=1"}),
            (std::vector<std::optional<int>>{0, 0}));
}

TEST(MultiRankProcessPoolTest, FabricMappingsDeliverQueryInputs)
{
  if (!std::getenv("DBCOMPILER_TEST_FABRIC")) {
    GTEST_SKIP() << "Set DBCOMPILER_TEST_FABRIC=1 on an IMEX-enabled GPU";
  }
  ASSERT_EQ(run_processes(2, "gather", {"DBCOMPILER_TEST_VMM=1", "DBCOMPILER_TEST_VMM_BUFFERS=1"}),
            (std::vector<std::optional<int>>{0, 0}));
  for (std::string const name : {"hash_shuffle", "aggregate", "semi_join", "gather"}) {
    ASSERT_EQ(run_processes(2, name, {"DBCOMPILER_TEST_VMM=1"}),
              (std::vector<std::optional<int>>{0, 0}))
      << name;
  }
}

#ifdef DBCOMPILER_ENABLE_NIXL
TEST(MultiRankProcessPoolTest, AutomaticPoolsExchangeData)
{
  EXPECT_EQ(run_processes(2, "gather", {"DBCOMPILER_TEST_POOL_AUTOMATIC=1"}),
            (std::vector<std::optional<int>>{0, 0}));
}

class MultiRankProcessTest : public ::testing::TestWithParam<std::string> {};

TEST_P(MultiRankProcessTest, TwoProcessesOnOneGPUReadEachOtherThroughNIXL)
{ EXPECT_EQ(run_processes(2, GetParam()), (std::vector<std::optional<int>>{0, 0})); }

INSTANTIATE_TEST_SUITE_P(Scenarios,
                         MultiRankProcessTest,
                         ::testing::Values("gather",
                                           "broadcast",
                                           "split_shuffle",
                                           "hash_shuffle",
                                           "aggregate",
                                           "semi_join",
                                           "uneven_bound",
                                           "scan_mismatch"));

#ifdef DBCOMPILER_ENABLE_PARQUET
TEST(MultiRankProcessFileTest, TwoProcessesScanTheirShareOfOneFile)
{
  std::filesystem::path const directory =
    std::filesystem::temp_directory_path() / ("multi-rank-" + random_token());
  std::filesystem::create_directories(directory);
  std::string const path = (directory / "values.parquet").string();
  write_row_group_file(path);
  EXPECT_EQ(run_processes(2, "file_gather", {std::string{file_variable} + "=" + path}),
            (std::vector<std::optional<int>>{0, 0}));
  std::filesystem::remove_all(directory);
}

TEST(MultiRankProcessFileTest, RanksThatRegisterFilesInAnotherOrderFailAtTheFirstBarrier)
{
  std::filesystem::path const directory =
    std::filesystem::temp_directory_path() / ("multi-rank-" + random_token());
  std::filesystem::create_directories(directory / "first");
  std::filesystem::create_directories(directory / "second");
  write_row_group_file((directory / "first" / "values.parquet").string(), 0);
  write_row_group_file((directory / "second" / "values.parquet").string(),
                       file_row_groups * file_rows_per_group);
  EXPECT_EQ(run_processes(2, "file_order", {std::string{file_variable} + "=" + directory.string()}),
            (std::vector<std::optional<int>>{0, 0}));
  std::filesystem::remove_all(directory);
}
#endif

#endif

}  // namespace
