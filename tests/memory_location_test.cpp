/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/table/buffer.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/managed_memory_resource.hpp>

#include <gtest/gtest.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

class MemoryLocationTest : public test::TestWithRmm {
 protected:
  MemoryLocation device_location() const
  {
    int device = -1;
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
    return MemoryLocation::device(GPUDeviceId{device});
  }

  // Each test allocation fits in one page, so its observed node describes the entire buffer.
  Buffer host_buffer(std::size_t bytes)
  {
    DBCOMPILER_EXPECTS(bytes > 0 && bytes <= host_resource_.huge_page_size(),
                       "Test host allocation must fit in one page");
    auto storage = std::make_unique<rmm::device_buffer>(bytes, stream(), host_mr());
    int node     = -1;
    long const status =
      ::syscall(SYS_get_mempolicy, &node, nullptr, 0UL, storage->data(), MPOL_F_ADDR | MPOL_F_NODE);
    DBCOMPILER_EXPECTS(status == 0, "Cannot inspect test allocation's NUMA node", SystemError);
    return Buffer{std::move(storage), MemoryLocation::host(CpuNumaNodeId{node})};
  }

  rmm::device_async_resource_ref host_mr() { return host_resource_; }

 private:
  THPHostMemoryResource host_resource_{static_cast<std::size_t>(::sysconf(_SC_PAGESIZE))};
};

TEST(MemoryLocationValueTest, DistinguishesUnknownHostAndEmptyLocations)
{
  EXPECT_EQ(pointer_memory_location(nullptr), MemoryLocation{});
  EXPECT_NE(MemoryLocation::host(), MemoryLocation{});
  EXPECT_FALSE(MemoryLocation::host().numa_node_id().has_value());
  EXPECT_FALSE(MemoryLocation::host().device_id().has_value());
  EXPECT_EQ(MemoryLocation::host(CpuNumaNodeId{7}).numa_node_id(), CpuNumaNodeId{7});
  EXPECT_EQ(MemoryLocation::device(GPUDeviceId{2}).device_id(), GPUDeviceId{2});
  EXPECT_FALSE(MemoryLocation::device(GPUDeviceId{2}).numa_node_id().has_value());
  EXPECT_THROW((void)MemoryLocation::host(CpuNumaNodeId{-1}), LogicError);
  EXPECT_THROW((void)MemoryLocation::device(GPUDeviceId{-1}), LogicError);
  std::array<int, 4> host_values{};
  EXPECT_EQ(pointer_memory_location(host_values.data()), MemoryLocation::host());
}

TEST(MemoryLocationValueTest, RemoteDeviceUsesPublishingRankAndGpuOrdinal)
{
  GPUDeviceId const gpu{0};
  MemoryLocation const remote = MemoryLocation::remote_device(0, gpu);
  EXPECT_EQ(remote.kind(), MemoryLocation::Kind::remote_device);
  EXPECT_FALSE(remote.device_id().has_value());
  EXPECT_EQ(remote, MemoryLocation::remote_device(0, gpu));
  EXPECT_NE(remote, MemoryLocation::remote_device(1, gpu));
  EXPECT_NE(remote, MemoryLocation::remote_device(0, GPUDeviceId{1}));
  EXPECT_NE(remote, MemoryLocation::device(gpu));
  EXPECT_THROW((void)MemoryLocation::remote_device(-1, gpu), LogicError);
  EXPECT_THROW((void)MemoryLocation::remote_device(0, GPUDeviceId{-1}), LogicError);
}

TEST_F(MemoryLocationTest, ViewsMovesAndReleasePreserveOrClearPlacement)
{
  Buffer original               = host_buffer(32);
  MemoryLocation const location = original.location();
  ASSERT_TRUE(location.numa_node_id().has_value());
  EXPECT_EQ(pointer_memory_location(original.data()), MemoryLocation::host());

  Buffer view  = original.view();
  Buffer slice = original.slice(8, 16);
  EXPECT_EQ(view.location(), location);
  EXPECT_EQ(slice.location(), location);
  EXPECT_EQ(slice.data(), static_cast<std::byte const*>(original.data()) + 8);
  EXPECT_FALSE(view.owns());
  EXPECT_EQ(original.slice(original.size(), 0).location(), MemoryLocation{});
  EXPECT_THROW((void)original.slice(33, 0), LogicError);
  EXPECT_THROW((void)original.slice(1, std::numeric_limits<std::size_t>::max()), LogicError);

  Buffer moved{std::move(original)};
  EXPECT_EQ(moved.location(), location);
  EXPECT_EQ(original.location(), MemoryLocation{});
  EXPECT_TRUE(original.empty());
  Buffer assigned;
  assigned = std::move(moved);
  EXPECT_EQ(assigned.location(), location);
  EXPECT_EQ(moved.location(), MemoryLocation{});
  auto released = assigned.release();
  EXPECT_EQ(assigned.location(), MemoryLocation{});
  EXPECT_TRUE(assigned.empty());
  EXPECT_EQ(view.location(), location);
  EXPECT_EQ(released->data(), view.data());
  EXPECT_THROW((Buffer{view.data(), view.size(), host_mr(), MemoryLocation{}}), LogicError);
  EXPECT_THROW((Buffer{nullptr, 1, mr()}), LogicError);
}

TEST_F(MemoryLocationTest, CopiesUseDestinationPlacementAndPreserveBytes)
{
  Buffer host = host_buffer(32);
  std::memset(host.mutable_data(), 0x5a, host.size());
  Buffer device      = host.copy(stream(), mr());
  Buffer copied_host = device.copy(stream(), host_mr());
  stream().sync();

  EXPECT_EQ(device.location(), device_location());
  EXPECT_EQ(copied_host.location(), MemoryLocation::host());
  EXPECT_EQ(std::memcmp(host.data(), copied_host.data(), host.size()), 0);
  EXPECT_TRUE(host.location().numa_node_id().has_value());
  EXPECT_NE(host.data(), copied_host.data());
  EXPECT_EQ(Buffer{}.copy(stream(), mr()).location(), MemoryLocation{});
}

TEST_F(MemoryLocationTest, ImportUsesAllocatingDeviceAfterDeviceSwitch)
{
  int device_count = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));
  if (device_count < 2) { GTEST_SKIP() << "Requires two visible GPUs"; }
  GPUDeviceId const original_device = *device_location().device_id();
  GPUDeviceId const other_device{(original_device.value + 1) % device_count};
  std::unique_ptr<rmm::device_buffer> storage;
  {
    rmm::cuda_set_device_raii select_device{rmm::cuda_device_id{other_device.value}};
    storage = std::make_unique<rmm::device_buffer>(
      32, stream(), rmm::mr::get_current_device_resource_ref());
  }

  ASSERT_EQ(device_location(), MemoryLocation::device(original_device));
  Buffer buffer{std::move(storage)};
  EXPECT_EQ(buffer.location(), MemoryLocation::device(other_device));
  Buffer imported{buffer.data(), buffer.size(), buffer.memory_resource()};
  EXPECT_EQ(imported.location(), buffer.location());
  EXPECT_EQ(imported.slice(4, 8).location(), buffer.location());
}

TEST_F(MemoryLocationTest, RejectsManagedStorageWithoutInventingFixedPlacement)
{
  rmm::mr::managed_memory_resource managed;
  auto storage = std::make_unique<rmm::device_buffer>(32, stream(), managed);
  EXPECT_THROW((Buffer{std::move(storage)}), NotImplementedError);
}

TEST_F(MemoryLocationTest, TableViewsPreserveEachBufferAndSharedPositionList)
{
  Buffer values   = host_buffer(3 * fixed_element_size(DataType::STRING));
  Buffer validity = host_buffer(3);
  Buffer varlen   = host_buffer(64);
  std::memset(values.mutable_data(), 0, values.size());
  std::memset(validity.mutable_data(), 1, validity.size());
  std::memset(varlen.mutable_data(), 0, varlen.size());
  MemoryLocation const value_location    = values.location();
  MemoryLocation const validity_location = validity.location();
  MemoryLocation const varlen_location   = varlen.location();
  auto column                            = std::make_unique<Column>(
    DataType{DataType::STRING, true}, 3, std::move(values), std::move(validity), std::move(varlen));
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(column));
  Table dense{3, std::move(columns)};
  auto check_host_buffers = [&](Column const* checked) {
    EXPECT_EQ(checked->data_location(), value_location);
    EXPECT_EQ(checked->validity_location(), validity_location);
    EXPECT_EQ(checked->varlen_location(), varlen_location);
  };
  check_host_buffers(dense.column(0)->view().get());
  check_host_buffers(dense.view(1, 2, {0})->column(0));
  auto positions = test::make_pos_list({2, 0}, stream(), mr());
  dense.column(0)->reindex(positions);
  std::vector<std::unique_ptr<Column>> indexed_columns;
  indexed_columns.push_back(dense.column(0)->view());
  indexed_columns.push_back(dense.column(0)->view());
  Table indexed{2, std::move(indexed_columns)};
  auto sliced = indexed.view(1, 2, {0, 1});
  check_host_buffers(sliced->column(0));
  EXPECT_EQ(sliced->column(0)->pos_list()->raw_data(), sliced->column(1)->pos_list()->raw_data());
  EXPECT_EQ(sliced->column(0)->pos_list()->location(), device_location());

  auto copied = indexed.copy(stream(), mr());
  stream().sync();
  EXPECT_EQ(copied->column(0)->data_location(), device_location());
  EXPECT_EQ(copied->column(0)->validity_location(), device_location());
  EXPECT_EQ(copied->column(0)->varlen_location(), device_location());
  EXPECT_EQ(copied->column(0)->pos_list()->location(), device_location());
  EXPECT_EQ(copied->column(0)->pos_list(), copied->column(1)->pos_list());
  check_host_buffers(indexed.column(0));
  EXPECT_EQ(test::read_strings(copied->column(0), 2, stream(), mr()),
            (std::vector<std::string>{"", ""}));
}

TEST_F(MemoryLocationTest, EncodedViewsPreserveIndependentSlotPlacement)
{
  std::vector<int64_t> values(512, 7);
  std::fill(values.begin() + 256, values.end(), 9);
  auto original           = test::make_rle_int64_column(values, stream(), mr());
  ColumnContents contents = original->release();
  ASSERT_EQ(contents.data.num_slots(), 3);
  ASSERT_TRUE(contents.data.slot(0).buffer.empty());
  Buffer& run_values = contents.data.slot(rle_run_values_offset).buffer;
  Buffer host_values = host_buffer(run_values.size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_values.mutable_data(),
                                      run_values.data(),
                                      run_values.size(),
                                      cudaMemcpyDefault,
                                      stream().get()));
  stream().sync();
  MemoryLocation const host_location = host_values.location();
  run_values                         = std::move(host_values);
  Column column{std::move(contents)};
  auto view = column.view();
  EXPECT_EQ(view->data_sequence().slot(0).buffer.location(), MemoryLocation{});
  EXPECT_EQ(view->data_sequence().slot(rle_run_values_offset).buffer.location(), host_location);
  EXPECT_EQ(view->data_sequence().slot(rle_run_ends_offset).buffer.location(), device_location());

  view->materialize(stream(), mr(), MaterializationTarget{AccessClass::plain, RowLayout::dense});
  EXPECT_EQ(view->data_location(), device_location());
  EXPECT_EQ(test::read_int64_column(view.get(), values.size(), stream()), values);
  EXPECT_EQ(column.data_sequence().slot(rle_run_values_offset).buffer.location(), host_location);
}

}  // namespace
}  // namespace dbcompiler
