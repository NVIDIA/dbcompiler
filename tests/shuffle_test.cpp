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

#include "../src/operator/shuffle/partition_materialization.hpp"
#include "../src/runtime/cuda_exchange.hpp"
#include "../src/runtime/plan_lowering.hpp"
#include "../src/runtime/query_execution.hpp"
#include "../src/runtime/stage_schedule.hpp"
#include "test_utils.hpp"

#include <dbcompiler/llvm/row_hash.hpp>
#include <dbcompiler/operator/shuffle.hpp>
#include <dbcompiler/plan/exchange.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_set>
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

  void append_to_all(std::unique_ptr<Table>,
                     cuda::stream_ref,
                     rmm::device_async_resource_ref) override
  { throw LogicError{"Split shuffle must use targeted publication"}; }

  void append_to(SizeType receiver,
                 std::unique_ptr<Table> chunk,
                 cuda::stream_ref,
                 rmm::device_async_resource_ref) override
  {
    std::lock_guard lock{state_->mutex};
    state_->chunks.at(receiver).push_back(std::move(chunk));
  }

  void finish() override { state_->finished = true; }

 private:
  std::shared_ptr<RecordedPublicationState> state_;
};

constexpr std::array delivery_classes{ExchangeDeliveryClass::borrow, ExchangeDeliveryClass::copy};

// Runs on the first `num_gpus` GPUs. Instances map round-robin onto them, so a one-GPU fixture
// places every instance on GPU 0, where forcing the copy class exercises the copying path.
class ShuffleFixture : public ::testing::Test {
 protected:
  explicit ShuffleFixture(int num_gpus) : num_gpus_{num_gpus} {}

  void SetUp() override
  {
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&previous_device_));
    int count = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&count));
    if (count < num_gpus_) { GTEST_SKIP() << "Requires " << num_gpus_ << " peer-accessible GPUs"; }
    GPURuntimeOptions options;
    options.pool_bytes                   = std::size_t{128} << 20;
    options.device_cache_percent_of_pool = 10;
    NumaNodeRuntimeOptions const host_options{.host_pool_bytes    = std::size_t{1} << 30,
                                              .staging_pool_bytes = std::size_t{1} << 30};
    std::vector<GPUDeviceId> devices;
    for (int device = 0; device < num_gpus_; ++device) {
      devices.push_back(GPUDeviceId{device});
    }
    runtimes_ = GPURuntime::create_group(devices, options, host_options);
    for (std::shared_ptr<GPURuntime> const& runtime : runtimes_) {
      if (runtime->host_runtime() == nullptr) { GTEST_SKIP() << "Requires a known CPU NUMA home"; }
    }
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
      catalog.append_partition("input", table(partition % num_gpus_, {partition}, true));
    }
    return catalog;
  }

  std::vector<CUDAExchangeResource> delivery_resources()
  {
    std::vector<CUDAExchangeResource> resources;
    for (std::shared_ptr<GPURuntime> const& runtime : runtimes_) {
      resources.push_back({runtime->device(), runtime->mr(), &runtime->transport()});
    }
    return resources;
  }

  std::unique_ptr<Table> run(std::vector<Pipeline> const& pipelines,
                             Catalog const& catalog,
                             SizeType instances,
                             SizeType hash_partitions,
                             ExchangeDeliveryClass delivery)
  {
    ExecuteOptions options;
    options.num_instances       = instances;
    options.num_hash_partitions = hash_partitions;
    options.num_threads         = 4;
    std::vector<GPUDeviceId> devices;
    for (std::shared_ptr<GPURuntime> const& runtime : runtimes_) {
      devices.push_back(runtime->device());
    }
    RunPlacement placement{devices, options};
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
    CUDAExchangeRuntime exchange{delivery_resources(), delivery};
    return execute_pipeline_stages(pipelines,
                                   make_stages(pipelines),
                                   catalog,
                                   placement,
                                   resources,
                                   runtimes_.front()->topology(),
                                   layout_for(delivery),
                                   &exchange);
  }

  std::vector<int> read(Table const& input, int gpu = 0)
  {
    CUDADeviceGuard guard{GPUDeviceId{gpu}};
    runtimes_[gpu]->stream().sync();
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

  /// Copying receivers need chunks without position lists, which only dense plans guarantee.
  static ExchangeLayout layout_for(ExchangeDeliveryClass delivery)
  {
    return delivery == ExchangeDeliveryClass::copy ? ExchangeLayout::dense
                                                   : ExchangeLayout::preserve;
  }

  void expect_hash_shuffle_preserves_rows(ExchangeDeliveryClass delivery);
  void expect_split_chain_supports_tma_consumers(ExchangeDeliveryClass delivery);

  int num_gpus_;
  int previous_device_ = 0;
  std::vector<std::shared_ptr<GPURuntime>> runtimes_;
};

class ShuffleTest : public ShuffleFixture {
 protected:
  ShuffleTest() : ShuffleFixture{2} {}
};

class SingleGPUShuffleTest : public ShuffleFixture {
 protected:
  SingleGPUShuffleTest() : ShuffleFixture{1} {}
};

class BufferedShuffleTest : public dbcompiler::test::TestWithRmm {
 protected:
  std::unique_ptr<HashPartitionCodeContainer> compile_hasher(
    Table const& input, std::vector<SizeType> preload_columns = {})
  {
    std::vector<ColumnDescriptor> descriptors;
    for (SizeType column_idx = 0; column_idx < input.num_columns(); ++column_idx) {
      Column const* column = input.column(column_idx);
      descriptors.push_back(make_column_descriptor(column->type(), column->encoding()));
    }
    auto key  = std::make_shared<ColumnRefExpression>(0, input.column(0)->type());
    auto code = std::make_unique<HashPartitionCodeContainer>(
      emit_row_hash_bitcode({key}, descriptors, preload_columns));
    JitCompileService service{1};
    service.submit({code.get()}).wait();
    return code;
  }

  std::vector<SizeType> partitions_from_metadata(HashPartitionCodeContainer const& code,
                                                 Table const& input,
                                                 SizeType num_partitions,
                                                 SizeType preload_rows)
  {
    SizeType num_rows = input.num_rows();
    std::vector<SizeType> metadata(num_rows);
    if (num_rows == 0) { return metadata; }
    ColumnLayoutResult layout = input.column_layout(code.preload_columns(), preload_rows, stream());
    SizeType const num_batches = divide_round_up(num_rows, hash_partition_batch_rows);
    rmm::device_uvector<SizeType> row_metadata(num_rows, stream(), mr());
    rmm::device_uvector<BatchPartitionRange> batch_ranges(
      static_cast<std::size_t>(num_batches) * batch_partition_capacity(num_partitions),
      stream(),
      mr());
    rmm::device_uvector<SizeType> batch_counts(num_batches, stream(), mr());
    rmm::device_uvector<SizeType> partition_counts(num_partitions, stream(), mr());
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(
      partition_counts.data(), 0, num_partitions * sizeof(SizeType), stream().get()));
    SizeType* row_metadata_ptr            = row_metadata.data();
    BatchPartitionRange* batch_ranges_ptr = batch_ranges.data();
    SizeType* batch_counts_ptr            = batch_counts.data();
    SizeType* partition_counts_ptr        = partition_counts.data();
    void* arguments[]                     = {&layout.cols,
                                             &num_rows,
                                             &preload_rows,
                                             &num_partitions,
                                             &row_metadata_ptr,
                                             &batch_ranges_ptr,
                                             &batch_counts_ptr,
                                             &partition_counts_ptr};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code.partition_kernel(),
                                     num_batches,
                                     1,
                                     1,
                                     hash_partition_block_size,
                                     1,
                                     1,
                                     static_cast<unsigned int>(layout.tile_buffer_bytes),
                                     stream().get(),
                                     arguments,
                                     nullptr));
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(metadata.data(),
                                        row_metadata.data(),
                                        metadata.size() * sizeof(SizeType),
                                        cudaMemcpyDeviceToHost,
                                        stream().get()));
    stream().sync();
    for (SizeType& packed : metadata) {
      packed = unpack_partition(packed);
    }
    return metadata;
  }

  std::shared_ptr<RecordedPublicationState> shuffle(HashPartitionCodeContainer const& code,
                                                    std::unique_ptr<Table> input,
                                                    SizeType num_partitions,
                                                    SizeType preload_rows)
  {
    auto state = std::make_shared<RecordedPublicationState>(num_partitions);
    HashShuffleSinkOperator sink{&code,
                                 preload_rows,
                                 num_partitions,
                                 num_partitions,
                                 std::make_unique<RecordedPublication>(state)};
    std::unique_ptr<Table> output;
    EXPECT_EQ(sink.execute(std::move(input), output, stream(), mr()), OperatorState::finished);
    EXPECT_EQ(output, nullptr);
    sink.finalize(stream(), mr());
    EXPECT_TRUE(state->finished);
    return state;
  }

  void verify_rows(RecordedPublicationState const& state,
                   std::vector<int32_t> const& keys,
                   std::vector<SizeType> const& expected_partitions)
  {
    std::vector<unsigned int> occurrences(keys.size(), 0);
    for (SizeType partition = 0; partition < state.chunks.size(); ++partition) {
      ASSERT_LE(state.chunks[partition].size(), 1);
      if (state.chunks[partition].empty()) { continue; }
      Table const& output = *state.chunks[partition][0];
      for (SizeType column_idx = 0; column_idx < output.num_columns(); ++column_idx) {
        Column const* column = output.column(column_idx);
        EXPECT_TRUE(column->owns_data());
        EXPECT_TRUE(column->data_spec().is_plain());
        EXPECT_EQ(column->pos_list(), nullptr);
        if (column->has_validity_mask()) { EXPECT_TRUE(column->owns_validity()); }
        if (column->varlen_size() > 0) { EXPECT_TRUE(column->owns_varlen()); }
      }
      std::vector<int32_t> const actual_keys =
        dbcompiler::test::read_int32_column(output.column(0), output.num_rows(), stream());
      std::vector<int32_t> const source_rows =
        dbcompiler::test::read_int32_column(output.column(1), output.num_rows(), stream());
      for (SizeType output_row = 0; output_row < output.num_rows(); ++output_row) {
        int32_t const source_row = source_rows[output_row];
        ASSERT_GE(source_row, 0);
        ASSERT_LT(static_cast<std::size_t>(source_row), keys.size());
        EXPECT_EQ(actual_keys[output_row], keys[source_row]);
        EXPECT_EQ(expected_partitions[source_row], partition);
        ++occurrences[source_row];
      }
    }
    EXPECT_EQ(occurrences, std::vector<unsigned int>(keys.size(), 1));
  }
};

TEST(PartitionMetadataTest, FixedSixteenBitFieldsRejectOverflow)
{
  EXPECT_TRUE(partition_metadata_fits(65536, 65536));
  EXPECT_FALSE(partition_metadata_fits(65537, 1));
  EXPECT_FALSE(partition_metadata_fits(1, 65537));
  EXPECT_FALSE(partition_metadata_fits(UINT32_MAX, 1024));

  SizeType const packed = pack_partition_metadata(5, 37);
  EXPECT_EQ(packed, (5U << 16) | 37U);
  EXPECT_EQ(unpack_partition(packed), 5);
  EXPECT_EQ(unpack_shared_offset(packed), 37);

  SizeType const full_word = pack_partition_metadata(65535, 65535);
  EXPECT_EQ(full_word, UINT32_MAX);
  EXPECT_EQ(unpack_partition(full_word), 65535);
  EXPECT_EQ(unpack_shared_offset(full_word), 65535);
}

TEST_F(BufferedShuffleTest, RejectsPartitionIdsThatWouldExceedSixteenBits)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(dbcompiler::test::make_int32_column({1}, stream()));
  std::unique_ptr<Table> input = dbcompiler::test::make_table(std::move(columns));
  std::unique_ptr<HashPartitionCodeContainer> code = compile_hasher(*input);
  auto state                                       = std::make_shared<RecordedPublicationState>(1);
  for (SizeType num_partitions : {65537U, UINT32_MAX}) {
    EXPECT_THROW(
      (HashShuffleSinkOperator{
        code.get(), 1024, num_partitions, 1, std::make_unique<RecordedPublication>(state)}),
      NotImplementedError);
  }
}

TEST_F(BufferedShuffleTest, MetadataStoresGlobalPartitionIdsAndSharedPositions)
{
  SizeType num_rows          = 4097;
  SizeType preload_rows      = 768;
  SizeType const num_batches = divide_round_up(num_rows, hash_partition_batch_rows);
  std::vector<int32_t> keys(num_rows);
  std::vector<int32_t> row_ids(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    keys[row_idx]    = static_cast<int32_t>((row_idx * 7919) % 1237);
    row_ids[row_idx] = static_cast<int32_t>(row_idx);
  }
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(dbcompiler::test::make_int32_column(keys, stream()));
  columns.push_back(dbcompiler::test::make_int32_column(row_ids, stream()));
  std::unique_ptr<Table> input = dbcompiler::test::make_table(std::move(columns));
  std::unique_ptr<HashPartitionCodeContainer> code = compile_hasher(*input);
  for (SizeType num_partitions : {7U, 127U, 128U, 129U}) {
    SCOPED_TRACE(num_partitions);
    std::vector<SizeType> const expected =
      partitions_from_metadata(*code, *input, num_partitions, preload_rows);
    ColumnLayoutResult layout = input->column_layout({}, preload_rows, stream());
    rmm::device_uvector<SizeType> row_metadata(num_rows, stream(), mr());
    rmm::device_uvector<BatchPartitionRange> batch_ranges(
      num_batches * batch_partition_capacity(num_partitions), stream(), mr());
    rmm::device_uvector<SizeType> batch_partition_counts(num_batches, stream(), mr());
    rmm::device_uvector<SizeType> partition_counts(num_partitions, stream(), mr());
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(
      partition_counts.data(), 0, num_partitions * sizeof(SizeType), stream().get()));
    SizeType* row_metadata_ptr            = row_metadata.data();
    BatchPartitionRange* batch_ranges_ptr = batch_ranges.data();
    SizeType* batch_partition_counts_ptr  = batch_partition_counts.data();
    SizeType* partition_counts_ptr        = partition_counts.data();
    void* arguments[]                     = {&layout.cols,
                                             &num_rows,
                                             &preload_rows,
                                             &num_partitions,
                                             &row_metadata_ptr,
                                             &batch_ranges_ptr,
                                             &batch_partition_counts_ptr,
                                             &partition_counts_ptr};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code->partition_kernel(),
                                     num_batches,
                                     1,
                                     1,
                                     hash_partition_block_size,
                                     1,
                                     1,
                                     0,
                                     stream().get(),
                                     arguments,
                                     nullptr));
    std::vector<SizeType> host_metadata(num_rows);
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_metadata.data(),
                                        row_metadata.data(),
                                        host_metadata.size() * sizeof(SizeType),
                                        cudaMemcpyDeviceToHost,
                                        stream().get()));
    stream().sync();
    std::vector<unsigned int> shared_occurrences(num_rows, 0);
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      EXPECT_EQ(unpack_partition(host_metadata[row_idx]), expected[row_idx]);
      SizeType const batch_start = row_idx / hash_partition_batch_rows * hash_partition_batch_rows;
      SizeType const shared_offset = unpack_shared_offset(host_metadata[row_idx]);
      ASSERT_LT(shared_offset, std::min(hash_partition_batch_rows, num_rows - batch_start));
      ++shared_occurrences[batch_start + shared_offset];
    }
    EXPECT_EQ(shared_occurrences, std::vector<unsigned int>(num_rows, 1));
    // A CPU stable sort independently checks the complete batch-local routing order.
    for (SizeType batch_start = 0; batch_start < num_rows;
         batch_start += hash_partition_batch_rows) {
      SizeType const batch_rows = std::min(hash_partition_batch_rows, num_rows - batch_start);
      std::vector<SizeType> sorted_rows(batch_rows);
      std::iota(sorted_rows.begin(), sorted_rows.end(), batch_start);
      std::stable_sort(sorted_rows.begin(), sorted_rows.end(), [&](SizeType left, SizeType right) {
        return expected[left] < expected[right];
      });
      for (SizeType shared_row = 0; shared_row < batch_rows; ++shared_row) {
        EXPECT_EQ(unpack_shared_offset(host_metadata[sorted_rows[shared_row]]), shared_row);
      }
    }
    std::vector<std::unique_ptr<Table>> partitions =
      materialize_partitions(*input,
                             std::move(row_metadata),
                             std::move(batch_ranges),
                             std::move(batch_partition_counts),
                             std::move(partition_counts),
                             stream(),
                             mr());
    RecordedPublicationState state{num_partitions};
    for (SizeType partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
      if (partitions[partition_idx] != nullptr) {
        state.chunks[partition_idx].push_back(std::move(partitions[partition_idx]));
      }
    }
    verify_rows(state, keys, expected);
  }
}

TEST_F(BufferedShuffleTest, EveryPartitionCountUsesBufferedCopiesAcrossBatchBoundaries)
{
  std::array<std::pair<SizeType, SizeType>, 30> const cases{std::pair<SizeType, SizeType>{0, 7},
                                                            {1, 2},
                                                            {31, 2},
                                                            {33, 2},
                                                            {255, 2},
                                                            {257, 2},
                                                            {1025, 2},
                                                            {1, 4099},
                                                            {31, 1},
                                                            {128, 2},
                                                            {1023, 7},
                                                            {33, 3},
                                                            {257, 8},
                                                            {1025, 16},
                                                            {1023, 31},
                                                            {1025, 32},
                                                            {1025, 33},
                                                            {1025, 63},
                                                            {1025, 64},
                                                            {1025, 127},
                                                            {1025, 128},
                                                            {1025, 129},
                                                            {1025, 254},
                                                            {1025, 255},
                                                            {1024, 256},
                                                            {1025, 1024},
                                                            {4097, 1025},
                                                            {4097, 4099},
                                                            {2053, 65536},
                                                            {131073, 2}};
  THPHostMemoryResource host_mr{std::size_t{2} << 20};
  for (bool const preload : {false, true}) {
    std::vector<std::unique_ptr<Column>> sample_columns;
    sample_columns.push_back(dbcompiler::test::make_int32_column({0}, stream()));
    sample_columns.push_back(dbcompiler::test::make_int32_column({0}, stream()));
    std::unique_ptr<Table> sample = dbcompiler::test::make_table(std::move(sample_columns));
    std::unique_ptr<HashPartitionCodeContainer> code =
      compile_hasher(*sample, preload ? std::vector<SizeType>{0} : std::vector<SizeType>{});
    for (bool const host_input : {false, true}) {
      for (auto const& [num_rows, num_partitions] : cases) {
        SCOPED_TRACE(::testing::Message() << "rows=" << num_rows << " partitions=" << num_partitions
                                          << " preload=" << preload << " host=" << host_input);
        std::vector<int32_t> keys(num_rows);
        std::vector<int32_t> row_ids(num_rows);
        for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
          keys[row_idx]    = row_idx % 10 < 9 ? 5 : static_cast<int32_t>(row_idx);
          row_ids[row_idx] = static_cast<int32_t>(row_idx);
        }
        std::vector<std::unique_ptr<Column>> columns;
        columns.push_back(dbcompiler::test::make_int32_column(keys, stream()));
        columns.push_back(dbcompiler::test::make_int32_column(row_ids, stream()));
        std::unique_ptr<Table> input = dbcompiler::test::make_table(std::move(columns));
        if (host_input) { input = input->copy(stream(), host_mr); }
        SizeType const preload_rows = 768;
        std::vector<SizeType> const expected =
          partitions_from_metadata(*code, *input, num_partitions, preload_rows);
        std::shared_ptr<RecordedPublicationState> state =
          shuffle(*code, std::move(input), num_partitions, preload_rows);
        verify_rows(*state, keys, expected);
      }
    }
  }
}

TEST_F(BufferedShuffleTest, CompressedNullableAndStringColumnsReuseTheSamePermutation)
{
  constexpr SizeType num_rows = 2053;
  std::vector<int32_t> keys(num_rows);
  std::vector<int32_t> row_ids(num_rows);
  std::vector<int32_t> narrow_values(num_rows);
  std::vector<int64_t> wide_values(num_rows);
  std::vector<int64_t> linear_values(num_rows);
  std::vector<int64_t> run_values(num_rows);
  std::vector<uint8_t> bool_values(num_rows);
  std::vector<SizeType> positions(num_rows);
  std::vector<int32_t> physical_values(19);
  std::vector<uint8_t> physical_validity(19);
  std::vector<std::string> labels(19);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    keys[row_idx]          = static_cast<int32_t>(row_idx % 65);
    row_ids[row_idx]       = static_cast<int32_t>(row_idx);
    narrow_values[row_idx] = static_cast<int32_t>(row_idx * 3) - 100;
    wide_values[row_idx]   = static_cast<int64_t>(row_idx % 71) - 1000;
    linear_values[row_idx] = 10000 - static_cast<int64_t>(row_idx) * 9;
    run_values[row_idx]    = static_cast<int64_t>(row_idx / 17) - 40;
    bool_values[row_idx]   = row_idx % 2;
    positions[row_idx]     = (row_idx * 7) % labels.size();
  }
  for (SizeType value_idx = 0; value_idx < labels.size(); ++value_idx) {
    physical_values[value_idx]   = static_cast<int32_t>(value_idx) - 20;
    physical_validity[value_idx] = value_idx % 3 != 0;
    labels[value_idx] = value_idx % 2 == 0 ? "s" + std::to_string(value_idx)
                                           : "long dictionary label " + std::to_string(value_idx);
  }
  std::array<std::pair<SizeType, SizeType>, 8> const cases{std::pair<SizeType, SizeType>{128, 2},
                                                           {128, 7},
                                                           {768, 2},
                                                           {768, 7},
                                                           {768, 33},
                                                           {768, 64},
                                                           {1536, 2},
                                                           {1536, 7}};
  for (auto const& [preload_rows, num_partitions] : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "preload=" << preload_rows << " partitions=" << num_partitions);
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_for_bitpack_int32_column(keys, stream(), mr()));
    columns.push_back(dbcompiler::test::make_int32_column(row_ids, stream()));
    columns.push_back(dbcompiler::test::make_for_bitpack_column(
      wide_values, DataType{DataType::INT64}, stream(), mr()));
    columns.push_back(dbcompiler::test::make_linear_int64_column(linear_values, stream(), mr()));
    columns.push_back(dbcompiler::test::make_rle_int64_column(run_values, stream(), mr()));
    columns.push_back(
      dbcompiler::test::make_delta_bitpack_int32_column(narrow_values, stream(), mr()));
    columns.push_back(dbcompiler::test::make_bool_column(bool_values, stream()));
    std::shared_ptr<PositionList> codes =
      dbcompiler::test::make_for_bitpack_pos_list(positions, stream(), mr());
    std::unique_ptr<Column> nullable = dbcompiler::test::make_int32_column_with_validity(
      physical_values, physical_validity, stream());
    nullable->reindex(codes);
    columns.push_back(std::move(nullable));
    columns.push_back(
      dbcompiler::test::make_int32_column_nullable_no_mask(narrow_values, stream()));
    std::unique_ptr<Column> strings = dbcompiler::test::make_string_column(labels, stream(), mr());
    strings->reindex(codes);
    columns.push_back(std::move(strings));
    std::unique_ptr<Table> input = dbcompiler::test::make_table(std::move(columns));
    std::unique_ptr<HashPartitionCodeContainer> code = compile_hasher(*input, {0});
    std::vector<SizeType> const expected =
      partitions_from_metadata(*code, *input, num_partitions, preload_rows);
    std::shared_ptr<RecordedPublicationState> state =
      shuffle(*code, std::move(input), num_partitions, preload_rows);
    verify_rows(*state, keys, expected);
    for (auto const& chunks : state->chunks) {
      if (chunks.empty()) { continue; }
      Table const& output = *chunks[0];
      std::vector<int32_t> const source_rows =
        dbcompiler::test::read_int32_column(output.column(1), output.num_rows(), stream());
      std::vector<int64_t> const wide =
        dbcompiler::test::read_int64_column(output.column(2), output.num_rows(), stream());
      std::vector<int64_t> const linear =
        dbcompiler::test::read_int64_column(output.column(3), output.num_rows(), stream());
      std::vector<int64_t> const runs =
        dbcompiler::test::read_int64_column(output.column(4), output.num_rows(), stream());
      std::vector<int32_t> const narrow =
        dbcompiler::test::read_int32_column(output.column(5), output.num_rows(), stream());
      std::vector<uint8_t> const booleans =
        dbcompiler::test::read_column<uint8_t>(output.column(6), output.num_rows(), stream());
      std::vector<int32_t> const nullable_values =
        dbcompiler::test::read_int32_column(output.column(7), output.num_rows(), stream());
      std::vector<uint8_t> const validity =
        dbcompiler::test::read_validity(output.column(7), output.num_rows(), stream());
      EXPECT_FALSE(output.column(8)->has_validity_mask());
      std::vector<int32_t> const all_valid =
        dbcompiler::test::read_int32_column(output.column(8), output.num_rows(), stream());
      std::vector<std::string> const strings =
        dbcompiler::test::read_strings(output.column(9), output.num_rows(), stream(), mr());
      for (SizeType output_row = 0; output_row < output.num_rows(); ++output_row) {
        SizeType const source_row = source_rows[output_row];
        ASSERT_LT(source_row, num_rows);
        EXPECT_EQ(wide[output_row], wide_values[source_row]);
        EXPECT_EQ(linear[output_row], linear_values[source_row]);
        EXPECT_EQ(runs[output_row], run_values[source_row]);
        EXPECT_EQ(narrow[output_row], narrow_values[source_row]);
        EXPECT_EQ(booleans[output_row], bool_values[source_row]);
        EXPECT_EQ(nullable_values[output_row], physical_values[positions[source_row]]);
        EXPECT_EQ(validity[output_row], physical_validity[positions[source_row]]);
        EXPECT_EQ(all_valid[output_row], narrow_values[source_row]);
        EXPECT_EQ(strings[output_row], labels[positions[source_row]]);
      }
    }
  }
}

TEST_F(BufferedShuffleTest, PositionedStringKeysKeepTheirPayloadRows)
{
  constexpr SizeType num_rows = 2053;
  std::vector<std::string> const labels{
    "", "short", "a long string key", "another long string key"};
  std::vector<SizeType> positions(num_rows);
  std::vector<int32_t> row_ids(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    positions[row_idx] = row_idx % labels.size();
    row_ids[row_idx]   = static_cast<int32_t>(row_idx);
  }
  std::unique_ptr<Column> keys = dbcompiler::test::make_string_column(labels, stream(), mr());
  keys->reindex(dbcompiler::test::make_for_bitpack_pos_list(positions, stream(), mr()));
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::move(keys));
  columns.push_back(dbcompiler::test::make_int32_column(row_ids, stream()));
  std::unique_ptr<Table> input = dbcompiler::test::make_table(std::move(columns));
  std::unique_ptr<HashPartitionCodeContainer> code = compile_hasher(*input);
  constexpr SizeType num_partitions                = 1025;
  constexpr SizeType preload_rows                  = 1024;
  std::vector<SizeType> const expected =
    partitions_from_metadata(*code, *input, num_partitions, preload_rows);
  std::shared_ptr<RecordedPublicationState> state =
    shuffle(*code, std::move(input), num_partitions, preload_rows);
  std::vector<unsigned int> occurrences(num_rows, 0);
  for (SizeType partition = 0; partition < num_partitions; ++partition) {
    if (state->chunks[partition].empty()) { continue; }
    Table const& output = *state->chunks[partition][0];
    EXPECT_TRUE(output.column(0)->owns_data());
    if (output.column(0)->varlen_size() > 0) { EXPECT_TRUE(output.column(0)->owns_varlen()); }
    EXPECT_EQ(output.column(0)->pos_list(), nullptr);
    std::vector<int32_t> const source_rows =
      dbcompiler::test::read_int32_column(output.column(1), output.num_rows(), stream());
    std::vector<std::string> const strings =
      dbcompiler::test::read_strings(output.column(0), output.num_rows(), stream(), mr());
    for (SizeType output_row = 0; output_row < output.num_rows(); ++output_row) {
      SizeType const source_row = source_rows[output_row];
      ASSERT_LT(source_row, num_rows);
      EXPECT_EQ(strings[output_row], labels[positions[source_row]]);
      EXPECT_EQ(expected[source_row], partition);
      ++occurrences[source_row];
    }
  }
  EXPECT_EQ(occurrences, std::vector<unsigned int>(num_rows, 1));
}

TEST_F(ShuffleTest, HashShufflePreservesRowsWithIndependentPartitionAndInstanceCounts)
{
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    SCOPED_TRACE(static_cast<int>(delivery));
    expect_hash_shuffle_preserves_rows(delivery);
  }
}

TEST_F(SingleGPUShuffleTest, HashShufflePreservesRowsWhenEveryInstanceSharesTheGPU)
{
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    SCOPED_TRACE(static_cast<int>(delivery));
    expect_hash_shuffle_preserves_rows(delivery);
  }
}

void ShuffleFixture::expect_hash_shuffle_preserves_rows(ExchangeDeliveryClass delivery)
{
  Catalog input = catalog();
  auto scan     = std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"});
  auto key      = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto shuffled = std::make_shared<ShuffleNode>(scan, HashPartitioner{{key}});
  GatherNode plan{shuffled};
  std::vector<Pipeline> pipelines = PlanLowering{input, layout_for(delivery)}.lower(plan);
  ASSERT_EQ(pipelines.size(), 3);
  EXPECT_EQ(pipelines[0].width, PipelineWidth::parallel);
  EXPECT_EQ(pipelines[1].width, PipelineWidth::parallel);
  EXPECT_EQ(pipelines[2].width, PipelineWidth::single);
  compile(pipelines, runtimes_);

  std::unique_ptr<Table> result = run(pipelines, input, 4, 7, delivery);
  std::vector<int> values       = read(*result);
  std::sort(values.begin(), values.end());
  std::vector<int> expected(12);
  std::iota(expected.begin(), expected.end(), 0);
  EXPECT_EQ(values, expected);
  EXPECT_TRUE(result->column(0)->owns_data());
  EXPECT_EQ(result->column(0)->pos_list(), nullptr);
}

TEST_F(ShuffleTest, SplitShuffleBorrowsAlignedRangesAcrossChunks)
{
  CUDADeviceGuard guard{runtimes_[0]->device()};
  auto state = std::make_shared<RecordedPublicationState>(4);
  SplitShuffleSinkOperator split{4, std::make_unique<RecordedPublication>(state)};
  std::unique_ptr<Table> output;
  int total_rows = 0;
  for (SizeType const chunk_rows : {17u, 35u}) {
    std::vector<int> values(chunk_rows);
    std::iota(values.begin(), values.end(), total_rows);
    split.execute(table(0, values), output, runtimes_[0]->stream(), runtimes_[0]->mr());
    total_rows += chunk_rows;
  }
  split.finalize(runtimes_[0]->stream(), runtimes_[0]->mr());
  runtimes_[0]->synchronize();
  EXPECT_TRUE(state->finished);

  std::array<SizeType, 4> const expected_counts{16, 17, 16, 3};
  int expected_value = 0;
  for (SizeType receiver = 0; receiver < expected_counts.size(); ++receiver) {
    SizeType receiver_rows = 0;
    for (std::unique_ptr<Table> const& chunk : state->chunks[receiver]) {
      receiver_rows += chunk->num_rows();
      EXPECT_EQ(reinterpret_cast<std::uintptr_t>(chunk->column(0)->data()) % 16, 0);
      EXPECT_FALSE(chunk->column(0)->owns_data());
      EXPECT_EQ(chunk->column(0)->pos_list(), nullptr);
      for (int const value : read(*chunk)) {
        EXPECT_EQ(value, expected_value++);
      }
    }
    EXPECT_EQ(receiver_rows, expected_counts[receiver]);
  }
  EXPECT_EQ(expected_value, total_rows);
}

TEST_F(ShuffleTest, SplitShuffleIdentifiedRangesIgnoreArrivalOrder)
{
  CUDADeviceGuard guard{runtimes_[0]->device()};
  for (bool const reverse_order : {false, true}) {
    SCOPED_TRACE(reverse_order);
    auto state = std::make_shared<RecordedPublicationState>(2);
    SplitShuffleSinkOperator split{2, std::make_unique<RecordedPublication>(state)};
    std::unique_ptr<Table> output;
    std::array<SizeType, 2> const chunk_order =
      reverse_order ? std::array<SizeType, 2>{1, 0} : std::array<SizeType, 2>{0, 1};
    for (SizeType const chunk_id : chunk_order) {
      SizeType const rows          = chunk_id == 0 ? 52 : 17;
      std::unique_ptr<Table> chunk = table(0, std::vector<int>(rows, chunk_id));
      chunk->source_row_range      = Table::SourceRowRange{chunk_id, 0};
      split.execute(std::move(chunk), output, runtimes_[0]->stream(), runtimes_[0]->mr());
    }
    split.finalize(runtimes_[0]->stream(), runtimes_[0]->mr());
    runtimes_[0]->synchronize();

    ASSERT_EQ(state->chunks[0].size(), 1);
    ASSERT_EQ(state->chunks[1].size(), 2);
    auto check_range = [&](SizeType receiver,
                           SizeType fragment_idx,
                           std::size_t chunk_id,
                           SizeType offset,
                           SizeType rows) {
      Table const& fragment = *state->chunks[receiver][fragment_idx];
      ASSERT_TRUE(fragment.source_row_range.has_value());
      EXPECT_EQ(fragment.source_row_range->chunk_id, chunk_id);
      EXPECT_EQ(fragment.source_row_range->offset, offset);
      EXPECT_EQ(fragment.num_rows(), rows);
    };
    check_range(0, 0, 0, 0, 48);
    check_range(1, 0, 0, 48, 4);
    check_range(1, 1, 1, 0, 17);
  }
}

TEST_F(ShuffleTest, SplitShuffleChainsSupportTmaConsumersAfterExchange)
{
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    SCOPED_TRACE(static_cast<int>(delivery));
    expect_split_chain_supports_tma_consumers(delivery);
  }
}

TEST_F(SingleGPUShuffleTest, SplitShuffleChainsSupportTmaConsumersAfterExchange)
{
  for (ExchangeDeliveryClass const delivery : delivery_classes) {
    SCOPED_TRACE(static_cast<int>(delivery));
    expect_split_chain_supports_tma_consumers(delivery);
  }
}

void ShuffleFixture::expect_split_chain_supports_tma_consumers(ExchangeDeliveryClass delivery)
{
  Catalog input;
  input.register_table("input", {{"value", DataType{DataType::INT32}}});
  SizeType total_rows = 0;
  int gpu             = 0;
  for (SizeType const chunk_rows : {2053u, 37u, 1031u}) {
    std::vector<int> values(chunk_rows);
    std::iota(values.begin(), values.end(), total_rows);
    input.append_partition("input", table(gpu, values));
    total_rows += chunk_rows;
    gpu = (gpu + 1) % num_gpus_;
  }
  auto scan   = std::make_shared<TableScanNode>("input", std::vector<std::string>{"value"});
  auto first  = std::make_shared<ShuffleNode>(scan, SplitPartitioner{});
  auto second = std::make_shared<ShuffleNode>(first, SplitPartitioner{});
  auto key    = std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT32});
  auto staged =
    std::make_shared<ShuffleNode>(second, HashPartitioner{{key}, TmaPreloadConfig{{0}, 128}});
  GatherNode plan{staged};
  std::vector<Pipeline> pipelines = PlanLowering{input, layout_for(delivery)}.lower(plan);
  compile(pipelines, runtimes_);
  std::vector<int> expected(total_rows);
  std::iota(expected.begin(), expected.end(), 0);
  std::unique_ptr<Table> result = run(pipelines, input, 2, 7, delivery);
  std::vector<int> values       = read(*result);
  std::sort(values.begin(), values.end());
  EXPECT_EQ(values, expected);
}

TEST_F(BufferedShuffleTest, SplitShuffleDecodesValueStreamsOncePerChunk)
{
  constexpr SizeType num_rows = 2053;
  std::vector<int32_t> narrow_values(num_rows);
  std::vector<int64_t> run_values(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    narrow_values[row_idx] = static_cast<int32_t>(row_idx * 3) - 100;
    run_values[row_idx]    = static_cast<int64_t>(row_idx / 17) - 40;
  }
  for (SizeType const num_receivers : {2u, 5u}) {
    for (bool const use_rle : {false, true}) {
      SCOPED_TRACE(num_receivers);
      SCOPED_TRACE(use_rle);
      std::size_t const decoded_bytes  = num_rows * (use_rle ? sizeof(int64_t) : sizeof(int32_t));
      SizeType full_decode_allocations = 0;
      rmm::device_async_resource_ref upstream = mr();
      rmm::mr::callback_memory_resource counted_resource{
        [&](std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
          // RMM may round allocations up for alignment, and delta decode adds tail padding.
          if (bytes >= decoded_bytes && bytes < decoded_bytes + 256) { ++full_decode_allocations; }
          return upstream.allocate(allocation_stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
        },
        [&](void* pointer, std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
          upstream.deallocate(allocation_stream, pointer, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
        }};
      auto state = std::make_shared<RecordedPublicationState>(num_receivers);
      SplitShuffleSinkOperator split{num_receivers, std::make_unique<RecordedPublication>(state)};
      std::vector<std::unique_ptr<Column>> columns;
      columns.push_back(
        use_rle ? dbcompiler::test::make_rle_int64_column(run_values, stream(), mr(), true)
                : dbcompiler::test::make_delta_bitpack_int32_column(narrow_values, stream(), mr()));
      std::unique_ptr<Table> output;
      split.execute(dbcompiler::test::make_table(std::move(columns)), output, stream(), mr());
      split.finalize(stream(), counted_resource);
      stream().sync();
      EXPECT_EQ(full_decode_allocations, 1);
      SizeType source_row = 0;
      for (auto const& chunks : state->chunks) {
        ASSERT_EQ(chunks.size(), 1);
        Column const* column = chunks[0]->column(0);
        EXPECT_TRUE(column->owns_data());
        EXPECT_TRUE(column->data_spec().is_plain());
        EXPECT_EQ(column->pos_list(), nullptr);
        if (use_rle) {
          for (int64_t const value :
               dbcompiler::test::read_int64_column(column, column->num_rows(), stream())) {
            EXPECT_EQ(value, run_values[source_row++]);
          }
        } else {
          for (int32_t const value :
               dbcompiler::test::read_int32_column(column, column->num_rows(), stream())) {
            EXPECT_EQ(value, narrow_values[source_row++]);
          }
        }
      }
      EXPECT_EQ(source_row, num_rows);
    }
  }
}

TEST_F(BufferedShuffleTest, SplitShuffleReadsRangesWithoutAllocatingRowIndices)
{
  constexpr SizeType num_rows = 2053;
  std::vector<int32_t> values(num_rows);
  std::iota(values.begin(), values.end(), -100);
  for (CodecKind const kind : {CodecKind::plain, CodecKind::for_bitpack, CodecKind::linear}) {
    SCOPED_TRACE(static_cast<int>(kind));
    std::size_t const column_bytes          = num_rows * sizeof(int32_t);
    SizeType column_sized_allocations       = 0;
    rmm::device_async_resource_ref upstream = mr();
    rmm::mr::callback_memory_resource counted_resource{
      [&](std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
        if (bytes >= column_bytes && bytes < column_bytes + 256) { ++column_sized_allocations; }
        return upstream.allocate(allocation_stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      },
      [&](void* pointer, std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
        upstream.deallocate(allocation_stream, pointer, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      }};
    auto state = std::make_shared<RecordedPublicationState>(1);
    SplitShuffleSinkOperator split{1, std::make_unique<RecordedPublication>(state)};
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(kind == CodecKind::plain
                        ? dbcompiler::test::make_int32_column(values, stream())
                      : kind == CodecKind::for_bitpack
                        ? dbcompiler::test::make_for_bitpack_int32_column(values, stream(), mr())
                        : dbcompiler::test::make_linear_int32_column(values, stream(), mr()));
    std::unique_ptr<Table> output;
    split.execute(dbcompiler::test::make_table(std::move(columns)), output, stream(), mr());
    split.finalize(stream(), counted_resource);
    stream().sync();
    EXPECT_EQ(column_sized_allocations, kind == CodecKind::plain ? 0 : 1);
    ASSERT_EQ(state->chunks[0].size(), 1);
    Column const* column = state->chunks[0][0]->column(0);
    EXPECT_EQ(column->owns_data(), kind != CodecKind::plain);
    EXPECT_EQ(column->pos_list(), nullptr);
    EXPECT_EQ(dbcompiler::test::read_int32_column(column, num_rows, stream()), values);
  }
}

TEST_F(BufferedShuffleTest, SplitShuffleBorrowsDenseValuesMasksAndStringsUntilConsumersFinish)
{
  constexpr SizeType num_rows  = 2053;
  constexpr SizeType receivers = 5;
  std::vector<int32_t> values(num_rows);
  std::vector<uint8_t> validity(num_rows);
  std::vector<std::string> labels(num_rows);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    values[row_idx]   = static_cast<int32_t>(row_idx) - 100;
    validity[row_idx] = row_idx % 7 != 0;
    labels[row_idx]   = row_idx % 3 == 0   ? ""
                        : row_idx % 3 == 1 ? "s"
                                           : "long borrowed split label " + std::to_string(row_idx);
  }
  std::unordered_set<void*> live_buffers;
  SizeType allocations                    = 0;
  rmm::device_async_resource_ref upstream = mr();
  rmm::mr::callback_memory_resource counted_resource{
    [&](std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
      void* allocation =
        upstream.allocate(allocation_stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      live_buffers.insert(allocation);
      ++allocations;
      return allocation;
    },
    [&](void* pointer, std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
      EXPECT_EQ(live_buffers.erase(pointer), 1);
      upstream.deallocate(allocation_stream, pointer, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
    }};
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(std::make_unique<Column>(
    DataType{DataType::INT32, true},
    num_rows,
    Buffer{std::make_unique<rmm::device_buffer>(
      values.data(), values.size() * sizeof(int32_t), stream(), counted_resource)},
    Buffer{std::make_unique<rmm::device_buffer>(
      validity.data(), validity.size(), stream(), counted_resource)}));
  std::unique_ptr<Column> strings =
    dbcompiler::test::make_string_column(labels, stream(), counted_resource);
  ColumnContents contents = strings->release();
  contents.type           = DataType{DataType::STRING, true};
  contents.validity       = Buffer{std::make_unique<rmm::device_buffer>(
    validity.data(), validity.size(), stream(), counted_resource)};
  columns.push_back(std::make_unique<Column>(std::move(contents)));
  std::unique_ptr<Table> input = dbcompiler::test::make_table(std::move(columns));
  std::array<void const*, 2> const source_values{input->column(0)->data(),
                                                 input->column(1)->data()};
  std::array<void const*, 2> const source_masks{input->column(0)->validity(),
                                                input->column(1)->validity()};
  void const* source_chars         = input->column(1)->varlen();
  std::size_t const source_buffers = live_buffers.size();
  stream().sync();
  allocations = 0;
  auto state  = std::make_shared<RecordedPublicationState>(receivers);
  auto split  = std::make_unique<SplitShuffleSinkOperator>(
    receivers, std::make_unique<RecordedPublication>(state));
  std::unique_ptr<Table> output;
  split->execute(std::move(input), output, stream(), counted_resource);
  split->finalize(stream(), counted_resource);
  EXPECT_EQ(allocations, 0);
  EXPECT_EQ(live_buffers.size(), source_buffers);
  SizeType start = 0;
  for (auto const& chunks : state->chunks) {
    ASSERT_EQ(chunks.size(), 1);
    Table const& chunk = *chunks[0];
    EXPECT_EQ(start % 16, 0);
    for (SizeType column_idx = 0; column_idx < 2; ++column_idx) {
      Column const& column    = *chunk.column(column_idx);
      std::size_t const width = column_idx == 0 ? sizeof(int32_t) : sizeof(uint64_t);
      EXPECT_EQ(column.data(),
                static_cast<std::byte const*>(source_values[column_idx]) +
                  static_cast<std::size_t>(start) * width);
      EXPECT_EQ(column.validity(), static_cast<std::byte const*>(source_masks[column_idx]) + start);
      EXPECT_FALSE(column.owns_data());
      EXPECT_FALSE(column.owns_validity());
      EXPECT_EQ(column.pos_list(), nullptr);
      EXPECT_EQ(dbcompiler::test::read_validity(&column, chunk.num_rows(), stream()),
                (std::vector<uint8_t>{validity.begin() + start,
                                      validity.begin() + start + chunk.num_rows()}));
    }
    EXPECT_EQ(chunk.column(1)->varlen(), source_chars);
    EXPECT_FALSE(chunk.column(1)->owns_varlen());
    EXPECT_EQ(
      dbcompiler::test::read_int32_column(chunk.column(0), chunk.num_rows(), stream()),
      (std::vector<int32_t>{values.begin() + start, values.begin() + start + chunk.num_rows()}));
    std::vector<std::string> const actual =
      dbcompiler::test::read_strings(chunk.column(1), chunk.num_rows(), stream(), mr());
    for (SizeType row_idx = 0; row_idx < chunk.num_rows(); ++row_idx) {
      if (validity[start + row_idx]) { EXPECT_EQ(actual[row_idx], labels[start + row_idx]); }
    }
    start += chunk.num_rows();
  }
  EXPECT_EQ(start, num_rows);
  state->chunks.clear();
  split.reset();
  stream().sync();
  EXPECT_TRUE(live_buffers.empty());
}

TEST_F(BufferedShuffleTest, PartitionSlicesPreserveRowsWithEncodedRleRunValues)
{
  constexpr SizeType physical_rows = 8197;
  constexpr SizeType num_rows      = 2053;
  std::vector<int64_t> values(physical_rows);
  std::vector<int32_t> keys(num_rows);
  std::vector<SizeType> positions(num_rows);
  for (SizeType row_idx = 0; row_idx < physical_rows; ++row_idx) {
    values[row_idx] = static_cast<int64_t>(row_idx / 17) - 40;
  }
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    keys[row_idx]      = static_cast<int32_t>(row_idx);
    positions[row_idx] = (row_idx * 7) % physical_rows;
  }
  for (CodecKind const codec :
       {CodecKind::for_bitpack, CodecKind::linear, CodecKind::delta_bitpack}) {
    SCOPED_TRACE(static_cast<int>(codec));
    std::unique_ptr<Column> column =
      dbcompiler::test::make_rle_int64_column(values, stream(), mr(), true);
    ColumnContents contents = column->release();
    SizeType const num_runs = contents.data.slot(rle_node_offset).metadata.rle.num_runs;
    int64_t const* run_values =
      static_cast<int64_t const*>(contents.data.slot(rle_run_values_offset).buffer.data());
    EncodedSequence encoded =
      codec == CodecKind::for_bitpack
        ? encode_for_bitpack<int64_t>(run_values, num_runs, stream(), mr())
      : codec == CodecKind::linear
        ? encode_linear<int64_t>(run_values, num_runs, stream(), mr())
        : encode_delta_bitpack<int64_t>(run_values, num_runs, stream(), mr());
    contents.data.replace_subtree(rle_run_values_offset, std::move(encoded));
    column = std::make_unique<Column>(std::move(contents));
    column->reindex(dbcompiler::test::make_for_bitpack_pos_list(positions, stream(), mr()));
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_int32_column(keys, stream()));
    columns.push_back(std::move(column));
    std::unique_ptr<Table> input = dbcompiler::test::make_table(std::move(columns));
    prepare_partition_input(*input, stream(), mr());
    Column const* prepared = input->column(1);
    EXPECT_TRUE(prepared->data_spec().is_plain());

    constexpr SizeType start         = 317;
    constexpr SizeType count         = 701;
    std::unique_ptr<Table> partition = make_split_partition(*input, start, count, stream(), mr());
    input.reset();
    stream().sync();
    EXPECT_EQ(dbcompiler::test::read_int32_column(partition->column(0), count, stream()),
              (std::vector<int32_t>{keys.begin() + start, keys.begin() + start + count}));
    std::vector<int64_t> expected;
    for (SizeType row_idx = start; row_idx < start + count; ++row_idx) {
      expected.push_back(values[positions[row_idx]]);
    }
    EXPECT_EQ(dbcompiler::test::read_int64_column(partition->column(1), count, stream()), expected);
    for (SizeType column_idx = 0; column_idx < partition->num_columns(); ++column_idx) {
      EXPECT_TRUE(partition->column(column_idx)->owns_data());
      EXPECT_TRUE(partition->column(column_idx)->data_spec().is_plain());
      EXPECT_EQ(partition->column(column_idx)->pos_list(), nullptr);
    }
  }
}

TEST_F(BufferedShuffleTest, SplitShuffleReleasesDecodedChunksBeforePreparingTheNext)
{
  constexpr SizeType chunk_rows    = 2053;
  constexpr SizeType num_chunks    = 2;
  constexpr SizeType num_receivers = 3;
  rmm::cuda_stream split_stream;
  std::unordered_set<void*> decoded_buffers;
  SizeType decode_allocations             = 0;
  std::size_t peak_decoded_buffers        = 0;
  rmm::device_async_resource_ref upstream = mr();
  rmm::mr::callback_memory_resource counted_resource{
    [&](std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
      void* allocation =
        upstream.allocate(allocation_stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      std::size_t const decoded_bytes = chunk_rows * sizeof(int32_t);
      if (bytes >= decoded_bytes && bytes < decoded_bytes + 256) {
        decoded_buffers.insert(allocation);
        ++decode_allocations;
        peak_decoded_buffers = std::max(peak_decoded_buffers, decoded_buffers.size());
      }
      return allocation;
    },
    [&](void* pointer, std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
      if (decoded_buffers.erase(pointer) != 0) {
        EXPECT_EQ(allocation_stream, cuda::stream_ref{split_stream});
      }
      upstream.deallocate(allocation_stream, pointer, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
    }};
  auto state = std::make_shared<RecordedPublicationState>(num_receivers);
  SplitShuffleSinkOperator split{num_receivers, std::make_unique<RecordedPublication>(state)};
  std::unique_ptr<Table> output;
  split.execute(dbcompiler::test::make_table({}), output, stream(), mr());
  std::vector<int32_t> expected_values;
  std::vector<uint8_t> expected_validity;
  std::vector<std::string> expected_labels;
  for (SizeType chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    std::vector<int32_t> values(chunk_rows);
    std::vector<uint8_t> validity(chunk_rows);
    std::vector<std::string> labels(chunk_rows);
    for (SizeType row_idx = 0; row_idx < chunk_rows; ++row_idx) {
      SizeType const global_row = chunk_idx * chunk_rows + row_idx;
      values[row_idx]           = static_cast<int32_t>(global_row * 3) - 100;
      validity[row_idx]         = global_row % 3 != 0;
      labels[row_idx]           = "long split shuffle label " + std::to_string(global_row);
    }
    expected_values.insert(expected_values.end(), values.begin(), values.end());
    expected_validity.insert(expected_validity.end(), validity.begin(), validity.end());
    expected_labels.insert(expected_labels.end(), labels.begin(), labels.end());
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_delta_bitpack_int32_column(values, stream(), mr()));
    columns.push_back(
      dbcompiler::test::make_int32_column_with_validity(values, validity, stream()));
    columns.push_back(dbcompiler::test::make_string_column(labels, stream(), mr()));
    split.execute(dbcompiler::test::make_table(std::move(columns)), output, stream(), mr());
    split.execute(dbcompiler::test::make_table({}), output, stream(), mr());
  }
  split.finalize(cuda::stream_ref{split_stream}, counted_resource);
  split_stream.synchronize();
  EXPECT_TRUE(state->finished);
  EXPECT_EQ(decode_allocations, num_chunks);
  EXPECT_EQ(peak_decoded_buffers, 1);
  EXPECT_TRUE(decoded_buffers.empty());
  SizeType source_row = 0;
  for (auto const& chunks : state->chunks) {
    for (std::unique_ptr<Table> const& chunk : chunks) {
      std::vector<int32_t> const values = dbcompiler::test::read_int32_column(
        chunk->column(0), chunk->num_rows(), cuda::stream_ref{split_stream});
      std::vector<int32_t> const nullable_values = dbcompiler::test::read_int32_column(
        chunk->column(1), chunk->num_rows(), cuda::stream_ref{split_stream});
      std::vector<uint8_t> const validity = dbcompiler::test::read_validity(
        chunk->column(1), chunk->num_rows(), cuda::stream_ref{split_stream});
      std::vector<std::string> const labels = dbcompiler::test::read_strings(
        chunk->column(2), chunk->num_rows(), cuda::stream_ref{split_stream}, mr());
      for (SizeType row_idx = 0; row_idx < chunk->num_rows(); ++row_idx) {
        EXPECT_EQ(values[row_idx], expected_values[source_row]);
        EXPECT_EQ(nullable_values[row_idx], expected_values[source_row]);
        EXPECT_EQ(validity[row_idx], expected_validity[source_row]);
        EXPECT_EQ(labels[row_idx], expected_labels[source_row]);
        ++source_row;
      }
    }
  }
  EXPECT_EQ(source_row, num_chunks * chunk_rows);
}

TEST_F(BufferedShuffleTest, SplitShuffleReadsNullableStringsThroughDenseAndEncodedRanges)
{
  constexpr SizeType num_rows  = 2053;
  constexpr SizeType receivers = 5;
  for (CodecKind const kind :
       {CodecKind::plain, CodecKind::for_bitpack, CodecKind::linear, CodecKind::delta_bitpack}) {
    SCOPED_TRACE(static_cast<int>(kind));
    bool const positioned        = kind != CodecKind::plain;
    SizeType const physical_rows = positioned ? 19 : num_rows;
    std::vector<int32_t> values(physical_rows);
    std::vector<uint8_t> validity(physical_rows);
    std::vector<std::string> labels(physical_rows);
    std::vector<SizeType> positions(num_rows);
    for (SizeType row_idx = 0; row_idx < physical_rows; ++row_idx) {
      values[row_idx]   = static_cast<int32_t>(row_idx) - 100;
      validity[row_idx] = row_idx % 7 != 0;
      labels[row_idx] = row_idx % 3 == 0   ? ""
                        : row_idx % 3 == 1 ? "s" + std::to_string(row_idx)
                                           : "long nullable split label " + std::to_string(row_idx);
    }
    for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
      positions[row_idx] = positioned ? (row_idx * 7) % physical_rows : row_idx;
    }
    std::shared_ptr<PositionList> indices;
    if (positioned) {
      std::vector<int32_t> const signed_positions(positions.begin(), positions.end());
      auto device_positions = dbcompiler::test::copy_host_to_device(signed_positions, stream());
      EncodedSequence encoded =
        kind == CodecKind::for_bitpack
          ? encode_for_bitpack<int32_t>(
              static_cast<int32_t const*>(device_positions->data()), num_rows, stream(), mr())
        : kind == CodecKind::linear
          ? encode_linear<int32_t>(
              static_cast<int32_t const*>(device_positions->data()), num_rows, stream(), mr())
          : encode_delta_bitpack<SizeType>(
              static_cast<SizeType const*>(device_positions->data()), num_rows, stream(), mr());
      indices = PositionList::from_encoded(std::move(encoded), num_rows);
    }
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(
      dbcompiler::test::make_int32_column_with_validity(values, validity, stream()));
    std::unique_ptr<Column> strings = dbcompiler::test::make_string_column(labels, stream(), mr());
    ColumnContents contents         = strings->release();
    contents.type                   = DataType{DataType::STRING, true};
    contents.validity = Buffer{dbcompiler::test::copy_host_to_device(validity, stream())};
    columns.push_back(std::make_unique<Column>(std::move(contents)));
    if (positioned) {
      for (std::unique_ptr<Column>& column : columns) {
        column->reindex(indices);
      }
    }
    auto state = std::make_shared<RecordedPublicationState>(receivers);
    SplitShuffleSinkOperator split{receivers, std::make_unique<RecordedPublication>(state)};
    std::unique_ptr<Table> output;
    split.execute(dbcompiler::test::make_table(std::move(columns)), output, stream(), mr());
    split.finalize(stream(), mr());
    stream().sync();
    if (positioned) { EXPECT_EQ(indices->spec().kind(), kind); }
    SizeType source_row = 0;
    for (auto const& chunks : state->chunks) {
      ASSERT_EQ(chunks.size(), 1);
      Table const& chunk = *chunks[0];
      std::vector<int32_t> const actual_values =
        dbcompiler::test::read_int32_column(chunk.column(0), chunk.num_rows(), stream());
      std::vector<std::string> const actual_labels =
        dbcompiler::test::read_strings(chunk.column(1), chunk.num_rows(), stream(), mr());
      std::vector<uint8_t> const actual_validity =
        dbcompiler::test::read_validity(chunk.column(1), chunk.num_rows(), stream());
      EXPECT_EQ(chunk.column(1)->owns_varlen(), positioned);
      EXPECT_EQ(dbcompiler::test::read_validity(chunk.column(0), chunk.num_rows(), stream()),
                actual_validity);
      for (SizeType row_idx = 0; row_idx < chunk.num_rows(); ++row_idx) {
        SizeType const physical_row = positions[source_row++];
        EXPECT_EQ(actual_values[row_idx], values[physical_row]);
        EXPECT_EQ(actual_validity[row_idx], validity[physical_row]);
        if (validity[physical_row]) { EXPECT_EQ(actual_labels[row_idx], labels[physical_row]); }
      }
    }
    EXPECT_EQ(source_row, num_rows);
  }
}

TEST_F(BufferedShuffleTest, SplitShuffleReusesSharedDecodedPositionLists)
{
  constexpr SizeType num_rows = 2053;
  std::vector<SizeType> positions(num_rows);
  std::vector<int32_t> dictionary(19);
  std::vector<uint8_t> validity(19);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    positions[row_idx] = (row_idx * 7) % dictionary.size();
  }
  for (SizeType value_idx = 0; value_idx < dictionary.size(); ++value_idx) {
    dictionary[value_idx] = static_cast<int32_t>(value_idx) - 20;
    validity[value_idx]   = value_idx % 3 != 0;
  }
  for (CodecKind const kind :
       {CodecKind::delta_bitpack, CodecKind::linear, CodecKind::for_bitpack}) {
    SCOPED_TRACE(static_cast<int>(kind));
    std::vector<int32_t> const signed_positions(positions.begin(), positions.end());
    auto device_positions = dbcompiler::test::copy_host_to_device(signed_positions, stream());
    EncodedSequence encoded =
      kind == CodecKind::delta_bitpack
        ? encode_delta_bitpack<SizeType>(
            static_cast<SizeType const*>(device_positions->data()), num_rows, stream(), mr())
      : kind == CodecKind::linear
        ? encode_linear<int32_t>(
            static_cast<int32_t const*>(device_positions->data()), num_rows, stream(), mr())
        : encode_for_bitpack<int32_t>(
            static_cast<int32_t const*>(device_positions->data()), num_rows, stream(), mr());
    std::shared_ptr<PositionList> original =
      PositionList::from_encoded(std::move(encoded), num_rows);
    void const* original_data               = original->raw_data();
    SizeType full_decode_allocations        = 0;
    rmm::device_async_resource_ref upstream = mr();
    rmm::mr::callback_memory_resource counted_resource{
      [&](std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
        std::size_t const decoded_bytes = num_rows * sizeof(SizeType);
        if (bytes >= decoded_bytes && bytes < decoded_bytes + 256) { ++full_decode_allocations; }
        return upstream.allocate(allocation_stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      },
      [&](void* pointer, std::size_t bytes, cuda::stream_ref allocation_stream, void*) {
        upstream.deallocate(allocation_stream, pointer, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      }};
    constexpr SizeType num_receivers = 5;
    auto state                       = std::make_shared<RecordedPublicationState>(num_receivers);
    SplitShuffleSinkOperator split{num_receivers, std::make_unique<RecordedPublication>(state)};
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(dbcompiler::test::make_int32_column(dictionary, stream()));
    columns.push_back(
      dbcompiler::test::make_int32_column_with_validity(dictionary, validity, stream()));
    columns[0]->reindex(original);
    columns[1]->reindex(original->view());
    std::unique_ptr<Table> output;
    split.execute(dbcompiler::test::make_table(std::move(columns)), output, stream(), mr());
    split.finalize(stream(), counted_resource);
    stream().sync();
    EXPECT_EQ(full_decode_allocations, kind == CodecKind::delta_bitpack ? 1 : 0);
    EXPECT_EQ(original->spec().kind(), kind);
    EXPECT_EQ(original->raw_data(), original_data);
    SizeType source_row = 0;
    for (auto const& chunks : state->chunks) {
      ASSERT_EQ(chunks.size(), 1);
      Table const& chunk = *chunks[0];
      std::vector<uint8_t> const selected_validity =
        dbcompiler::test::read_validity(chunk.column(1), chunk.num_rows(), stream());
      for (SizeType column_idx = 0; column_idx < chunk.num_columns(); ++column_idx) {
        Column const* column = chunk.column(column_idx);
        EXPECT_TRUE(column->owns_data());
        EXPECT_EQ(column->pos_list(), nullptr);
        std::vector<int32_t> const values =
          dbcompiler::test::read_int32_column(column, chunk.num_rows(), stream());
        for (SizeType row_idx = 0; row_idx < chunk.num_rows(); ++row_idx) {
          SizeType const physical_row = positions[source_row + row_idx];
          ASSERT_EQ(values[row_idx], dictionary[physical_row]);
          ASSERT_EQ(selected_validity[row_idx], validity[physical_row]);
        }
      }
      source_row += chunk.num_rows();
    }
    EXPECT_EQ(source_row, num_rows);
  }
}

TEST_F(BufferedShuffleTest, PartitionersPreparePositionedRleWithoutChangingSharedIndices)
{
  constexpr SizeType num_rows      = 2053;
  constexpr SizeType num_receivers = 5;
  for (bool const use_hash : {false, true}) {
    SCOPED_TRACE(use_hash);
    for (SizeType const physical_rows : {19u, 8197u}) {
      SCOPED_TRACE(physical_rows);
      std::vector<int64_t> run_values(physical_rows);
      std::vector<int32_t> key_values(physical_rows);
      std::vector<SizeType> positions(num_rows);
      for (SizeType row_idx = 0; row_idx < physical_rows; ++row_idx) {
        run_values[row_idx] = static_cast<int64_t>(row_idx / 17) - 40;
        key_values[row_idx] = static_cast<int32_t>(row_idx) - 100;
      }
      for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
        positions[row_idx] = (row_idx * 7) % physical_rows;
      }
      std::shared_ptr<PositionList> original =
        dbcompiler::test::make_for_bitpack_pos_list(positions, stream(), mr());
      void const* original_data = original->raw_data();
      std::vector<std::unique_ptr<Column>> columns;
      columns.push_back(dbcompiler::test::make_int32_column(key_values, stream()));
      columns.push_back(dbcompiler::test::make_rle_int64_column(run_values, stream(), mr(), true));
      ColumnContents contents = columns[1]->release();
      SizeType const num_runs = contents.data.slot(rle_node_offset).metadata.rle.num_runs;
      contents.data.replace_subtree(
        rle_run_values_offset,
        encode_for_bitpack<int64_t>(
          static_cast<int64_t const*>(contents.data.slot(rle_run_values_offset).buffer.data()),
          num_runs,
          stream(),
          mr()));
      columns[1] = std::make_unique<Column>(std::move(contents));
      for (std::unique_ptr<Column>& column : columns) {
        column->reindex(original);
      }
      std::unique_ptr<Table> input = dbcompiler::test::make_table(std::move(columns));
      std::shared_ptr<RecordedPublicationState> state;
      if (use_hash) {
        std::unique_ptr<HashPartitionCodeContainer> code = compile_hasher(*input);
        state = shuffle(*code, std::move(input), num_receivers, 128);
      } else {
        state = std::make_shared<RecordedPublicationState>(num_receivers);
        SplitShuffleSinkOperator split{num_receivers, std::make_unique<RecordedPublication>(state)};
        std::unique_ptr<Table> output;
        split.execute(std::move(input), output, stream(), mr());
        split.finalize(stream(), mr());
      }
      stream().sync();
      EXPECT_EQ(original->spec().kind(), CodecKind::for_bitpack);
      EXPECT_EQ(original->raw_data(), original_data);
      std::vector<std::pair<int32_t, int64_t>> expected;
      for (SizeType const physical_row : positions) {
        expected.emplace_back(key_values[physical_row], run_values[physical_row]);
      }
      std::vector<std::pair<int32_t, int64_t>> actual;
      for (auto const& chunks : state->chunks) {
        ASSERT_LE(chunks.size(), 1);
        if (chunks.empty()) { continue; }
        Table const& chunk = *chunks[0];
        std::vector<int64_t> const runs =
          dbcompiler::test::read_int64_column(chunk.column(1), chunk.num_rows(), stream());
        std::vector<int32_t> const keys =
          dbcompiler::test::read_int32_column(chunk.column(0), chunk.num_rows(), stream());
        for (SizeType row_idx = 0; row_idx < chunk.num_rows(); ++row_idx) {
          actual.emplace_back(keys[row_idx], runs[row_idx]);
        }
      }
      std::sort(expected.begin(), expected.end());
      std::sort(actual.begin(), actual.end());
      EXPECT_EQ(actual, expected);
    }
  }
}

}  // namespace
