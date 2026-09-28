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

#include "../src/runtime/plan_lowering.hpp"
#include "test_utils.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/result_emitter.hpp>
#include <dbcompiler/operator/reusable_materialize.hpp>
#include <dbcompiler/plan/materialize.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/device_memory_resource.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace dbcompiler {
namespace {

using dbcompiler::test::make_delta_bitpack_int32_column;
using dbcompiler::test::make_dict_delta_bitpack_int32_column;
using dbcompiler::test::make_dict_for_bitpack_int32_column;
using dbcompiler::test::make_for_bitpack_int32_column;
using dbcompiler::test::make_int32_column;
using dbcompiler::test::make_linear_int64_column;
using dbcompiler::test::make_string_column;
using dbcompiler::test::read_int32_column;
using dbcompiler::test::read_int64_column;
using dbcompiler::test::read_strings;
using dbcompiler::test::read_validity;
using dbcompiler::test::single_col_table;

// Provides a second device memory resource (a distinct async pool) so tests can move a column
// between resources and observe per-buffer residency change. A fresh pool object compares unequal
// to the current device resource, which is what `Column::relocate`'s per-buffer skip keys off of.
class MaterializeOperatorTest : public dbcompiler::test::TestWithRmm {
 protected:
  CappedCudaAsyncMemoryResource pool_{1u << 20};

  rmm::device_async_resource_ref pool_ref() { return pool_; }
};

// Inspect the streaming output before the terminal sort can make its own device copy. This
// catches a fetch being removed during lowering just because the input already has a plain layout.
TEST_F(MaterializeOperatorTest, MaterializeNodeFetchesOnlySelectedColumnBuffers)
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  auto const home = MachineTopology::discover().host_node(GPUDeviceId{device});
  ASSERT_TRUE(home.has_value());
  THPHostMemoryResource host_mr{*home, std::size_t{2} << 20, true};
  std::vector<std::string> const comments{
    "", "short", "special requests", "requests before special", "ordinary longer comment"};

  for (bool const host_input : {false, true}) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column({0, 1, 2, 3, 4}, stream()));
    columns.push_back(make_string_column(comments, stream(), mr()));
    std::unique_ptr<Table> partition = dbcompiler::test::make_table(std::move(columns));
    if (host_input) { partition = partition->copy(stream(), host_mr); }
    stream().synchronize();
    Table const* const source = partition.get();
    Catalog catalog;
    catalog.register_table(
      "comments", {{"key", DataType{DataType::INT32}}, {"comment", DataType{DataType::STRING}}});
    catalog.append_partition("comments", std::move(partition));

    for (bool const fetch_comment : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "host_input=" << host_input << " fetch_comment=" << fetch_comment);
      auto scan =
        std::make_shared<TableScanNode>("comments", std::vector<std::string>{"key", "comment"});
      auto materialized = std::make_shared<MaterializeNode>(
        scan,
        fetch_comment ? std::vector<SizeType>{} : std::vector<SizeType>{1},
        fetch_comment ? std::vector<SizeType>{1} : std::vector<SizeType>{});
      SortNode const plan{materialized, {{0}}};
      std::vector<Pipeline> pipelines = PlanLowering{catalog}.lower(plan);
      ASSERT_EQ(pipelines.size(), 1u);
      RunContext const context{&catalog, std::nullopt, {}, stream(), mr(), nullptr, nullptr};

      for (int run_idx = 0; run_idx < 2; ++run_idx) {
        std::unique_ptr<Table> output;
        for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipelines[0].operators) {
          if (blueprint->is_pipeline_sink()) { break; }
          std::unique_ptr<Operator> op = blueprint->make_operator(context);
          std::unique_ptr<Table> input = std::move(output);
          ASSERT_EQ(op->execute(std::move(input), output, stream(), mr()), OperatorState::finished);
        }
        stream().synchronize();
        ASSERT_NE(output, nullptr);
        EXPECT_EQ(output->column(0)->data(), source->column(0)->data());
        Column const* const comment = output->column(1);
        bool const fetched          = host_input && fetch_comment;
        EXPECT_EQ(comment->data() != source->column(1)->data(), fetched);
        EXPECT_EQ(comment->varlen() != source->column(1)->varlen(), fetched);
        cudaMemoryType const expected_type =
          host_input && !fetch_comment ? cudaMemoryTypeHost : cudaMemoryTypeDevice;
        for (void const* buffer : {comment->data(), comment->varlen()}) {
          cudaPointerAttributes attributes{};
          DBCOMPILER_CUDA_TRY(cudaPointerGetAttributes(&attributes, buffer));
          EXPECT_EQ(attributes.type, expected_type);
        }
        EXPECT_EQ(read_strings(comment, output->num_rows(), stream(), mr()), comments);
      }
    }
  }
}

TEST_F(MaterializeOperatorTest, MaterializeNodeRelocatesAndResolvesIndependentSelections)
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  auto const home = MachineTopology::discover().host_node(GPUDeviceId{device});
  ASSERT_TRUE(home.has_value());
  THPHostMemoryResource host_mr{*home, std::size_t{2} << 20, true};
  std::vector<int32_t> const values{100, 120, 130, 140};
  std::vector<std::string> const comments{"short", "long comment", "another comment", ""};
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column({0, 1, 2, 3}, stream()));
  columns.push_back(make_for_bitpack_int32_column(values, stream(), mr()));
  columns.push_back(make_string_column(comments, stream(), mr()));
  std::unique_ptr<Table> partition = dbcompiler::test::make_table(std::move(columns));
  partition                        = partition->copy(stream(), host_mr);
  stream().synchronize();
  Table const* const source = partition.get();
  Catalog catalog;
  catalog.register_table(
    "records",
    {{"key", DataType{DataType::INT32}},
     {"value", DataType{DataType::INT32}, {for_bitpack_spec(), false, plain_spec()}},
     {"comment", DataType{DataType::STRING}}});
  catalog.append_partition("records", std::move(partition));

  struct Selection {
    std::vector<SizeType> materialize_columns;
    std::vector<SizeType> relocate_columns;
  };
  std::vector<Selection> const selections{{{}, {1}}, {{1}, {}}, {{1}, {2}}, {{1}, {1, 2}}};
  for (Selection const& selection : selections) {
    SCOPED_TRACE(::testing::Message()
                 << "materialize=" << ::testing::PrintToString(selection.materialize_columns)
                 << " relocate=" << ::testing::PrintToString(selection.relocate_columns));
    auto scan = std::make_shared<TableScanNode>(
      "records", std::vector<std::string>{"key", "value", "comment"});
    auto materialized = std::make_shared<MaterializeNode>(
      scan, selection.materialize_columns, selection.relocate_columns);
    SortNode const plan{materialized, {{0}}};
    std::vector<Pipeline> pipelines = PlanLowering{catalog}.lower(plan);
    ASSERT_EQ(pipelines.size(), 1u);
    RunContext const context{&catalog, std::nullopt, {}, stream(), mr(), nullptr, nullptr};

    // Stop at the explicit node so the sort's own decoding cannot hide a fetch-only regression.
    std::unique_ptr<Table> output;
    bool reached_materialize = false;
    for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipelines[0].operators) {
      if (blueprint->is_pipeline_sink()) { break; }
      std::unique_ptr<Operator> op = blueprint->make_operator(context);
      std::unique_ptr<Table> input = std::move(output);
      ASSERT_EQ(op->execute(std::move(input), output, stream(), mr()), OperatorState::finished);
      if (dynamic_cast<MaterializeOperator*>(op.get()) != nullptr) {
        reached_materialize = true;
        break;
      }
    }
    stream().synchronize();
    ASSERT_TRUE(reached_materialize);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->column(0)->data(), source->column(0)->data());
    Column* const value = output->column(1);
    EXPECT_TRUE(value->data_memory_resource() == mr());
    EXPECT_EQ(value->data_spec().kind(),
              selection.materialize_columns.empty() ? CodecKind::for_bitpack : CodecKind::plain);
    EXPECT_EQ(source->column(1)->data_spec().kind(), CodecKind::for_bitpack);

    bool const fetch_comment =
      std::find(selection.relocate_columns.begin(), selection.relocate_columns.end(), 2u) !=
      selection.relocate_columns.end();
    Column const* const comment = output->column(2);
    EXPECT_EQ(comment->data() != source->column(2)->data(), fetch_comment);
    EXPECT_EQ(comment->varlen() != source->column(2)->varlen(), fetch_comment);
    EXPECT_EQ(comment->data_memory_resource() == mr(), fetch_comment);
    EXPECT_EQ(comment->varlen_memory_resource() == mr(), fetch_comment);
    EXPECT_EQ(read_strings(comment, output->num_rows(), stream(), mr()), comments);

    value->materialize(stream(), mr(), MaterializationTarget{AccessClass::plain, RowLayout::dense});
    EXPECT_EQ(read_int32_column(value, output->num_rows(), stream()), values);
  }
}

// Forwards to an upstream resource and records the stream of every deallocation routed through
// it, so tests can observe which stream `relocate` releases replaced storage on.
class DeallocationRecordingResource final : public rmm::mr::device_memory_resource {
 public:
  explicit DeallocationRecordingResource(rmm::mr::device_memory_resource* upstream)
    : upstream_{upstream}
  {
  }

  [[nodiscard]] std::vector<cudaStream_t> const& deallocation_streams() const
  { return deallocation_streams_; }

 private:
  void* do_allocate(std::size_t bytes, rmm::cuda_stream_view stream) override
  { return upstream_->allocate(stream, bytes); }

  void do_deallocate(void* ptr, std::size_t bytes, rmm::cuda_stream_view stream) noexcept override
  {
    deallocation_streams_.push_back(stream.value());
    upstream_->deallocate(stream, ptr, bytes);
  }

  [[nodiscard]] bool do_is_equal(
    rmm::mr::device_memory_resource const& other) const noexcept override
  { return this == &other; }

  rmm::mr::device_memory_resource* upstream_;
  std::vector<cudaStream_t> deallocation_streams_;
};

// `relocate` copies the data buffer into the target resource, preserving the logical values, and
// `data_memory_resource()` then reports the target.
TEST_F(MaterializeOperatorTest, RelocatePreservesValuesAndReportsTargetResource)
{
  std::vector<int32_t> const values = {3, 1, 4, 1, 5, 9, 2, 6};
  std::unique_ptr<Column> column    = make_int32_column(values, stream());
  EXPECT_FALSE(column->data_memory_resource() == pool_ref());

  column->relocate(stream(), pool_ref(), all_buffers);
  stream().synchronize();

  EXPECT_TRUE(column->data_memory_resource() == pool_ref());
  EXPECT_EQ(read_int32_column(column.get(), static_cast<SizeType>(values.size()), stream()),
            values);
}

// A compressed data blob is carried through `relocate` byte-for-byte: the encoding and size survive
// and the buffer lands on the target resource.
TEST_F(MaterializeOperatorTest, RelocateCarriesCompressedDataBufferThrough)
{
  std::vector<int32_t> const values = {100, 100, 250, 300, 100, 250};
  std::unique_ptr<Column> column    = make_for_bitpack_int32_column(values, stream(), mr());
  ASSERT_EQ(column->data_spec().kind(), CodecKind::for_bitpack);
  std::size_t const blob_size = column->data_size();

  column->relocate(stream(), pool_ref(), all_buffers);
  stream().synchronize();

  EXPECT_TRUE(column->data_memory_resource() == pool_ref());
  EXPECT_EQ(column->data_spec().kind(), CodecKind::for_bitpack);
  EXPECT_EQ(column->data_size(), blob_size);
}

// `relocate` copies only the buffers that reside outside the target resource: with the data buffer
// already in the pool and a freshly attached position list elsewhere, relocation moves the position
// list but leaves the data buffer untouched (same pointer).
TEST_F(MaterializeOperatorTest, RelocateCopiesOnlyOffResourceBuffers)
{
  std::unique_ptr<Column> column = make_int32_column({1, 2, 3, 4}, stream());
  column->relocate(stream(), pool_ref(), all_buffers);
  stream().synchronize();
  void const* const data_before = column->data();

  column->reindex(dbcompiler::test::make_pos_list({3u, 2u, 1u, 0u}, stream(), mr()));
  EXPECT_FALSE(column->pos_list()->memory_resource() == pool_ref());

  column->relocate(stream(), pool_ref(), all_buffers);
  stream().synchronize();

  EXPECT_TRUE(column->pos_list()->memory_resource() == pool_ref());
  EXPECT_EQ(column->data(), data_before);
  EXPECT_EQ(read_int32_column(column.get(), 4u, stream()), (std::vector<int32_t>{1, 2, 3, 4}));
}

// A `dictionary_buffers` relocation moves the data buffer onto the target resource and leaves the
// position list untouched (same object, same storage).
TEST_F(MaterializeOperatorTest, RelocateDictionaryBuffersLeavesPositionListInPlace)
{
  std::vector<int32_t> const dictionary = {10, 20, 30, 40};
  std::vector<SizeType> const codes     = {0u, 2u, 1u, 3u, 2u, 0u};

  std::unique_ptr<Column> column =
    make_dict_for_bitpack_int32_column(dictionary, codes, stream(), mr());
  std::shared_ptr<PositionList> const pos_list_before = column->pos_list();
  void const* const codes_before                      = pos_list_before->raw_data();

  column->relocate(stream(), pool_ref(), dictionary_buffers);
  stream().synchronize();

  EXPECT_TRUE(column->data_memory_resource() == pool_ref());
  EXPECT_EQ(column->pos_list(), pos_list_before);
  EXPECT_EQ(column->pos_list()->raw_data(), codes_before);
  EXPECT_FALSE(column->pos_list()->memory_resource() == pool_ref());
}

// The relocation copy reads the replaced storage asynchronously on the copy stream, so `relocate`
// must release that storage on the copy stream (ordered after the copy), not on the storage's
// allocation stream, where the deallocation could race with the still-pending copy.
TEST_F(MaterializeOperatorTest, RelocateReleasesReplacedStorageOnCopyStream)
{
  DeallocationRecordingResource recording_mr{&pool_};
  rmm::cuda_stream allocation_stream;

  std::vector<int32_t> const values = {3, 1, 4, 1, 5, 9, 2, 6};
  auto storage                      = std::make_unique<rmm::device_buffer>(
    values.data(), values.size() * sizeof(int32_t), allocation_stream.view(), recording_mr);
  std::unique_ptr<Column> column = std::make_unique<Column>(
    DataType{DataType::INT32}, static_cast<SizeType>(values.size()), Buffer{std::move(storage)});
  allocation_stream.synchronize();

  column->relocate(stream(), pool_ref(), all_buffers);
  stream().synchronize();

  ASSERT_EQ(recording_mr.deallocation_streams().size(), 1u);
  EXPECT_EQ(recording_mr.deallocation_streams().front(), stream().value());
  EXPECT_TRUE(column->data_memory_resource() == pool_ref());
  EXPECT_EQ(read_int32_column(column.get(), static_cast<SizeType>(values.size()), stream()),
            values);
}

// The same ordering applies to the position list: when this column holds the last reference,
// replacing the position list during `relocate` must release the old indices on the copy stream.
TEST_F(MaterializeOperatorTest, RelocateReleasesReplacedPositionListOnCopyStream)
{
  DeallocationRecordingResource recording_mr{&pool_};
  rmm::cuda_stream allocation_stream;

  std::unique_ptr<Column> column = make_int32_column({1, 2, 3, 4}, stream());
  column->relocate(stream(), pool_ref(), all_buffers);
  stream().synchronize();

  column->reindex(
    dbcompiler::test::make_pos_list({3u, 2u, 1u, 0u}, allocation_stream.view(), recording_mr));
  allocation_stream.synchronize();

  column->relocate(stream(), pool_ref(), all_buffers);
  stream().synchronize();

  ASSERT_EQ(recording_mr.deallocation_streams().size(), 1u);
  EXPECT_EQ(recording_mr.deallocation_streams().front(), stream().value());
  EXPECT_TRUE(column->pos_list()->memory_resource() == pool_ref());
}

// Relocation moves a column whose buffers live on a different resource into the execution
// resource, leaving the logical values unchanged.
TEST_F(MaterializeOperatorTest, RelocationMovesColumnIntoExecuteResource)
{
  std::vector<int32_t> const values = {7, 8, 9, 10, 11};
  std::unique_ptr<Table> input      = single_col_table(make_int32_column(values, stream()));
  ASSERT_FALSE(input->column(0)->data_memory_resource() == pool_ref());

  MaterializeOperator op(/*relocation_requests=*/{{.column_idx = 0u, .buffers = all_buffers}},
                         /*materialize_requests=*/{});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  EXPECT_TRUE(output->column(0)->data_memory_resource() == pool_ref());
  EXPECT_EQ(read_int32_column(output->column(0), static_cast<SizeType>(values.size()), stream()),
            values);
}

// Relocation is a no-op when the column already lives on the execution resource: the data buffer is
// not reallocated, so its device pointer is unchanged.
TEST_F(MaterializeOperatorTest, RelocationSkipsCopyWhenAlreadyOnExecuteResource)
{
  std::unique_ptr<Column> column = make_int32_column({1, 2, 3, 4}, stream());
  column->relocate(stream(), pool_ref(), all_buffers);
  stream().synchronize();
  void const* const data_before = column->data();

  std::unique_ptr<Table> input = single_col_table(std::move(column));
  MaterializeOperator op(/*relocation_requests=*/{{.column_idx = 0u, .buffers = all_buffers}},
                         /*materialize_requests=*/{});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);

  EXPECT_TRUE(output->column(0)->data_memory_resource() == pool_ref());
  EXPECT_EQ(output->column(0)->data(), data_before);
}

// Relocate then resolve: the column is moved onto the execution resource and its compressed
// position list is resolved there, yielding dense values in that resource with no position list.
TEST_F(MaterializeOperatorTest, RelocateThenResolveYieldsDenseValuesInExecuteResource)
{
  std::vector<int32_t> const dictionary = {10, 20, 30, 40};
  std::vector<SizeType> const codes     = {0u, 2u, 1u, 3u, 2u, 0u};
  std::vector<int32_t> const expected   = {10, 30, 20, 40, 30, 10};

  std::unique_ptr<Table> input =
    single_col_table(make_dict_for_bitpack_int32_column(dictionary, codes, stream(), mr()));
  ASSERT_NE(input->column(0)->pos_list(), nullptr);

  MaterializeOperator op(
    /*relocation_requests=*/{{.column_idx = 0u, .buffers = all_buffers}},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  EXPECT_EQ(output->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(output->column(0)->data_memory_resource() == pool_ref());
  EXPECT_EQ(read_int32_column(output->column(0), static_cast<SizeType>(codes.size()), stream()),
            expected);
}

// A `dictionary_buffers` relocation moves only the dictionary onto the execution resource; the
// position list passes through by identity so kernels can stream the codes where they reside.
TEST_F(MaterializeOperatorTest, RelocationRequestLeavesPositionListInPlace)
{
  std::vector<int32_t> const dictionary = {10, 20, 30, 40};
  std::vector<SizeType> const codes     = {0u, 2u, 1u, 3u, 2u, 0u};

  std::unique_ptr<Table> input =
    single_col_table(make_dict_for_bitpack_int32_column(dictionary, codes, stream(), mr()));
  std::shared_ptr<PositionList> const pos_list_before = input->column(0)->pos_list();

  MaterializeOperator op(
    /*relocation_requests=*/{{.column_idx = 0u, .buffers = dictionary_buffers}},
    /*materialize_requests=*/{});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  EXPECT_TRUE(output->column(0)->data_memory_resource() == pool_ref());
  EXPECT_EQ(output->column(0)->pos_list(), pos_list_before);
  EXPECT_FALSE(output->column(0)->pos_list()->memory_resource() == pool_ref());
}

// A dictionary-only relocation composes with resolve: the gather reads the codes from their
// original resource and the dense output lands on the execution resource.
TEST_F(MaterializeOperatorTest, RelocateDictionaryThenResolveYieldsDenseValues)
{
  std::vector<int32_t> const dictionary = {10, 20, 30, 40};
  std::vector<SizeType> const codes     = {0u, 2u, 1u, 3u, 2u, 0u};
  std::vector<int32_t> const expected   = {10, 30, 20, 40, 30, 10};

  std::unique_ptr<Table> input =
    single_col_table(make_dict_for_bitpack_int32_column(dictionary, codes, stream(), mr()));

  MaterializeOperator op(
    /*relocation_requests=*/{{.column_idx = 0u, .buffers = dictionary_buffers}},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  EXPECT_EQ(output->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(output->column(0)->data_memory_resource() == pool_ref());
  EXPECT_EQ(read_int32_column(output->column(0), static_cast<SizeType>(codes.size()), stream()),
            expected);
}

// An empty relocation set is resolve-only: the position list is resolved with the gather output
// allocated from the execution resource, while the inputs are read in place.
TEST_F(MaterializeOperatorTest, ResolveOnlyMaterializesIntoExecuteResource)
{
  std::vector<int32_t> const dictionary = {5, 15, 25};
  std::vector<SizeType> const codes     = {2u, 0u, 1u, 1u, 2u};
  std::vector<int32_t> const expected   = {25, 5, 15, 15, 25};

  std::unique_ptr<Table> input =
    single_col_table(make_dict_for_bitpack_int32_column(dictionary, codes, stream(), mr()));

  MaterializeOperator op(
    /*relocation_requests=*/{},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  EXPECT_EQ(output->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(output->column(0)->data_memory_resource() == pool_ref());
  EXPECT_EQ(read_int32_column(output->column(0), static_cast<SizeType>(codes.size()), stream()),
            expected);
}

TEST_F(MaterializeOperatorTest, ResolveStringLeavesVarlenBorrowedUnlessGatherIsExplicit)
{
  std::unique_ptr<Column> source_column =
    make_string_column({"alpha-long-value", "beta-long-value"}, stream(), mr());
  std::unique_ptr<Column> selected_view = source_column->view();
  selected_view->reindex(dbcompiler::test::make_pos_list({1u}, stream(), mr()));

  std::unique_ptr<Table> input = single_col_table(std::move(selected_view));
  MaterializeOperator op(
    /*relocation_requests=*/{},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  EXPECT_EQ(output->column(0)->pos_list(), nullptr);
  EXPECT_TRUE(output->column(0)->owns_data());
  EXPECT_FALSE(output->column(0)->owns_varlen());
  EXPECT_EQ(read_strings(output->column(0), 1u, stream(), mr()),
            (std::vector<std::string>{"beta-long-value"}));
}

// Resolving the StringView words alone still leaves their long-string offsets pointed at borrowed
// storage. An explicit varlen gather compacts those referenced bytes into owning storage so the
// source column may be destroyed immediately after the operation.
TEST_F(MaterializeOperatorTest, ExplicitVarlenGatherMakesBorrowedStringSelfContained)
{
  std::vector<std::string> const source_strings = {
    "alpha-long-value", std::string(256, 'x'), "gamma-long-value"};
  std::unique_ptr<Column> source_column = make_string_column(source_strings, stream(), mr());
  ColumnContents source_contents        = source_column->release();
  source_contents.type                  = DataType{DataType::STRING, /*nullable=*/true};
  source_contents.validity =
    Buffer{dbcompiler::test::copy_host_to_device(std::vector<uint8_t>{1u, 0u, 1u}, stream())};
  source_column = std::make_unique<Column>(std::move(source_contents));
  ASSERT_TRUE(source_column->owns_varlen());

  std::unique_ptr<Column> selected_view = source_column->view();
  selected_view->reindex(dbcompiler::test::make_pos_list({1u, 2u}, stream(), mr()));
  ASSERT_FALSE(selected_view->owns_varlen());
  std::size_t const source_varlen_size = selected_view->varlen_size();

  std::unique_ptr<Table> input = single_col_table(std::move(selected_view));
  MaterializeOperator op(/*relocation_requests=*/{},
                         /*materialize_requests=*/
                         {{0u,
                           dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                             dbcompiler::RowLayout::dense}}},
                         /*gather_varlen_columns=*/{0u});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  Column const* const output_column = output->column(0);
  EXPECT_EQ(output_column->pos_list(), nullptr);
  EXPECT_TRUE(output_column->owns_data());
  EXPECT_TRUE(output_column->owns_varlen());
  EXPECT_LT(output_column->varlen_size(), source_varlen_size);
  EXPECT_EQ(read_validity(output_column, 2u, stream()), (std::vector<uint8_t>{0u, 1u}));

  source_column.reset();
  EXPECT_EQ(read_strings(output_column, 2u, stream(), mr()),
            (std::vector<std::string>{"", "gamma-long-value"}));
}

TEST_F(MaterializeOperatorTest, ExplicitVarlenGatherCopiesDenseBorrowedStringBuffers)
{
  std::unique_ptr<Column> source_column =
    make_string_column({"alpha-long-value", "beta-long-value"}, stream(), mr());
  ColumnContents source_contents = source_column->release();
  source_contents.type           = DataType{DataType::STRING, /*nullable=*/true};
  source_contents.validity =
    Buffer{dbcompiler::test::copy_host_to_device(std::vector<uint8_t>{1u, 1u}, stream())};
  source_column                      = std::make_unique<Column>(std::move(source_contents));
  std::unique_ptr<Column> dense_view = source_column->view();
  ASSERT_EQ(dense_view->pos_list(), nullptr);
  ASSERT_FALSE(dense_view->owns_data());
  ASSERT_FALSE(dense_view->owns_varlen());
  ASSERT_EQ(dense_view->mutable_validity(), nullptr);

  std::unique_ptr<Table> input = single_col_table(std::move(dense_view));
  MaterializeOperator op(/*relocation_requests=*/{},
                         /*materialize_requests=*/
                         {{0u,
                           dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                             dbcompiler::RowLayout::dense}}},
                         /*gather_varlen_columns=*/{0u});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  EXPECT_TRUE(output->column(0)->owns_data());
  EXPECT_TRUE(output->column(0)->owns_varlen());
  EXPECT_NE(output->column(0)->mutable_validity(), nullptr);
  source_column.reset();
  EXPECT_EQ(read_strings(output->column(0), 2u, stream(), mr()),
            (std::vector<std::string>{"alpha-long-value", "beta-long-value"}));
}

// A sequential leaf has no read at a row, so resolve is not an optimization for it but the only way
// its column is ever read. Every place one can sit -- the value stream, dense or behind a row
// selection, and the position list -- comes out dense.
TEST_F(MaterializeOperatorTest, ResolveRestoresASequentialLeafWhereverItSits)
{
  std::vector<int32_t> const values = {40, 41, 39, 39, 500, -12, -12, 7};
  std::unique_ptr<Table> value_input =
    single_col_table(make_delta_bitpack_int32_column(values, stream(), mr()));
  ASSERT_EQ(value_input->column(0)->data_spec().kind(), CodecKind::delta_bitpack);
  ASSERT_EQ(value_input->column(0)->pos_list(), nullptr);

  MaterializeOperator op(
    /*relocation_requests=*/{},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> value_output;
  ASSERT_EQ(op.execute(std::move(value_input), value_output, stream(), pool_ref()),
            OperatorState::finished);
  stream().synchronize();

  EXPECT_TRUE(value_output->column(0)->data_spec().is_plain());
  EXPECT_EQ(
    read_int32_column(value_output->column(0), static_cast<SizeType>(values.size()), stream()),
    values);

  // A row selection leaves the stream where it was, so the restore has to work behind a position
  // list too. Its length comes from the encoding, which is the only thing left that still knows how
  // many elements the payload holds.
  std::unique_ptr<Column> selected = make_delta_bitpack_int32_column(values, stream(), mr());
  selected->reindex(dbcompiler::test::make_pos_list({5u, 1u, 6u}, stream(), mr()));

  std::unique_ptr<Table> selected_output;
  ASSERT_EQ(
    op.execute(single_col_table(std::move(selected)), selected_output, stream(), pool_ref()),
    OperatorState::finished);
  stream().synchronize();

  EXPECT_TRUE(selected_output->column(0)->data_spec().is_plain());
  EXPECT_EQ(selected_output->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_int32_column(selected_output->column(0), 3u, stream()),
            (std::vector<int32_t>{-12, 41, -12}));

  // As a position list the leaf is a map read at arbitrary offsets, so it is restored before the
  // gather rather than instead of it.
  std::vector<int32_t> const dictionary = {10, 20, 30, 40};
  std::vector<SizeType> const codes     = {0u, 1u, 1u, 3u, 2u, 0u};
  std::unique_ptr<Table> codes_input =
    single_col_table(make_dict_delta_bitpack_int32_column(dictionary, codes, stream(), mr()));
  ASSERT_EQ(codes_input->column(0)->pos_list()->spec().kind(), CodecKind::delta_bitpack);

  std::unique_ptr<Table> codes_output;
  ASSERT_EQ(op.execute(std::move(codes_input), codes_output, stream(), pool_ref()),
            OperatorState::finished);
  stream().synchronize();

  EXPECT_EQ(codes_output->column(0)->pos_list(), nullptr);
  EXPECT_EQ(
    read_int32_column(codes_output->column(0), static_cast<SizeType>(codes.size()), stream()),
    (std::vector<int32_t>{10, 20, 20, 40, 30, 10}));
}

// Every full-stream decoder accepts SizeType, so codecs otherwise unreadable as gather indices can
// be restored before resolving the dictionary.
TEST_F(MaterializeOperatorTest, ResolveRestoresForBitpackedAndLinearPositionLists)
{
  std::vector<int32_t> const dictionary = {10, 20, 30, 40};
  std::vector<SizeType> const codes     = {2u, 0u, 3u, 1u, 2u, 3u};
  std::vector<int32_t> const expected   = {30, 10, 40, 20, 30, 40};

  auto const resolve = [&](auto encode_codes, CodecKind expected_kind) {
    std::unique_ptr<rmm::device_buffer> dictionary_buffer =
      dbcompiler::test::copy_host_to_device(dictionary, stream());
    std::vector<int32_t> const signed_codes(codes.begin(), codes.end());
    std::unique_ptr<rmm::device_buffer> codes_buffer =
      dbcompiler::test::copy_host_to_device(signed_codes, stream());
    EncodedSequence encoded = encode_codes(static_cast<int32_t const*>(codes_buffer->data()));
    std::shared_ptr<PositionList> pos_list =
      PositionList::from_encoded(std::move(encoded), static_cast<SizeType>(codes.size()));
    EXPECT_EQ(pos_list->spec().kind(), expected_kind);

    std::unique_ptr<Column> column = std::make_unique<Column>(DataType{DataType::INT32},
                                                              static_cast<SizeType>(codes.size()),
                                                              Buffer{std::move(dictionary_buffer)},
                                                              Buffer{},
                                                              Buffer{},
                                                              std::move(pos_list));
    column->materialize(stream(),
                        mr(),
                        dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                          dbcompiler::RowLayout::dense});
    stream().synchronize();

    EXPECT_EQ(column->pos_list(), nullptr);
    EXPECT_EQ(read_int32_column(column.get(), static_cast<SizeType>(codes.size()), stream()),
              expected);
  };

  resolve(
    [&](int32_t const* device_codes) {
      return encode_for_bitpack<int32_t>(
        device_codes, static_cast<SizeType>(codes.size()), stream(), mr());
    },
    CodecKind::for_bitpack);
  resolve(
    [&](int32_t const* device_codes) {
      return encode_linear<int32_t>(
        device_codes, static_cast<SizeType>(codes.size()), stream(), mr());
    },
    CodecKind::linear);
}

TEST_F(MaterializeOperatorTest, ResolveHandlesACompressedStreamBehindCompressedCodes)
{
  std::vector<int32_t> const values = {100, 100, 250, 300, 100, 250, 175, 220};
  std::unique_ptr<Column> column    = make_for_bitpack_int32_column(values, stream(), mr());
  column->reindex(dbcompiler::test::make_for_bitpack_pos_list({5u, 0u, 7u, 2u}, stream(), mr()));
  ASSERT_EQ(column->data_spec().kind(), CodecKind::for_bitpack);
  ASSERT_EQ(column->pos_list()->spec().kind(), CodecKind::for_bitpack);

  MaterializeOperator op(
    /*relocation_requests=*/{},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(single_col_table(std::move(column)), output, stream(), pool_ref()),
            OperatorState::finished);
  stream().synchronize();

  EXPECT_TRUE(output->column(0)->data_spec().is_plain());
  EXPECT_EQ(output->column(0)->pos_list(), nullptr);
  EXPECT_EQ(read_int32_column(output->column(0), 4u, stream()),
            (std::vector<int32_t>{250, 100, 220, 250}));
}

TEST_F(MaterializeOperatorTest, ResolveGathersLinearValuesThroughForBitpackedPositions)
{
  std::vector<int64_t> const values    = {100, 101, 102, 104, 104, 108, 110, 111};
  std::vector<int32_t> const positions = {7, 0, 5, 2};
  std::unique_ptr<rmm::device_buffer> device_positions =
    dbcompiler::test::copy_host_to_device(positions, stream());
  EncodedSequence encoded_positions =
    encode_for_bitpack<int32_t>(static_cast<int32_t const*>(device_positions->data()),
                                    static_cast<SizeType>(positions.size()),
                                    stream(),
                                    mr());
  std::unique_ptr<Column> linear_values = make_linear_int64_column(values, stream(), mr());
  linear_values->reindex(PositionList::from_encoded(std::move(encoded_positions),
                                                    static_cast<SizeType>(positions.size())));
  linear_values->materialize(stream(),
                             mr(),
                             dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                               dbcompiler::RowLayout::dense});
  stream().synchronize();
  EXPECT_EQ(read_int64_column(linear_values.get(), 4u, stream()),
            (std::vector<int64_t>{111, 100, 108, 102}));
}

// A dense LINEAR column has no position list to decode through, so resolve decodes it whole.
TEST_F(MaterializeOperatorTest, ResolveDecodesADenseLinearValueStream)
{
  std::vector<int64_t> const values = {100, 101, 102, 104, 104, 108, 110, 111};
  std::unique_ptr<Table> input = single_col_table(make_linear_int64_column(values, stream(), mr()));
  ASSERT_EQ(input->column(0)->data_spec().kind(), CodecKind::linear);
  ASSERT_EQ(input->column(0)->pos_list(), nullptr);

  MaterializeOperator op(
    /*relocation_requests=*/{},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().synchronize();

  EXPECT_TRUE(output->column(0)->data_spec().is_plain());
  EXPECT_TRUE(output->column(0)->data_memory_resource() == pool_ref());
  EXPECT_EQ(read_int64_column(output->column(0), static_cast<SizeType>(values.size()), stream()),
            values);
}

TEST_F(MaterializeOperatorTest, ReusableSinkSupportsIndependentMultiChunkBorrowers)
{
  ReusableMaterializeSinkOperator sink{/*num_columns=*/2u, /*string_columns=*/{1u}};

  auto push_chunk = [&](std::vector<int32_t> values,
                        std::vector<std::string> labels,
                        std::vector<SizeType> positions) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.push_back(make_int32_column(values, stream()));
    columns.push_back(make_string_column(labels, stream(), mr()));
    if (!positions.empty()) {
      std::shared_ptr<PositionList> const pos_list =
        dbcompiler::test::make_pos_list(positions, stream(), mr());
      columns[0]->reindex(pos_list);
      columns[1]->reindex(pos_list);
    }
    SizeType const num_rows      = positions.empty() ? static_cast<SizeType>(values.size())
                                                     : static_cast<SizeType>(positions.size());
    std::unique_ptr<Table> input = std::make_unique<Table>(num_rows, std::move(columns));
    std::unique_ptr<Table> output;
    EXPECT_EQ(sink.execute(std::move(input), output, stream(), mr()), OperatorState::finished);
    EXPECT_EQ(output, nullptr);
  };

  push_chunk({10, 20, 30}, {"first-long-label", "middle", "third-long-label"}, {2u, 0u});
  push_chunk({40}, {"fourth-long-label"}, {});
  sink.finalize(stream(), mr());
  stream().synchronize();
  ASSERT_EQ(sink.num_result_chunks(), 2u);

  auto verify_borrower = [&] {
    ResultEmitter emitter{&sink, ResultEmission::borrow};
    std::unique_ptr<Table> first;
    EXPECT_EQ(emitter.execute(nullptr, first, stream(), mr()), OperatorState::has_more_output);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(read_int32_column(first->column(0), 2u, stream()), (std::vector<int32_t>{30, 10}));
    EXPECT_EQ(read_strings(first->column(1), 2u, stream(), mr()),
              (std::vector<std::string>{"third-long-label", "first-long-label"}));

    std::unique_ptr<Table> second;
    EXPECT_EQ(emitter.execute(nullptr, second, stream(), mr()), OperatorState::finished);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(read_int32_column(second->column(0), 1u, stream()), (std::vector<int32_t>{40}));
    EXPECT_EQ(read_strings(second->column(1), 1u, stream(), mr()),
              (std::vector<std::string>{"fourth-long-label"}));

    std::unique_ptr<Table> exhausted;
    EXPECT_EQ(emitter.execute(nullptr, exhausted, stream(), mr()), OperatorState::finished);
    EXPECT_EQ(exhausted, nullptr);
  };

  verify_borrower();
  verify_borrower();
}

// The multi-threaded driver shares one sink instance across its worker threads, so concurrent
// execute() calls must keep every chunk. Without serialized appends the chunk list loses entries or
// corrupts its storage.
TEST_F(MaterializeOperatorTest, ReusableSinkCollectsChunksFromConcurrentWorkers)
{
  constexpr SizeType num_workers       = 8u;
  constexpr SizeType chunks_per_worker = 256u;
  constexpr SizeType total_chunks      = num_workers * chunks_per_worker;

  ReusableMaterializeSinkOperator sink{/*num_columns=*/1u, /*string_columns=*/{}};

  // Each worker drives its own stream, mirroring `ExecutionWorkers`.
  std::vector<rmm::cuda_stream> worker_streams(num_workers);
  std::vector<std::thread> workers;
  workers.reserve(num_workers);
  for (SizeType worker_idx = 0; worker_idx < num_workers; ++worker_idx) {
    workers.emplace_back([&, worker_idx] {
      rmm::cuda_stream_view const worker_stream = worker_streams[worker_idx].view();
      for (SizeType chunk_idx = 0; chunk_idx < chunks_per_worker; ++chunk_idx) {
        int32_t const value = static_cast<int32_t>(worker_idx * chunks_per_worker + chunk_idx);
        std::vector<std::unique_ptr<Column>> columns;
        columns.push_back(make_int32_column({value}, worker_stream));
        std::unique_ptr<Table> input = std::make_unique<Table>(1u, std::move(columns));
        std::unique_ptr<Table> output;
        EXPECT_EQ(sink.execute(std::move(input), output, worker_stream, mr()),
                  OperatorState::finished);
        EXPECT_EQ(output, nullptr);
      }
      worker_streams[worker_idx].synchronize();
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  sink.finalize(stream(), mr());
  stream().synchronize();
  ASSERT_EQ(sink.num_result_chunks(), total_chunks);

  // Chunks are stored in arrival order, so compare the collected values as a set.
  std::vector<int32_t> collected;
  collected.reserve(total_chunks);
  for (SizeType chunk_idx = 0; chunk_idx < total_chunks; ++chunk_idx) {
    std::unique_ptr<Table> const chunk = sink.result_chunk_view(chunk_idx);
    ASSERT_NE(chunk, nullptr);
    collected.push_back(read_int32_column(chunk->column(0), 1u, stream()).front());
  }
  std::sort(collected.begin(), collected.end());
  std::vector<int32_t> expected(total_chunks);
  std::iota(expected.begin(), expected.end(), 0);
  EXPECT_EQ(collected, expected);
}

}  // namespace
}  // namespace dbcompiler
