/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

// Provides a second device memory resource so tests can verify that relocation reuses buffers
// based on physical GPU placement rather than allocator identity.
class MaterializeOperatorTest : public dbcompiler::test::TestWithRmm {
 protected:
  CudaAsyncMemoryResource pool_{1u << 20};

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
    stream().sync();
    Table const* const source = partition.get();
    Catalog catalog;
    catalog.register_table(
      "comments", {{"key", DataType{DataType::INT32}}, {"comment", DataType{DataType::STRING}}});
    catalog.append_partition("comments", std::move(partition));

    for (auto const& [fetch_comment, compact_comment] :
         {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
      SCOPED_TRACE(::testing::Message() << "host_input=" << host_input << " fetch_comment="
                                        << fetch_comment << " compact_comment=" << compact_comment);
      auto scan =
        std::make_shared<TableScanNode>("comments", std::vector<std::string>{"key", "comment"});
      auto materialized = std::make_shared<MaterializeNode>(
        scan,
        fetch_comment || compact_comment ? std::vector<SizeType>{} : std::vector<SizeType>{1},
        fetch_comment ? std::vector<SizeType>{1} : std::vector<SizeType>{},
        compact_comment ? std::vector<SizeType>{1} : std::vector<SizeType>{});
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
        stream().sync();
        ASSERT_NE(output, nullptr);
        EXPECT_EQ(output->column(0)->data(), source->column(0)->data());
        Column const* const comment = output->column(1);
        bool const copied           = (host_input && fetch_comment) || compact_comment;
        EXPECT_EQ(comment->data() != source->column(1)->data(), copied);
        EXPECT_EQ(comment->varlen() != source->column(1)->varlen(), copied);
        cudaMemoryType const expected_type =
          host_input && !copied ? cudaMemoryTypeHost : cudaMemoryTypeDevice;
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

// One node can make two string columns dense while compacting the characters of only one. Lowering
// rejects compaction of any column that is not a STRING.
TEST_F(MaterializeOperatorTest, MaterializeNodeCompactsOnlySelectedStringColumns)
{
  std::vector<std::string> const labels{"first-long-label", "second-long-label"};
  std::vector<std::string> const comments{"first-long-comment", "second-long-comment"};
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column({0, 1}, stream()));
  columns.push_back(make_string_column(labels, stream(), mr()));
  columns.push_back(make_string_column(comments, stream(), mr()));
  std::unique_ptr<Table> partition = dbcompiler::test::make_table(std::move(columns));
  stream().sync();
  Table const* const source = partition.get();
  Catalog catalog;
  catalog.register_table("labels",
                         {{"key", DataType{DataType::INT32}},
                          {"label", DataType{DataType::STRING}},
                          {"comment", DataType{DataType::STRING}}});
  catalog.append_partition("labels", std::move(partition));
  auto scan =
    std::make_shared<TableScanNode>("labels", std::vector<std::string>{"key", "label", "comment"});

  SortNode const plan{
    std::make_shared<MaterializeNode>(scan,
                                      /*column_indices=*/std::vector<SizeType>{1},
                                      /*relocate_column_indices=*/std::vector<SizeType>{},
                                      /*compact_column_indices=*/std::vector<SizeType>{2}),
    {{0}}};
  std::vector<Pipeline> pipelines = PlanLowering{catalog}.lower(plan);
  ASSERT_EQ(pipelines.size(), 1u);
  RunContext const context{&catalog, std::nullopt, {}, stream(), mr(), nullptr, nullptr};
  std::unique_ptr<Table> output;
  for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipelines[0].operators) {
    if (blueprint->is_pipeline_sink()) { break; }
    std::unique_ptr<Operator> op = blueprint->make_operator(context);
    std::unique_ptr<Table> input = std::move(output);
    ASSERT_EQ(op->execute(std::move(input), output, stream(), mr()), OperatorState::finished);
  }
  stream().sync();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->column(1)->varlen(), source->column(1)->varlen());
  EXPECT_NE(output->column(2)->varlen(), source->column(2)->varlen());
  EXPECT_TRUE(output->column(2)->owns_varlen());
  EXPECT_EQ(read_strings(output->column(1), 2u, stream(), mr()), labels);
  EXPECT_EQ(read_strings(output->column(2), 2u, stream(), mr()), comments);

  SortNode const compact_key{
    std::make_shared<MaterializeNode>(scan,
                                      /*column_indices=*/std::vector<SizeType>{},
                                      /*relocate_column_indices=*/std::vector<SizeType>{},
                                      /*compact_column_indices=*/std::vector<SizeType>{0}),
    {{0}}};
  EXPECT_THROW(static_cast<void>(PlanLowering{catalog}.lower(compact_key)), LogicError);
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
  stream().sync();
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
    stream().sync();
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

// Relocation copies host storage onto the execution GPU without changing its logical values.
TEST_F(MaterializeOperatorTest, RelocationMovesHostColumnOntoExecuteGpu)
{
  std::vector<int32_t> const values = {7, 8, 9, 10, 11};
  THPHostMemoryResource host_mr{std::size_t{2} << 20};
  std::unique_ptr<Table> input = single_col_table(make_int32_column(values, stream()));
  input                        = input->copy(stream(), host_mr);
  stream().sync();
  ASSERT_FALSE(input->column(0)->data_memory_resource() == pool_ref());

  MaterializeOperator op(/*relocation_requests=*/{{.column_idx = 0u, .buffers = all_buffers}},
                         /*materialize_requests=*/{});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().sync();

  EXPECT_TRUE(output->column(0)->data_memory_resource() == pool_ref());
  EXPECT_EQ(read_int32_column(output->column(0), static_cast<SizeType>(values.size()), stream()),
            values);
}

// Relocation is a no-op when the column already lives on the execution GPU, even when it comes from
// another resource. The data buffer is not reallocated, so its resource and pointer are unchanged.
TEST_F(MaterializeOperatorTest, RelocationSkipsCopyWhenAlreadyOnExecuteGpu)
{
  std::unique_ptr<Column> column = make_int32_column({1, 2, 3, 4}, stream());
  EXPECT_FALSE(column->data_memory_resource() == pool_ref());
  void const* const data_before = column->data();

  std::unique_ptr<Table> input = single_col_table(std::move(column));
  MaterializeOperator op(/*relocation_requests=*/{{.column_idx = 0u, .buffers = all_buffers}},
                         /*materialize_requests=*/{});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);

  EXPECT_TRUE(output->column(0)->data_memory_resource() == mr());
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
  THPHostMemoryResource host_mr{std::size_t{2} << 20};
  input = input->copy(stream(), host_mr);
  stream().sync();
  ASSERT_NE(input->column(0)->pos_list(), nullptr);

  MaterializeOperator op(
    /*relocation_requests=*/{{.column_idx = 0u, .buffers = all_buffers}},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().sync();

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

  THPHostMemoryResource host_mr{std::size_t{2} << 20};
  std::unique_ptr<Table> input =
    single_col_table(make_dict_for_bitpack_int32_column(dictionary, codes, stream(), mr()));
  input = input->copy(stream(), host_mr);
  stream().sync();
  std::shared_ptr<PositionList> const pos_list_before = input->column(0)->pos_list();

  MaterializeOperator op(
    /*relocation_requests=*/{{.column_idx = 0u, .buffers = dictionary_buffers}},
    /*materialize_requests=*/{});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().sync();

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
  THPHostMemoryResource host_mr{std::size_t{2} << 20};
  input = input->copy(stream(), host_mr);
  stream().sync();

  MaterializeOperator op(
    /*relocation_requests=*/{{.column_idx = 0u, .buffers = dictionary_buffers}},
    /*materialize_requests=*/{{0u,
                               dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                                 dbcompiler::RowLayout::dense}}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().sync();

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
  stream().sync();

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
  stream().sync();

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
                                                             dbcompiler::RowLayout::dense},
                           /*gather_varlen=*/true}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().sync();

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
                                                             dbcompiler::RowLayout::dense},
                           /*gather_varlen=*/true}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().sync();

  EXPECT_TRUE(output->column(0)->owns_data());
  EXPECT_TRUE(output->column(0)->owns_varlen());
  EXPECT_NE(output->column(0)->mutable_validity(), nullptr);
  source_column.reset();
  EXPECT_EQ(read_strings(output->column(0), 2u, stream(), mr()),
            (std::vector<std::string>{"alpha-long-value", "beta-long-value"}));
}

// Relocation copies a column's whole character buffer, so the column then owns characters its rows
// do not reference. An explicit varlen gather must still compact them, or every later copy of the
// chunk carries the whole source buffer.
TEST_F(MaterializeOperatorTest, ExplicitVarlenGatherCompactsRelocatedCharacters)
{
  THPHostMemoryResource host_mr{std::size_t{2} << 20};
  std::vector<std::string> const source_strings = {
    "alpha-long-value", std::string(256, 'x'), "gamma-long-value"};
  std::unique_ptr<Table> device_table =
    single_col_table(make_string_column(source_strings, stream(), mr()));
  std::unique_ptr<Table> host_table = device_table->copy(stream(), host_mr);
  stream().sync();
  device_table.reset();

  // The one-row slice still borrows the whole host character buffer.
  std::unique_ptr<Table> input = host_table->view(2u, 3u, {0u});
  ASSERT_TRUE(input->column(0)->has_borrowed_dense_string_chars());
  ASSERT_GT(input->column(0)->varlen_size(), source_strings[2].size());

  MaterializeOperator op(/*relocation_requests=*/{{.column_idx = 0u, .buffers = all_buffers}},
                         /*materialize_requests=*/
                         {{0u,
                           dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                             dbcompiler::RowLayout::dense},
                           /*gather_varlen=*/true}});
  std::unique_ptr<Table> output;
  ASSERT_EQ(op.execute(std::move(input), output, stream(), pool_ref()), OperatorState::finished);
  stream().sync();

  Column const* const output_column = output->column(0);
  EXPECT_TRUE(output_column->owns_varlen());
  EXPECT_EQ(output_column->varlen_size(), source_strings[2].size());
  EXPECT_TRUE(output_column->varlen_memory_resource() == pool_ref());
  host_table.reset();
  EXPECT_EQ(read_strings(output_column, 1u, stream(), mr()),
            (std::vector<std::string>{"gamma-long-value"}));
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
  stream().sync();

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
  stream().sync();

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
  stream().sync();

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
    stream().sync();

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
  stream().sync();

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
  stream().sync();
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
  stream().sync();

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
  stream().sync();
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
      cuda::stream_ref const worker_stream{worker_streams[worker_idx]};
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
  stream().sync();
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

// The sink needs each stored chunk to own its storage, not to hold only the characters its rows
// reference. A STRING column that already owns everything is stored as is, and a borrowed one is
// compacted.
TEST_F(MaterializeOperatorTest, ReusableSinkCompactsOnlyBorrowedStrings)
{
  ReusableMaterializeSinkOperator sink{/*num_columns=*/1u, /*string_columns=*/{0u}};
  std::vector<std::string> const strings = {
    "alpha-long-value", std::string(256, 'x'), "gamma-long-value"};

  std::unique_ptr<Table> owned_input =
    single_col_table(make_string_column(strings, stream(), mr()));
  void const* const owned_varlen = owned_input->column(0)->varlen();
  std::unique_ptr<Table> source  = single_col_table(make_string_column(strings, stream(), mr()));
  std::unique_ptr<Table> borrowed_input = source->view(2u, 3u, {0u});

  std::unique_ptr<Table> output;
  ASSERT_EQ(sink.execute(std::move(owned_input), output, stream(), mr()), OperatorState::finished);
  ASSERT_EQ(sink.execute(std::move(borrowed_input), output, stream(), mr()),
            OperatorState::finished);
  sink.finalize(stream(), mr());
  stream().sync();
  source.reset();
  ASSERT_EQ(sink.num_result_chunks(), 2u);

  std::unique_ptr<Table> const owned_chunk = sink.result_chunk_view(0u);
  EXPECT_EQ(owned_chunk->column(0)->varlen(), owned_varlen);
  EXPECT_EQ(read_strings(owned_chunk->column(0), 3u, stream(), mr()), strings);

  std::unique_ptr<Table> const borrowed_chunk = sink.result_chunk_view(1u);
  EXPECT_EQ(borrowed_chunk->column(0)->varlen_size(), strings[2].size());
  EXPECT_EQ(read_strings(borrowed_chunk->column(0), 1u, stream(), mr()),
            (std::vector<std::string>{strings[2]}));
}

}  // namespace
}  // namespace dbcompiler
