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

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/for_bitpack.hpp>
#include <dbcompiler/compression/linear.hpp>
#include <dbcompiler/compression/materialization_plan.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace {

using dbcompiler::AccessClass;
using dbcompiler::CodecKind;
using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::EncodedSequence;
using dbcompiler::PositionList;
using dbcompiler::SizeType;

class RleTest : public dbcompiler::test::TestWithRmm {};

/// Reads `count` elements of a payload buffer back to the host.
template <typename T>
std::vector<T> read_back(void const* device_data, std::size_t count, rmm::cuda_stream_view stream)
{
  std::vector<T> host(count);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    host.data(), device_data, count * sizeof(T), cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();
  return host;
}

/// Encodes `values` as RLE and optionally packs either child stream.
EncodedSequence encode(std::vector<int64_t> const& values,
                       rmm::cuda_stream_view stream,
                       rmm::device_async_resource_ref mr,
                       bool delta_run_ends    = false,
                       bool packed_run_values = false,
                       bool delta_run_values  = false)
{
  std::unique_ptr<rmm::device_buffer> device_values =
    dbcompiler::test::copy_host_to_device(values, stream);
  stream.synchronize();
  EncodedSequence encoded =
    dbcompiler::encode_rle<int64_t>(static_cast<int64_t const*>(device_values->data()),
                                    static_cast<SizeType>(values.size()),
                                    stream,
                                    mr);
  SizeType const num_runs = encoded.slot(dbcompiler::rle_node_offset).metadata.rle.num_runs;
  if (packed_run_values) {
    encoded.replace_subtree(
      dbcompiler::rle_run_values_offset,
      dbcompiler::encode_for_bitpack(
        static_cast<int64_t const*>(encoded.slot(dbcompiler::rle_run_values_offset).buffer.data()),
        num_runs,
        stream,
        mr));
  }
  if (delta_run_values) {
    encoded.replace_subtree(
      dbcompiler::rle_run_values_offset,
      dbcompiler::encode_delta_bitpack<int64_t>(
        static_cast<int64_t const*>(encoded.slot(dbcompiler::rle_run_values_offset).buffer.data()),
        num_runs,
        stream,
        mr));
  }
  if (delta_run_ends) {
    SizeType const num_boundaries = num_runs + 1;
    encoded.replace_subtree(
      dbcompiler::rle_run_ends_offset,
      dbcompiler::encode_delta_bitpack<SizeType>(
        static_cast<SizeType const*>(encoded.slot(dbcompiler::rle_run_ends_offset).buffer.data()),
        num_boundaries,
        stream,
        mr));
  }
  return encoded;
}

/// Builds `num_runs` runs of `run_length` equal rows each. Run values are neither the run index nor
/// the row index, so a decode that confused any of the three would show up in the values.
std::vector<int64_t> make_runs(SizeType num_runs, SizeType run_length)
{
  std::vector<int64_t> values;
  values.reserve(static_cast<std::size_t>(num_runs) * run_length);
  for (SizeType run_idx = 0; run_idx < num_runs; ++run_idx) {
    values.insert(values.end(), run_length, static_cast<int64_t>(100 + 3 * run_idx));
  }
  return values;
}

/// Builds an owning dense position list, which outlives the buffer the host indices came from.
std::shared_ptr<PositionList> make_pos_list(std::vector<SizeType> const& rows,
                                            rmm::cuda_stream_view stream,
                                            rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<SizeType> indices(rows.size(), stream, mr);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(indices.data(),
                                      rows.data(),
                                      rows.size() * sizeof(SizeType),
                                      cudaMemcpyHostToDevice,
                                      stream.value()));
  stream.synchronize();
  return PositionList::from_device_uvector(std::move(indices));
}

/// The first `count` rows, i.e. a position list that names a prefix of a column.
std::vector<SizeType> first_rows(SizeType count)
{
  std::vector<SizeType> rows(count);
  for (SizeType row_idx = 0; row_idx < count; ++row_idx) {
    rows[row_idx] = row_idx;
  }
  return rows;
}

/// Reads the values a column stands for, following its position list the way generated code would.
/// `num_stored_values` excludes any tail padding in the value buffer.
std::vector<int64_t> resolved_values(Column const& column,
                                     SizeType num_stored_values,
                                     rmm::cuda_stream_view stream)
{
  std::vector<int64_t> const values = read_back<int64_t>(column.data(), num_stored_values, stream);
  std::vector<SizeType> const indices =
    read_back<SizeType>(column.pos_list()->indices(), column.num_rows(), stream);

  std::vector<int64_t> resolved(indices.size());
  for (std::size_t row_idx = 0; row_idx < indices.size(); ++row_idx) {
    resolved[row_idx] = values.at(indices[row_idx]);
  }
  return resolved;
}

TEST_F(RleTest, EncodingProducesTwoStreamsUnderOneInteriorNode)
{
  // Four runs: 7x5 | 9x3 | 4x4 | 9x8. Run values repeat across runs; only adjacency makes a run.
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  EncodedSequence const encoded     = encode(values, stream(), mr());

  EXPECT_EQ(encoded.spec().serialize(), "rle(plain,plain)");
  EXPECT_EQ(encoded.num_slots(), 3u);

  // The interior node carries the two counts and no payload of its own. The row count repeats the
  // trailing boundary below, which is the only other place it survives once a position list narrows
  // the column's own row count.
  EXPECT_EQ(encoded.slot(dbcompiler::rle_node_offset).metadata.rle.num_runs, 4u);
  EXPECT_EQ(encoded.slot(dbcompiler::rle_node_offset).metadata.rle.num_physical_rows, 20u);
  EXPECT_TRUE(encoded.slot(dbcompiler::rle_node_offset).buffer.empty());

  // One value per run, in run order.
  EXPECT_EQ(
    read_back<int64_t>(encoded.slot(dbcompiler::rle_run_values_offset).buffer.data(), 4u, stream()),
    (std::vector<int64_t>{7, 9, 4, 9}));

  // The boundaries: entry i is run i's first row, and the trailing entry is the row count, which
  // is what bounds the last run during lookup.
  EXPECT_EQ(
    read_back<SizeType>(encoded.slot(dbcompiler::rle_run_ends_offset).buffer.data(), 5u, stream()),
    (std::vector<SizeType>{0, 5, 8, 12, 20}));
}

TEST_F(RleTest, EachStreamIsItsOwnAllocation)
{
  // The point of the split: neither stream is addressed as an offset into the other, so either
  // could later carry an encoding of its own without disturbing its sibling.
  std::vector<int64_t> const values(64, 5);
  EncodedSequence const encoded = encode(values, stream(), mr());
  EXPECT_TRUE(encoded.slot(dbcompiler::rle_run_values_offset).buffer.owns());
  EXPECT_TRUE(encoded.slot(dbcompiler::rle_run_ends_offset).buffer.owns());
  EXPECT_NE(encoded.slot(dbcompiler::rle_run_values_offset).buffer.data(),
            encoded.slot(dbcompiler::rle_run_ends_offset).buffer.data());
}

TEST_F(RleTest, RunPoorColumnsAreRejectedRatherThanInflated)
{
  std::vector<int64_t> distinct(32);
  for (std::size_t idx = 0; idx < distinct.size(); ++idx) {
    distinct[idx] = static_cast<int64_t>(idx);
  }
  EXPECT_THROW((void)encode(distinct, stream(), mr()), dbcompiler::NotImplementedError);
}

TEST_F(RleTest, GatherMapsEachRowToTheRunContainingIt)
{
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  EncodedSequence const encoded     = encode(values, stream(), mr());

  std::vector<SizeType> const rows = {0, 4, 5, 7, 8, 11, 12, 19};
  std::unique_ptr<rmm::device_buffer> device_rows =
    dbcompiler::test::copy_host_to_device(rows, stream());
  stream().synchronize();

  rmm::device_uvector<SizeType> run_indices = dbcompiler::gather_rle_run_indices(
    static_cast<SizeType const*>(encoded.slot(dbcompiler::rle_run_ends_offset).buffer.data()),
    encoded.slot(dbcompiler::rle_node_offset).metadata.rle.num_runs,
    static_cast<SizeType const*>(device_rows->data()),
    static_cast<SizeType>(rows.size()),
    stream(),
    mr());

  EXPECT_EQ(read_back<SizeType>(run_indices.data(), rows.size(), stream()),
            (std::vector<SizeType>{0, 0, 1, 1, 2, 2, 3, 3}));
}

TEST_F(RleTest, DecodingRleWritesEachRunsValueAcrossItsRows)
{
  // A block takes on as many runs as fit its row budget, so the run length is what decides how the
  // work is tiled. These three span it: many runs to a block with the last tile short, one run
  // covering more rows than a block aims for, and a run per row so tiles hold the most runs they
  // can. The last also puts more rows in a block than it has threads.
  for (auto const& [num_runs, run_length] :
       std::vector<std::pair<SizeType, SizeType>>{{300, 4}, {4, 3000}, {513, 1}}) {
    // Built rather than encoded: one row per run is exactly what `encode_rle` refuses as too
    // run-poor to be worth encoding, yet a decode still has to handle it.
    std::vector<int64_t> const expected = make_runs(num_runs, run_length);
    std::vector<int64_t> run_values(num_runs);
    std::vector<SizeType> run_ends(num_runs + 1);
    for (SizeType run_idx = 0; run_idx < num_runs; ++run_idx) {
      run_values[run_idx] = expected[static_cast<std::size_t>(run_idx) * run_length];
      run_ends[run_idx]   = run_idx * run_length;
    }
    run_ends.back() = static_cast<SizeType>(expected.size());

    std::unique_ptr<rmm::device_buffer> device_values =
      dbcompiler::test::copy_host_to_device(run_values, stream());
    std::unique_ptr<rmm::device_buffer> device_run_ends =
      dbcompiler::test::copy_host_to_device(run_ends, stream());
    dbcompiler::Buffer const decoded =
      dbcompiler::decode_rle<int64_t>(static_cast<SizeType const*>(device_run_ends->data()),
                                      static_cast<int64_t const*>(device_values->data()),
                                      num_runs,
                                      run_ends.back(),
                                      stream(),
                                      mr());

    EXPECT_EQ(read_back<int64_t>(decoded.data(), expected.size(), stream()), expected)
      << num_runs << " runs of " << run_length;
  }
}

TEST_F(RleTest, MaterializingForAGatherMeetsAtTheThresholdAndAgreesOnTheValues)
{
  // 50 runs of four rows behind a position list naming a prefix of the rows: the shape a filter
  // leaves. The strategy depends only on selectivity, whether run values are plain or encoded. 40%
  // of 200 rows is 80, so 79 named rows search the boundaries and 80 decode every row.
  constexpr SizeType num_runs         = 50;
  constexpr SizeType run_length       = 4;
  std::vector<int64_t> const physical = make_runs(num_runs, run_length);

  for (bool const packed_run_values : {false, true}) {
    std::shared_ptr<PositionList> named_by_the_filter;
    auto materialize_for_gather = [&](SizeType named) {
      auto column = std::make_unique<Column>(DataType{DataType::INT64},
                                             static_cast<SizeType>(physical.size()),
                                             encode(physical,
                                                    stream(),
                                                    mr(),
                                                    /*delta_run_ends=*/false,
                                                    /*packed_run_values=*/packed_run_values));
      named_by_the_filter = make_pos_list(first_rows(named), stream(), mr());
      column->reindex(named_by_the_filter);

      dbcompiler::MaterializationPlan const plan = dbcompiler::plan_materialization(
        column->type(),
        column->encoding(),
        dbcompiler::MaterializationTarget{dbcompiler::AccessClass::random,
                                          dbcompiler::RowLayout::positioned},
        "RleTest");
      column->materialize(stream(),
                          mr(),
                          dbcompiler::MaterializationTarget{dbcompiler::AccessClass::random,
                                                            dbcompiler::RowLayout::positioned});
      stream().synchronize();
      // Generated code is compiled against the planned shape before either branch has been chosen,
      // so whichever one ran has to have landed on it.
      EXPECT_EQ(column->encoding(), plan.result);
      return column;
    };

    // Below the threshold the values stay one per run, behind a position list naming those runs.
    std::unique_ptr<Column> searched = materialize_for_gather(79);
    EXPECT_NE(searched->pos_list(), named_by_the_filter);
    EXPECT_EQ(read_back<int64_t>(searched->data(), num_runs, stream()), make_runs(num_runs, 1));
    std::vector<SizeType> expected_run_indices(79);
    for (SizeType row_idx = 0; row_idx < expected_run_indices.size(); ++row_idx) {
      expected_run_indices[row_idx] = row_idx / run_length;
    }
    EXPECT_EQ(read_back<SizeType>(searched->pos_list()->indices(), 79, stream()),
              expected_run_indices);
    EXPECT_EQ(resolved_values(*searched, num_runs, stream()),
              std::vector<int64_t>(physical.begin(), physical.begin() + 79));

    // At it every run is decoded into a value per physical row, which the position list the column
    // came with already names, so that list carries through untouched.
    std::unique_ptr<Column> decoded = materialize_for_gather(80);
    EXPECT_EQ(decoded->pos_list(), named_by_the_filter);
    EXPECT_EQ(decoded->data_size(), physical.size() * sizeof(int64_t));
    EXPECT_EQ(read_back<int64_t>(decoded->data(), physical.size(), stream()), physical);
    EXPECT_EQ(resolved_values(*decoded, static_cast<SizeType>(physical.size()), stream()),
              std::vector<int64_t>(physical.begin(), physical.begin() + 80));
  }
}

TEST_F(RleTest, WholeLinearRleUsesDirectDecodeForRandomAccess)
{
  // This is the Q18 shape: no filter position list and LINEAR run values.
  std::vector<int64_t> const physical = make_runs(50, 4);

  EncodedSequence encoded = encode(physical, stream(), mr());
  SizeType const num_runs = encoded.slot(dbcompiler::rle_node_offset).metadata.rle.num_runs;
  encoded.replace_subtree(
    dbcompiler::rle_run_values_offset,
    dbcompiler::encode_linear(
      static_cast<int64_t const*>(encoded.slot(dbcompiler::rle_run_values_offset).buffer.data()),
      num_runs,
      stream(),
      mr()));
  auto column = std::make_unique<Column>(
    DataType{DataType::INT64}, static_cast<SizeType>(physical.size()), std::move(encoded));
  dbcompiler::MaterializationTarget const target{dbcompiler::AccessClass::random,
                                                 dbcompiler::RowLayout::dense};

  dbcompiler::MaterializationPlan const plan =
    dbcompiler::plan_materialization(column->type(), column->encoding(), target, "RleTest");
  EXPECT_EQ(plan.result, dbcompiler::ColumnEncoding{});

  column->materialize(stream(), mr(), target);
  stream().synchronize();

  EXPECT_EQ(column->encoding(), plan.result);
  EXPECT_EQ(column->pos_list(), nullptr);
  EXPECT_EQ(column->data_size(), physical.size() * sizeof(int64_t));
  EXPECT_EQ(read_back<int64_t>(column->data(), physical.size(), stream()), physical);
}

TEST_F(RleTest, PeelingRefusesATreeWhoseOwnStreamsAreEncoded)
{
  // The peel and the run-oriented probe kernels read both streams as the dense arrays this shape
  // makes them. A FOR-bitpacked boundary stream would be binary-searched as though it were packed
  // integers -- wrong runs, and a search that walks past the packed allocation. The spec makes
  // such a column expressible, so refusing it has to be explicit.
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  EncodedSequence encoded           = encode(values, stream(), mr());

  // Relabel the boundary stream as FOR-bitpacked without touching its bytes: the shape is what is
  // under test, not the payload.
  std::vector<dbcompiler::EncodedSlot> slots;
  slots.reserve(3);
  for (unsigned int offset = 0; offset < 3u; ++offset) {
    slots.push_back(
      dbcompiler::EncodedSlot{dbcompiler::Buffer{encoded.slot(offset).buffer.data(),
                                                 encoded.slot(offset).buffer.size(),
                                                 encoded.slot(offset).buffer.memory_resource()},
                              encoded.slot(offset).metadata});
  }
  EncodedSequence mislabelled{
    dbcompiler::rle_spec(dbcompiler::plain_spec(), dbcompiler::for_bitpack_spec()),
    std::move(slots)};

  auto column = std::make_unique<Column>(
    DataType{DataType::INT64}, static_cast<SizeType>(values.size()), std::move(mislabelled));
  std::vector<SizeType> rows(values.size());
  for (std::size_t row_idx = 0; row_idx < rows.size(); ++row_idx) {
    rows[row_idx] = static_cast<SizeType>(row_idx);
  }
  std::unique_ptr<rmm::device_buffer> device_rows =
    dbcompiler::test::copy_host_to_device(rows, stream());
  stream().synchronize();
  column->reindex(PositionList::borrow(
    static_cast<SizeType const*>(device_rows->data()), static_cast<SizeType>(rows.size()), mr()));

  EXPECT_THROW(
    column->materialize(stream(),
                        mr(),
                        dbcompiler::MaterializationTarget{dbcompiler::AccessClass::random,
                                                          dbcompiler::RowLayout::positioned}),
    dbcompiler::NotImplementedError);
}

TEST_F(RleTest, DeltaBitpackedBoundariesRestoreToThePlainOnes)
{
  // The one encoded child there is. Only the boundary stream changes shape: the run count and the
  // run values are what the plain encoder produces, and stay where they were.
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  auto column = std::make_unique<Column>(DataType{DataType::INT64},
                                         static_cast<SizeType>(values.size()),
                                         encode(values, stream(), mr(), /*delta_run_ends=*/true));

  EncodedSequence const& encoded = column->data_sequence();
  EXPECT_EQ(encoded.spec().serialize(), "rle(plain,delta_bitpack)");
  EXPECT_EQ(encoded.num_slots(), 3u);
  EXPECT_EQ(encoded.slot(dbcompiler::rle_node_offset).metadata.rle.num_runs, 4u);
  EXPECT_EQ(
    read_back<int64_t>(encoded.slot(dbcompiler::rle_run_values_offset).buffer.data(), 4u, stream()),
    (std::vector<int64_t>{7, 9, 4, 9}));
  // Boundaries start at row 0 and the widest gap of {5, 3, 4, 8} needs four unsigned bits.
  dbcompiler::DeltaBitpackMetadata const params =
    encoded.slot(dbcompiler::rle_run_ends_offset).metadata.delta_bitpack;
  EXPECT_EQ(params.base_value_bits, 0u);
  EXPECT_EQ(params.bit_width, 4u);

  void const* const run_values = encoded.slot(dbcompiler::rle_run_values_offset).buffer.data();
  column->materialize(stream(),
                      mr(),
                      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::searchable,
                                                        dbcompiler::RowLayout::dense});
  stream().synchronize();

  // What comes back is an ordinary RLE tree, boundaries and all, and its sibling stream never
  // moved.
  EXPECT_EQ(encoded.spec().serialize(), "rle(plain,plain)");
  EXPECT_EQ(encoded.num_slots(), 3u);
  EXPECT_EQ(encoded.slot(dbcompiler::rle_run_values_offset).buffer.data(), run_values);
  EXPECT_EQ(
    read_back<SizeType>(encoded.slot(dbcompiler::rle_run_ends_offset).buffer.data(), 5u, stream()),
    (std::vector<SizeType>{0, 5, 8, 12, 20}));
}

TEST_F(RleTest, SequentialRunValuesAreRestoredWhereTheyAreRatherThanUnrolledPerRow)
{
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  auto column                       = std::make_unique<Column>(
    DataType{DataType::INT64},
    static_cast<SizeType>(values.size()),
    encode(values, stream(), mr(), /*delta_run_ends=*/false, /*packed_run_values=*/false, true));
  ASSERT_EQ(column->data_spec().serialize(), "rle(delta_bitpack,plain)");
  ASSERT_EQ(column->codec_access_class(), AccessClass::sequential);

  column->materialize(stream(),
                      mr(),
                      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::searchable,
                                                        dbcompiler::RowLayout::dense});
  stream().synchronize();

  EXPECT_EQ(column->data_spec().serialize(), "rle(plain,plain)");
  EXPECT_EQ(column->data_sequence().slot(dbcompiler::rle_node_offset).metadata.rle.num_runs, 4u);
  EXPECT_EQ(
    read_back<int64_t>(
      column->data_sequence().slot(dbcompiler::rle_run_values_offset).buffer.data(), 4u, stream()),
    (std::vector<int64_t>{7, 9, 4, 9}));
}

TEST_F(RleTest, DenseGatherAgreesOnBothSidesOfTheThreshold)
{
  // Seven of 20 rows take the Q21-like binary-search path; eight reach the 40% threshold and take
  // the direct-decode path. Both must gather the same named values into a dense result.
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  std::vector<SizeType> const rows  = {0, 4, 5, 7, 8, 11, 12, 19};

  for (SizeType const named_rows : {SizeType{7}, SizeType{8}}) {
    auto column = std::make_unique<Column>(DataType{DataType::INT64},
                                           static_cast<SizeType>(values.size()),
                                           encode(values,
                                                  stream(),
                                                  mr(),
                                                  /*delta_run_ends=*/true,
                                                  /*packed_run_values=*/true));
    std::vector<SizeType> const selected_rows(rows.begin(), rows.begin() + named_rows);
    std::unique_ptr<rmm::device_buffer> device_rows =
      dbcompiler::test::copy_host_to_device(selected_rows, stream());
    stream().synchronize();
    column->reindex(
      PositionList::borrow(static_cast<SizeType const*>(device_rows->data()), named_rows, mr()));

    column->materialize(stream(),
                        mr(),
                        dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                          dbcompiler::RowLayout::dense});
    stream().synchronize();

    std::vector<int64_t> expected;
    expected.reserve(named_rows);
    for (SizeType const row : selected_rows) {
      expected.push_back(values[row]);
    }
    EXPECT_TRUE(column->data_spec().is_plain());
    EXPECT_EQ(column->pos_list(), nullptr);
    EXPECT_EQ(read_back<int64_t>(column->data(), named_rows, stream()), expected);
  }
}

TEST_F(RleTest, APositionListCannotCarryAMultiNodeEncoding)
{
  // A position list is given one layout slot, so a tree's other nodes would be dropped at launch.
  std::vector<int64_t> const values(64, 5);
  EXPECT_THROW((void)PositionList::from_encoded(encode(values, stream(), mr()), 64),
               dbcompiler::NotImplementedError);
}

TEST_F(RleTest, PeelingRunValuesOutMovesTheirBufferRatherThanCopyingIt)
{
  // Below the direct-decode threshold, reaching `random` keeps the run values behind a run-index
  // position list. The same value buffer must carry through, avoiding an unnecessary allocation
  // and copy for selective consumers.
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  EncodedSequence encoded           = encode(values, stream(), mr());
  void const* const run_values      = encoded.slot(dbcompiler::rle_run_values_offset).buffer.data();

  auto column = std::make_unique<Column>(
    DataType{DataType::INT64}, static_cast<SizeType>(values.size()), std::move(encoded));
  // Seven of twenty rows is below the 40% threshold and includes every run and the final row.
  std::vector<SizeType> const selected_rows = {0, 4, 5, 7, 8, 12, 19};
  column->reindex(make_pos_list(selected_rows, stream(), mr()));

  column->materialize(stream(),
                      mr(),
                      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::random,
                                                        dbcompiler::RowLayout::positioned});
  stream().synchronize();

  EXPECT_TRUE(column->data_spec().is_plain());
  EXPECT_EQ(column->data_sequence().num_slots(), 1u);
  EXPECT_EQ(column->data(), run_values);
  EXPECT_TRUE(column->owns_data());

  // The position list now indexes runs, so resolving it reproduces the selected values.
  column->materialize(stream(),
                      mr(),
                      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                        dbcompiler::RowLayout::dense});
  stream().synchronize();
  EXPECT_EQ(column->pos_list(), nullptr);
  EXPECT_EQ(column->num_rows(), selected_rows.size());
  EXPECT_EQ(read_back<int64_t>(column->data(), selected_rows.size(), stream()),
            (std::vector<int64_t>{7, 7, 9, 9, 4, 9, 9}));
}

/**
 * Walks one column through each stopping point of the ladder, which RLE with delta boundaries is
 * the only shape to reach by three different rewrites.
 *
 * Generated code is compiled against the planned shape and then run over what the runtime actually
 * built, so a plan that disagrees with the rewrite is a kernel reading a buffer that is not there.
 */
class RleTargetTest : public dbcompiler::test::TestWithRmm,
                      public testing::WithParamInterface<dbcompiler::MaterializationTarget> {};

TEST_P(RleTargetTest, ThePredictedShapeIsTheShapeMaterializeLeavesBehind)
{
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  auto column = std::make_unique<Column>(DataType{DataType::INT64},
                                         static_cast<SizeType>(values.size()),
                                         encode(values, stream(), mr(), /*delta_run_ends=*/true));
  std::vector<SizeType> const rows = {0, 4, 5, 7, 8, 11, 12, 19};
  std::unique_ptr<rmm::device_buffer> device_rows =
    dbcompiler::test::copy_host_to_device(rows, stream());
  stream().synchronize();
  column->reindex(PositionList::borrow(
    static_cast<SizeType const*>(device_rows->data()), static_cast<SizeType>(rows.size()), mr()));

  dbcompiler::MaterializationPlan const plan = dbcompiler::plan_materialization(
    column->type(), column->encoding(), GetParam(), "RleTargetTest");

  column->materialize(stream(), mr(), GetParam());
  stream().synchronize();

  EXPECT_EQ(column->encoding(), plan.result);

  // Whatever the stopping point rewrote, the rows the column stands for are still the same ones.
  column->materialize(stream(),
                      mr(),
                      dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                        dbcompiler::RowLayout::dense});
  stream().synchronize();
  EXPECT_EQ(read_back<int64_t>(column->data(), rows.size(), stream()),
            (std::vector<int64_t>{7, 7, 9, 9, 4, 4, 9, 9}));
}

INSTANTIATE_TEST_SUITE_P(
  EveryStoppingPoint,
  RleTargetTest,
  testing::Values(dbcompiler::MaterializationTarget{dbcompiler::AccessClass::searchable,
                                                    dbcompiler::RowLayout::positioned},
                  dbcompiler::MaterializationTarget{dbcompiler::AccessClass::random,
                                                    dbcompiler::RowLayout::positioned},
                  dbcompiler::MaterializationTarget{dbcompiler::AccessClass::plain,
                                                    dbcompiler::RowLayout::dense}));

}  // namespace
