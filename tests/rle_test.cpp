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
#include <dbcompiler/compression/materialization_plan.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/compression/for_bitpack.hpp>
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
                       bool delta_run_ends        = false,
                       bool packed_run_values = false,
                       bool delta_run_values      = false)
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

TEST_F(RleTest, EncodingProducesTwoStreamsUnderOneInteriorNode)
{
  // Four runs: 7x5 | 9x3 | 4x4 | 9x8. Run values repeat across runs; only adjacency makes a run.
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  EncodedSequence const encoded     = encode(values, stream(), mr());

  EXPECT_EQ(encoded.spec().serialize(), "rle(plain,plain)");
  EXPECT_EQ(encoded.num_slots(), 3u);

  // The interior node carries the run count and no payload of its own.
  EXPECT_EQ(encoded.slot(dbcompiler::rle_node_offset).metadata.rle.num_runs, 4u);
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

  EXPECT_THROW(column->materialize(stream(), mr(), AccessClass::random),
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
  column->materialize(stream(), mr(), AccessClass::searchable);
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
    encode(
      values, stream(), mr(), /*delta_run_ends=*/false, /*packed_run_values=*/false, true));
  ASSERT_EQ(column->data_spec().serialize(), "rle(delta_bitpack,plain)");
  ASSERT_EQ(column->access_class(), AccessClass::sequential);

  column->materialize(stream(), mr(), AccessClass::searchable);
  stream().synchronize();

  EXPECT_EQ(column->data_spec().serialize(), "rle(plain,plain)");
  EXPECT_EQ(column->data_sequence().slot(dbcompiler::rle_node_offset).metadata.rle.num_runs, 4u);
  EXPECT_EQ(
    read_back<int64_t>(
      column->data_sequence().slot(dbcompiler::rle_run_values_offset).buffer.data(), 4u, stream()),
    (std::vector<int64_t>{7, 9, 4, 9}));
}

TEST_F(RleTest, AColumnWithPackedRleStreamsMaterializesLikeAnyOther)
{
  // The Q21 path: both child streams stay packed until the first thing that needs a run, which for
  // a reindexed column is the binary search inside the peel. Whichever codec each child carries,
  // the rows that come out are the same.
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  auto column = std::make_unique<Column>(DataType{DataType::INT64},
                                         static_cast<SizeType>(values.size()),
                                         encode(values,
                                                stream(),
                                                mr(),
                                                /*delta_run_ends=*/true,
                                                /*packed_run_values=*/true));

  std::vector<SizeType> const rows = {0, 4, 5, 7, 8, 11, 12, 19};
  std::unique_ptr<rmm::device_buffer> device_rows =
    dbcompiler::test::copy_host_to_device(rows, stream());
  stream().synchronize();
  column->reindex(PositionList::borrow(
    static_cast<SizeType const*>(device_rows->data()), static_cast<SizeType>(rows.size()), mr()));

  column->materialize(stream(), mr(), AccessClass::plain);
  stream().synchronize();

  EXPECT_TRUE(column->data_spec().is_plain());
  EXPECT_EQ(column->pos_list(), nullptr);
  EXPECT_EQ(read_back<int64_t>(column->data(), rows.size(), stream()),
            (std::vector<int64_t>{7, 7, 9, 9, 4, 4, 9, 9}));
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
  // Reaching `random` turns an RLE column into its run values behind a run-index position list.
  // Nothing is decoded and nothing is allocated for the values: the same buffer carries through. A
  // peel that decoded into a fresh buffer would add a full-column allocation and copy to every
  // materialize of a Q21-RLE chunk, and only a wall-time regression would show it.
  std::vector<int64_t> const values = {7, 7, 7, 7, 7, 9, 9, 9, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9, 9, 9};
  EncodedSequence encoded           = encode(values, stream(), mr());
  void const* const run_values      = encoded.slot(dbcompiler::rle_run_values_offset).buffer.data();

  auto column = std::make_unique<Column>(
    DataType{DataType::INT64}, static_cast<SizeType>(values.size()), std::move(encoded));
  // Every row, in order: the peel is about representation, not about which rows survive.
  std::vector<SizeType> rows(values.size());
  for (std::size_t row_idx = 0; row_idx < rows.size(); ++row_idx) {
    rows[row_idx] = static_cast<SizeType>(row_idx);
  }
  std::unique_ptr<rmm::device_buffer> device_rows =
    dbcompiler::test::copy_host_to_device(rows, stream());
  stream().synchronize();
  column->reindex(PositionList::borrow(
    static_cast<SizeType const*>(device_rows->data()), static_cast<SizeType>(rows.size()), mr()));

  column->materialize(stream(), mr(), AccessClass::random);
  stream().synchronize();

  EXPECT_TRUE(column->data_spec().is_plain());
  EXPECT_EQ(column->data_sequence().num_slots(), 1u);
  EXPECT_EQ(column->data(), run_values);
  EXPECT_TRUE(column->owns_data());

  // The position list now indexes runs, so resolving it reproduces the original values.
  column->materialize(stream(), mr(), AccessClass::plain);
  stream().synchronize();
  EXPECT_EQ(column->pos_list(), nullptr);
  EXPECT_EQ(read_back<int64_t>(column->data(), values.size(), stream()), values);
}

/**
 * Walks one column through each stopping point of the ladder, which RLE with delta boundaries is
 * the only shape to reach by three different rewrites.
 *
 * Generated code is compiled against the planned shape and then run over what the runtime actually
 * built, so a plan that disagrees with the rewrite is a kernel reading a buffer that is not there.
 */
class RleTargetTest : public dbcompiler::test::TestWithRmm,
                      public testing::WithParamInterface<AccessClass> {};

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
  column->materialize(stream(), mr(), AccessClass::plain);
  stream().synchronize();
  EXPECT_EQ(read_back<int64_t>(column->data(), rows.size(), stream()),
            (std::vector<int64_t>{7, 7, 9, 9, 4, 4, 9, 9}));
}

INSTANTIATE_TEST_SUITE_P(EveryStoppingPoint,
                         RleTargetTest,
                         testing::Values(AccessClass::searchable,
                                         AccessClass::random,
                                         AccessClass::plain));

}  // namespace
