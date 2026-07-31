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
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/table/buffer.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

namespace {

using dbcompiler::Buffer;
using dbcompiler::CodecKind;
using dbcompiler::CodecSpec;
using dbcompiler::CompressionMetadata;
using dbcompiler::EncodedSequence;
using dbcompiler::EncodedSlot;
using dbcompiler::for_bitpack_spec;
using dbcompiler::make_leaf_sequence;
using dbcompiler::plain_spec;
using dbcompiler::rle_spec;

class EncodedSequenceTest : public dbcompiler::test::TestWithRmm {};

/// An owning device buffer holding `values`.
Buffer device_buffer(std::vector<int64_t> const& values, rmm::cuda_stream_view stream)
{
  Buffer buffer{dbcompiler::test::copy_host_to_device(values, stream)};
  stream.synchronize();
  return buffer;
}

std::vector<int64_t> read_back(Buffer const& buffer, rmm::cuda_stream_view stream)
{
  std::vector<int64_t> host(buffer.size() / sizeof(int64_t));
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    host.data(), buffer.data(), buffer.size(), cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();
  return host;
}

/**
 * @brief A three-slot RLE sequence: the interior node, FOR-bitpacked run values, plain run ends.
 *
 * The buffers hold arbitrary bytes; these tests are about the slot-to-node correspondence, which is
 * what everything downstream indexes with.
 */
EncodedSequence make_rle_sequence(rmm::cuda_stream_view stream)
{
  std::vector<EncodedSlot> slots;
  // The interior node holds the run count and no payload of its own.
  slots.push_back(EncodedSlot{Buffer{}, CompressionMetadata{.rle = {3}}});
  slots.push_back(
    EncodedSlot{device_buffer({10, 20, 30}, stream), CompressionMetadata{.packed = {10, 5}}});
  slots.push_back(EncodedSlot{device_buffer({0, 4, 9, 11}, stream), CompressionMetadata{}});
  return EncodedSequence{rle_spec(for_bitpack_spec(), plain_spec()), std::move(slots)};
}

TEST_F(EncodedSequenceTest, ABufferAloneIsAnUnencodedSingleSlotSequence)
{
  Buffer buffer            = device_buffer({1, 2, 3}, stream());
  void const* const data   = buffer.data();
  EncodedSequence sequence = std::move(buffer);  // The implicit conversion is the point.

  EXPECT_FALSE(sequence.empty());
  EXPECT_TRUE(sequence.spec().is_plain());
  EXPECT_EQ(sequence.num_slots(), 1u);
  EXPECT_EQ(sequence.slot(0).buffer.data(), data);
}

TEST_F(EncodedSequenceTest, SlotsAreAddressedByTheirNodesPreorderOffset)
{
  EncodedSequence sequence = make_rle_sequence(stream());
  EXPECT_EQ(sequence.num_slots(), 3u);
  EXPECT_EQ(sequence.num_slots(), sequence.spec().num_nodes());

  // Slot 0 is the interior node: no payload, and the run count that is not in the spec.
  EXPECT_TRUE(sequence.slot(0).buffer.empty());
  EXPECT_EQ(sequence.slot(0).metadata.rle.num_runs, 3u);
  // Slot 1 is the run values, carrying the FOR reference and width the spec deliberately omits.
  EXPECT_EQ(sequence.spec().node_at(1).kind(), CodecKind::for_bitpack);
  EXPECT_EQ(sequence.slot(1).metadata.packed.min_val, 10);
  EXPECT_EQ(sequence.slot(1).metadata.packed.bit_width, 5u);
  // Slot 2 is the run ends.
  EXPECT_EQ(sequence.spec().node_at(2).kind(), CodecKind::plain);
  EXPECT_EQ(read_back(sequence.slot(2).buffer, stream()), (std::vector<int64_t>{0, 4, 9, 11}));

  EXPECT_THROW((void)sequence.slot(3), dbcompiler::LogicError);
}

TEST_F(EncodedSequenceTest, ThereMustBeExactlyOneSlotPerSpecNode)
{
  std::vector<EncodedSlot> one_slot;
  one_slot.push_back(EncodedSlot{Buffer{}, CompressionMetadata{}});
  EXPECT_THROW((void)EncodedSequence(rle_spec(plain_spec(), plain_spec()), std::move(one_slot)),
               dbcompiler::LogicError);

  std::vector<EncodedSlot> two_slots;
  two_slots.push_back(EncodedSlot{Buffer{}, CompressionMetadata{}});
  two_slots.push_back(EncodedSlot{Buffer{}, CompressionMetadata{}});
  EXPECT_THROW((void)EncodedSequence(plain_spec(), std::move(two_slots)), dbcompiler::LogicError);

  EXPECT_THROW((void)EncodedSequence(nullptr, {}), dbcompiler::LogicError);
}

TEST_F(EncodedSequenceTest, TheSpecMustBeTheRootOfItsTree)
{
  // A node numbered from the middle of a tree would make every slot index off by its offset.
  std::shared_ptr<CodecSpec const> tree     = rle_spec(plain_spec(), plain_spec());
  std::shared_ptr<CodecSpec const> run_ends = std::get<dbcompiler::RleSpec>(tree->node()).run_ends;
  ASSERT_EQ(run_ends->preorder_offset(), 2u);

  std::vector<EncodedSlot> slots;
  slots.push_back(EncodedSlot{Buffer{}, CompressionMetadata{}});
  EXPECT_THROW((void)EncodedSequence(run_ends, std::move(slots)), dbcompiler::LogicError);
}

TEST_F(EncodedSequenceTest, ReleasingASubtreeMovesItsBuffersInsteadOfCopyingThem)
{
  // The RLE peel: the run values become the whole value stream, still FOR-bitpacked, still the
  // same allocation. A peel that decoded into a fresh buffer would cost a copy per materialize.
  EncodedSequence sequence     = make_rle_sequence(stream());
  void const* const values     = sequence.slot(1).buffer.data();
  CompressionMetadata const md = sequence.slot(1).metadata;

  EncodedSequence run_values = sequence.release_subtree(1);
  EXPECT_EQ(run_values.num_slots(), 1u);
  EXPECT_EQ(run_values.spec().kind(), CodecKind::for_bitpack);
  EXPECT_EQ(run_values.spec().preorder_offset(), 0u);
  EXPECT_EQ(run_values.slot(0).buffer.data(), values);
  EXPECT_TRUE(run_values.slot(0).buffer.owns());
  EXPECT_EQ(run_values.slot(0).metadata.packed.bit_width, md.packed.bit_width);

  // The sequence the subtree came out of is consumed, not left half-populated.
  EXPECT_TRUE(sequence.empty());
  EXPECT_EQ(sequence.num_slots(), 0u);
  EXPECT_THROW((void)sequence.spec(), dbcompiler::LogicError);
}

TEST_F(EncodedSequenceTest, ReleasingANestedSubtreeRenumbersItAndKeepsItsSlotsInOrder)
{
  std::vector<EncodedSlot> slots;
  slots.push_back(EncodedSlot{Buffer{}, CompressionMetadata{.rle = {2}}});  // outer node
  slots.push_back(EncodedSlot{Buffer{}, CompressionMetadata{.rle = {5}}});  // inner node
  slots.push_back(
    EncodedSlot{device_buffer({7}, stream()), CompressionMetadata{}});  // inner values
  slots.push_back(EncodedSlot{device_buffer({8}, stream()), CompressionMetadata{}});  // inner ends
  slots.push_back(EncodedSlot{device_buffer({9}, stream()), CompressionMetadata{}});  // outer ends
  EncodedSequence sequence{rle_spec(rle_spec(plain_spec(), plain_spec()), plain_spec()),
                           std::move(slots)};
  void const* const inner_values = sequence.slot(2).buffer.data();
  void const* const inner_ends   = sequence.slot(3).buffer.data();

  EncodedSequence inner = sequence.release_subtree(1);
  EXPECT_EQ(inner.spec().serialize(), "rle(plain,plain)");
  EXPECT_EQ(inner.num_slots(), 3u);
  EXPECT_EQ(inner.slot(0).metadata.rle.num_runs, 5u);
  EXPECT_EQ(inner.slot(1).buffer.data(), inner_values);
  EXPECT_EQ(inner.slot(2).buffer.data(), inner_ends);
}

TEST_F(EncodedSequenceTest, ReleasingTheRootYieldsTheWholeSequence)
{
  EncodedSequence sequence = make_rle_sequence(stream());
  void const* const ends   = sequence.slot(2).buffer.data();

  EncodedSequence whole = sequence.release_subtree(0);
  EXPECT_EQ(whole.num_slots(), 3u);
  EXPECT_EQ(whole.slot(2).buffer.data(), ends);
  EXPECT_TRUE(sequence.empty());
}

TEST_F(EncodedSequenceTest, ReleasingRejectsOffsetsThatNameNoNode)
{
  EncodedSequence sequence = make_rle_sequence(stream());
  EXPECT_THROW((void)sequence.release_subtree(3), dbcompiler::LogicError);
  EXPECT_FALSE(sequence.empty());  // A rejected release leaves the sequence intact.

  EncodedSequence empty;
  EXPECT_THROW((void)empty.release_subtree(0), dbcompiler::LogicError);
}

TEST_F(EncodedSequenceTest, ReplacingANestedSubtreeRenumbersAroundItAndLeavesSiblingsAlone)
{
  // The decode-in-place shape: one stream of a tree is swapped for another encoding of the same
  // elements, here an inner RLE subtree for a single plain leaf, and the rest of the tree stands.
  std::vector<EncodedSlot> slots;
  slots.push_back(EncodedSlot{Buffer{}, CompressionMetadata{.rle = {2}}});  // outer node
  slots.push_back(EncodedSlot{Buffer{}, CompressionMetadata{.rle = {5}}});  // inner node
  slots.push_back(
    EncodedSlot{device_buffer({7}, stream()), CompressionMetadata{}});  // inner values
  slots.push_back(EncodedSlot{device_buffer({8}, stream()), CompressionMetadata{}});  // inner ends
  slots.push_back(EncodedSlot{device_buffer({9}, stream()), CompressionMetadata{}});  // outer ends
  EncodedSequence sequence{rle_spec(rle_spec(plain_spec(), plain_spec()), plain_spec()),
                           std::move(slots)};
  void const* const outer_ends = sequence.slot(4).buffer.data();

  Buffer replacement_buffer     = device_buffer({70, 71, 72}, stream());
  void const* const replacement = replacement_buffer.data();
  sequence.replace_subtree(
    1,
    make_leaf_sequence(
      for_bitpack_spec(), std::move(replacement_buffer), CompressionMetadata{.packed = {70, 2}}));

  // Three nodes became one, so the shape shrank and what followed the replacement moved up with it.
  EXPECT_EQ(sequence.spec().serialize(), "rle(for_bitpack,plain)");
  EXPECT_EQ(sequence.num_slots(), 3u);
  EXPECT_EQ(sequence.spec().node_at(2).kind(), CodecKind::plain);
  EXPECT_EQ(sequence.slot(0).metadata.rle.num_runs, 2u);
  // The replacement's payload was moved in, and the untouched sibling is the same allocation.
  EXPECT_EQ(sequence.slot(1).buffer.data(), replacement);
  EXPECT_EQ(sequence.slot(1).metadata.packed.bit_width, 2u);
  EXPECT_EQ(sequence.slot(2).buffer.data(), outer_ends);
  EXPECT_EQ(read_back(sequence.slot(2).buffer, stream()), (std::vector<int64_t>{9}));
}

TEST_F(EncodedSequenceTest, ReplacingRejectsOffsetsThatNameNoNode)
{
  EncodedSequence sequence = make_rle_sequence(stream());
  EXPECT_THROW(sequence.replace_subtree(3, device_buffer({1}, stream())), dbcompiler::LogicError);
  EXPECT_THROW(sequence.replace_subtree(0, EncodedSequence{}), dbcompiler::LogicError);
  EXPECT_EQ(sequence.num_slots(), 3u);  // A rejected replacement leaves the sequence intact.

  EncodedSequence empty;
  EXPECT_THROW(empty.replace_subtree(0, device_buffer({1}, stream())), dbcompiler::LogicError);
}

TEST_F(EncodedSequenceTest, CopyingDuplicatesEveryPayloadAndSharesTheShape)
{
  EncodedSequence sequence = make_rle_sequence(stream());
  EncodedSequence copy     = sequence.copy(stream(), mr());

  EXPECT_EQ(copy.spec_ptr().get(), sequence.spec_ptr().get());
  EXPECT_EQ(copy.num_slots(), sequence.num_slots());
  // The interior node has nothing to copy and keeps its parameters.
  EXPECT_TRUE(copy.slot(0).buffer.empty());
  EXPECT_EQ(copy.slot(0).metadata.rle.num_runs, 3u);
  // The leaves are new allocations holding the same bytes.
  EXPECT_NE(copy.slot(1).buffer.data(), sequence.slot(1).buffer.data());
  EXPECT_TRUE(copy.slot(1).buffer.owns());
  EXPECT_EQ(copy.slot(1).metadata.packed.min_val, sequence.slot(1).metadata.packed.min_val);
  EXPECT_EQ(read_back(copy.slot(2).buffer, stream()), read_back(sequence.slot(2).buffer, stream()));
}

TEST_F(EncodedSequenceTest, AnEmptySequenceHoldsNoShapeAtAll)
{
  EncodedSequence empty;
  EXPECT_TRUE(empty.empty());
  EXPECT_EQ(empty.num_slots(), 0u);
  EXPECT_EQ(empty.spec_ptr(), nullptr);
  EXPECT_THROW((void)empty.spec(), dbcompiler::LogicError);
  EXPECT_TRUE(empty.copy(stream(), mr()).empty());
}

TEST_F(EncodedSequenceTest, MovedFromSequencesAreEmpty)
{
  EncodedSequence sequence = make_rle_sequence(stream());
  EncodedSequence moved    = std::move(sequence);
  EXPECT_TRUE(sequence.empty());  // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(sequence.num_slots(), 0u);

  EncodedSequence assigned;
  assigned = std::move(moved);
  EXPECT_EQ(assigned.num_slots(), 3u);
  EXPECT_TRUE(moved.empty());  // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(moved.num_slots(), 0u);
}

TEST_F(EncodedSequenceTest, ALeafSequenceNeedsALeafSpec)
{
  EncodedSequence leaf = make_leaf_sequence(
    for_bitpack_spec(), device_buffer({1, 2}, stream()), CompressionMetadata{.packed = {-4, 12}});
  EXPECT_EQ(leaf.num_slots(), 1u);
  EXPECT_EQ(leaf.slot(0).metadata.packed.min_val, -4);

  EXPECT_THROW(
    (void)make_leaf_sequence(rle_spec(plain_spec(), plain_spec()), Buffer{}, CompressionMetadata{}),
    dbcompiler::LogicError);
}

}  // namespace
