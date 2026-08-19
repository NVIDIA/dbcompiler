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

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/error.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <string_view>
#include <variant>

namespace {

using dbcompiler::AccessClass;
using dbcompiler::CodecKind;
using dbcompiler::CodecSpec;
using dbcompiler::delta_bitpack_spec;
using dbcompiler::for_bitpack_spec;
using dbcompiler::parse_codec_spec;
using dbcompiler::plain_spec;
using dbcompiler::rle_spec;
using dbcompiler::RleSpec;

/// The children of an RLE node, which is the only interior node there is.
RleSpec const& rle_children(CodecSpec const& spec) { return std::get<RleSpec>(spec.node()); }

TEST(CodecSpecTest, ALeafIsOneNodeNumberedFromZero)
{
  EXPECT_EQ(plain_spec()->kind(), CodecKind::plain);
  EXPECT_EQ(plain_spec()->num_nodes(), 1u);
  EXPECT_EQ(plain_spec()->preorder_offset(), 0u);
  EXPECT_EQ(for_bitpack_spec()->kind(), CodecKind::for_bitpack);
  EXPECT_EQ(for_bitpack_spec()->num_nodes(), 1u);
  EXPECT_EQ(delta_bitpack_spec()->kind(), CodecKind::delta_bitpack);
  EXPECT_EQ(delta_bitpack_spec()->num_nodes(), 1u);
}

TEST(CodecSpecTest, OnlyALoneUnencodedLeafIsPlain)
{
  EXPECT_TRUE(plain_spec()->is_plain());
  EXPECT_FALSE(for_bitpack_spec()->is_plain());
  EXPECT_FALSE(rle_spec(plain_spec(), plain_spec())->is_plain());
}

TEST(CodecSpecTest, AnRleNodeNumbersItsChildrenInDepthFirstPreorder)
{
  // The worked example's shape: the interior node, then run values, then run ends.
  std::shared_ptr<CodecSpec const> spec = rle_spec(for_bitpack_spec(), plain_spec());
  EXPECT_EQ(spec->preorder_offset(), 0u);
  EXPECT_EQ(spec->num_nodes(), 3u);

  RleSpec const& children = rle_children(*spec);
  EXPECT_EQ(children.run_values->preorder_offset(), 1u);
  EXPECT_EQ(children.run_ends->preorder_offset(), 2u);
  EXPECT_EQ(&spec->node_at(0), spec.get());
  EXPECT_EQ(&spec->node_at(1), children.run_values.get());
  EXPECT_EQ(&spec->node_at(2), children.run_ends.get());
}

TEST(CodecSpecTest, ASubtreeShiftsEveryNodeAfterIt)
{
  // rle(rle(plain,for_bitpack),plain): the nested run-values subtree spans offsets 1..3, so the
  // outer run ends land at 4 rather than at 2.
  std::shared_ptr<CodecSpec const> spec =
    rle_spec(rle_spec(plain_spec(), for_bitpack_spec()), plain_spec());
  EXPECT_EQ(spec->num_nodes(), 5u);

  RleSpec const& children = rle_children(*spec);
  EXPECT_EQ(children.run_values->preorder_offset(), 1u);
  EXPECT_EQ(children.run_values->num_nodes(), 3u);
  EXPECT_EQ(children.run_ends->preorder_offset(), 4u);
  EXPECT_EQ(children.run_ends->num_nodes(), 1u);

  // node_at walks into the nested subtree, whose own children are numbered within the whole tree.
  EXPECT_EQ(spec->node_at(1).kind(), CodecKind::rle);
  EXPECT_EQ(spec->node_at(2).kind(), CodecKind::plain);
  EXPECT_EQ(spec->node_at(3).kind(), CodecKind::for_bitpack);
  EXPECT_EQ(spec->node_at(4).kind(), CodecKind::plain);
}

TEST(CodecSpecTest, ReusingASpecAsAChildLeavesItUnchanged)
{
  // Specs are immutable and shared, so building a tree out of one must not renumber it: the
  // shared plain leaf is still a tree of its own numbered from zero afterwards.
  std::shared_ptr<CodecSpec const> plain = plain_spec();
  std::shared_ptr<CodecSpec const> spec  = rle_spec(plain, plain);
  EXPECT_EQ(plain->preorder_offset(), 0u);
  EXPECT_EQ(rle_children(*spec).run_values->preorder_offset(), 1u);
  EXPECT_EQ(rle_children(*spec).run_ends->preorder_offset(), 2u);
}

TEST(CodecSpecTest, AChildAlreadyNumberedForItsPlaceIsSharedRatherThanCloned)
{
  std::shared_ptr<CodecSpec const> tree = rle_spec(plain_spec(), plain_spec());
  // Numbered 1, which is exactly where a fresh RLE node puts its run values.
  std::shared_ptr<CodecSpec const> run_values = rle_children(*tree).run_values;
  std::shared_ptr<CodecSpec const> other      = rle_spec(run_values, plain_spec());
  EXPECT_EQ(rle_children(*other).run_values.get(), run_values.get());
}

TEST(CodecSpecTest, SerializationIsCanonical)
{
  EXPECT_EQ(plain_spec()->serialize(), "plain");
  EXPECT_EQ(for_bitpack_spec()->serialize(), "for_bitpack");
  EXPECT_EQ(delta_bitpack_spec()->serialize(), "delta_bitpack");
  EXPECT_EQ(rle_spec(for_bitpack_spec(), plain_spec())->serialize(), "rle(for_bitpack,plain)");
  EXPECT_EQ(rle_spec(plain_spec(), delta_bitpack_spec())->serialize(), "rle(plain,delta_bitpack)");
  EXPECT_EQ(rle_spec(rle_spec(plain_spec(), plain_spec()), for_bitpack_spec())->serialize(),
            "rle(rle(plain,plain),for_bitpack)");

  // Independently built trees of one shape produce one cache key...
  EXPECT_EQ(rle_spec(for_bitpack_spec(), plain_spec())->serialize(),
            rle_spec(for_bitpack_spec(), plain_spec())->serialize());
  // ...and the children are roles, not a set, so swapping them is a different shape.
  EXPECT_NE(rle_spec(for_bitpack_spec(), plain_spec())->serialize(),
            rle_spec(plain_spec(), for_bitpack_spec())->serialize());
}

TEST(CodecSpecTest, ParsingIsTheInverseOfSerializing)
{
  for (std::string_view const text : {"plain",
                                      "for_bitpack",
                                      "delta_bitpack",
                                      "linear",
                                      "rle(rle(linear,plain),delta_bitpack)"}) {
    SCOPED_TRACE(text);
    EXPECT_EQ(parse_codec_spec(text)->serialize(), text);
  }
}

TEST(CodecSpecTest, ParsingRejectsAnythingButACanonicalSerialization)
{
  for (std::string_view const text :
       {"", "plain ", "unknown", "rle(plain)", "rle(plain,)", "rle(plain,plain"}) {
    SCOPED_TRACE(text);
    EXPECT_THROW((void)parse_codec_spec(text), dbcompiler::LogicError);
  }
}

TEST(CodecSpecTest, LeavesAreRandomAccess)
{
  EXPECT_EQ(plain_spec()->access_class(), AccessClass::random);
  EXPECT_EQ(for_bitpack_spec()->access_class(), AccessClass::random);
}

TEST(CodecSpecTest, DeltaBitpackIsSequential)
{
  EXPECT_EQ(delta_bitpack_spec()->access_class(), AccessClass::sequential);
  // Delta-bitpacked boundaries leave nothing to binary-search, so the RLE node above them is
  // sequential too -- which is why they are restored before a lookup rather than read in place.
  EXPECT_EQ(rle_spec(plain_spec(), delta_bitpack_spec())->access_class(), AccessClass::sequential);
  // On the other side the boundary search survives, but reaching the run's value still does not.
  EXPECT_EQ(rle_spec(delta_bitpack_spec(), plain_spec())->access_class(), AccessClass::sequential);
}

TEST(CodecSpecTest, RleIsSearchableWhenItsRunEndsAreRandomAccess)
{
  EXPECT_EQ(rle_spec(plain_spec(), plain_spec())->access_class(), AccessClass::searchable);
  // The worked example: FOR-bitpacked run values keep the binary search intact.
  EXPECT_EQ(rle_spec(for_bitpack_spec(), plain_spec())->access_class(), AccessClass::searchable);
  // Reaching the run's value costs a search of its own, which is no worse than the outer search.
  EXPECT_EQ(rle_spec(rle_spec(plain_spec(), plain_spec()), plain_spec())->access_class(),
            AccessClass::searchable);
}

TEST(CodecSpecTest, RleIsSequentialWhenItsRunEndsAreNotRandomAccess)
{
  // Nothing can binary-search run ends that are themselves only searchable, so the row's run
  // cannot be found without walking.
  std::shared_ptr<CodecSpec const> spec =
    rle_spec(plain_spec(), rle_spec(plain_spec(), plain_spec()));
  EXPECT_EQ(spec->access_class(), AccessClass::sequential);
}

TEST(CodecSpecTest, SubtreeRenumbersFromZeroAndKeepsItsShape)
{
  std::shared_ptr<CodecSpec const> spec =
    rle_spec(rle_spec(plain_spec(), for_bitpack_spec()), plain_spec());

  // A leaf taken out of the middle.
  std::shared_ptr<CodecSpec const> packed = CodecSpec::subtree(spec, 3);
  EXPECT_EQ(packed->preorder_offset(), 0u);
  EXPECT_EQ(packed->num_nodes(), 1u);
  EXPECT_EQ(packed->serialize(), "for_bitpack");

  // An interior subtree: renumbered from zero, and its own children with it.
  std::shared_ptr<CodecSpec const> inner = CodecSpec::subtree(spec, 1);
  EXPECT_EQ(inner->preorder_offset(), 0u);
  EXPECT_EQ(inner->num_nodes(), 3u);
  EXPECT_EQ(inner->serialize(), "rle(plain,for_bitpack)");
  EXPECT_EQ(rle_children(*inner).run_values->preorder_offset(), 1u);
  EXPECT_EQ(rle_children(*inner).run_ends->preorder_offset(), 2u);

  // The whole tree is already a tree of its own and comes back untouched.
  EXPECT_EQ(CodecSpec::subtree(spec, 0).get(), spec.get());
  // Taking a subtree does not disturb the tree it came from.
  EXPECT_EQ(spec->num_nodes(), 5u);
  EXPECT_EQ(spec->node_at(3).preorder_offset(), 3u);
}

TEST(CodecSpecTest, OffsetsOutsideTheTreeAreRejected)
{
  std::shared_ptr<CodecSpec const> spec = rle_spec(plain_spec(), plain_spec());
  EXPECT_THROW((void)spec->node_at(3), dbcompiler::LogicError);
  EXPECT_THROW((void)CodecSpec::subtree(spec, 3), dbcompiler::LogicError);
  EXPECT_THROW((void)plain_spec()->node_at(1), dbcompiler::LogicError);
  // A subtree is asked for offsets in its own numbering, not offsets relative to itself.
  EXPECT_THROW((void)rle_children(*spec).run_ends->node_at(0), dbcompiler::LogicError);
}

TEST(CodecSpecTest, AnRleNodeRequiresBothChildren)
{
  EXPECT_THROW((void)rle_spec(nullptr, plain_spec()), dbcompiler::LogicError);
  EXPECT_THROW((void)rle_spec(plain_spec(), nullptr), dbcompiler::LogicError);
}

}  // namespace
