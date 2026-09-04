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
#include <dbcompiler/compression/materialization_plan.hpp>
#include <dbcompiler/error.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <string_view>
#include <variant>
#include <vector>

namespace {

using dbcompiler::AccessClass;
using dbcompiler::CodecAccessAction;
using dbcompiler::CodecKind;
using dbcompiler::CodecSpec;
using dbcompiler::ColumnEncoding;
using dbcompiler::DataType;
using dbcompiler::delta_bitpack_spec;
using dbcompiler::for_bitpack_spec;
using dbcompiler::linear_spec;
using dbcompiler::MaterializationPlan;
using dbcompiler::MaterializationTarget;
using dbcompiler::parse_codec_spec;
using dbcompiler::plain_spec;
using dbcompiler::plan_materialization;
using dbcompiler::rle_spec;
using dbcompiler::RleSpec;
using dbcompiler::RowLayout;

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

TEST(CodecSpecTest, LeavesAreRandomAccessExceptAPlainOne)
{
  EXPECT_EQ(plain_spec()->access_class(), AccessClass::plain);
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

TEST(MaterializationPlanTest, CodecAccessAndRowLayoutAreIndependent)
{
  ColumnEncoding const positioned_plain{plain_spec(), true, plain_spec()};
  EXPECT_EQ(ColumnEncoding{}.codec_access_class(), AccessClass::plain);
  EXPECT_EQ(positioned_plain.codec_access_class(), AccessClass::plain);
  EXPECT_TRUE(
    positioned_plain.satisfies(MaterializationTarget{AccessClass::plain, RowLayout::positioned}));
  EXPECT_TRUE(
    positioned_plain.satisfies(MaterializationTarget{AccessClass::random, RowLayout::positioned}));
  EXPECT_FALSE(
    positioned_plain.satisfies(MaterializationTarget{AccessClass::plain, RowLayout::dense}));
  EXPECT_FALSE(
    ColumnEncoding{}.satisfies(MaterializationTarget{AccessClass::plain, RowLayout::positioned}));
  MaterializationPlan const unchanged =
    plan_materialization(DataType{DataType::INT64},
                         positioned_plain,
                         MaterializationTarget{AccessClass::plain, RowLayout::positioned},
                         "test");
  EXPECT_TRUE(unchanged.codec_recipe.empty());
  EXPECT_FALSE(unchanged.gather_to_dense);
  EXPECT_TRUE(plan_materialization(DataType{DataType::INT64},
                                   positioned_plain,
                                   MaterializationTarget{AccessClass::plain, RowLayout::dense},
                                   "test")
                .gather_to_dense);
  // Compression in either stream still contributes to the codec-access dimension.
  EXPECT_EQ((ColumnEncoding{plain_spec(), true, delta_bitpack_spec()}.codec_access_class()),
            AccessClass::sequential);
  EXPECT_EQ(
    (ColumnEncoding{rle_spec(plain_spec(), plain_spec()), true, plain_spec()}.codec_access_class()),
    AccessClass::searchable);
}

TEST(MaterializationPlanTest, EachTargetPredictsTheCheapestShapeThatReachesIt)
{
  DataType const int64{DataType::INT64};
  // The worked example: rows reach RLE runs through a position list, and the run boundaries are
  // themselves delta-bitpacked, so nothing can be read at a row at all.
  ColumnEncoding const packed_runs{
    rle_spec(plain_spec(), delta_bitpack_spec()), true, plain_spec()};
  ASSERT_EQ(packed_runs.codec_access_class(), AccessClass::sequential);

  // Restoring just the boundaries buys the binary search and touches nothing else.
  MaterializationPlan const searchable =
    plan_materialization(int64,
                         packed_runs,
                         MaterializationTarget{AccessClass::searchable, RowLayout::positioned},
                         "test");
  EXPECT_EQ(searchable.result.value_spec->serialize(), "rle(plain,plain)");
  EXPECT_TRUE(searchable.result.has_pos_list);
  EXPECT_EQ(searchable.codec_recipe, std::vector{CodecAccessAction::decode_run_ends});

  // Reaching an arbitrary row enters the shared RLE resolver. Both of its runtime strategies leave
  // plain values behind a plain position list for a column that was already filtered.
  MaterializationPlan const random = plan_materialization(
    int64, packed_runs, MaterializationTarget{AccessClass::random, RowLayout::positioned}, "test");
  EXPECT_EQ(random.result.value_spec->serialize(), "plain");
  EXPECT_TRUE(random.result.has_pos_list);
  EXPECT_EQ(
    random.codec_recipe,
    (std::vector{CodecAccessAction::decode_run_ends, CodecAccessAction::dispatch_rle_strategy}));

  // Dense output prepares its codecs first, then performs one gather.
  MaterializationPlan const plain = plan_materialization(
    int64, packed_runs, MaterializationTarget{AccessClass::plain, RowLayout::dense}, "test");
  EXPECT_EQ(plain.result.value_spec->serialize(), "plain");
  EXPECT_FALSE(plain.result.has_pos_list);
  EXPECT_EQ(
    plain.codec_recipe,
    (std::vector{CodecAccessAction::decode_run_ends, CodecAccessAction::dispatch_rle_strategy}));
  EXPECT_TRUE(plain.gather_to_dense);

  // A whole RLE column resolves directly to dense plain instead of constructing one run index per
  // row.
  ColumnEncoding const dense_runs{rle_spec(for_bitpack_spec(), plain_spec()), false, plain_spec()};
  ColumnEncoding const resolved =
    plan_materialization(
      int64, dense_runs, MaterializationTarget{AccessClass::random, RowLayout::dense}, "test")
      .result;
  EXPECT_EQ(resolved, ColumnEncoding{});
  EXPECT_TRUE(
    plan_materialization(
      int64, dense_runs, MaterializationTarget{AccessClass::searchable, RowLayout::dense}, "test")
      .codec_recipe.empty());

  // Run values that cannot be read at a run index are restored where they are, which is `num_runs`
  // values rather than the whole-column rewrite the boundaries would otherwise force.
  ColumnEncoding const packed_values_in_runs{
    rle_spec(delta_bitpack_spec(), plain_spec()), false, plain_spec()};
  MaterializationPlan const runs_kept =
    plan_materialization(int64,
                         packed_values_in_runs,
                         MaterializationTarget{AccessClass::searchable, RowLayout::dense},
                         "test");
  EXPECT_EQ(runs_kept.result.value_spec->serialize(), "rle(plain,plain)");
  EXPECT_FALSE(runs_kept.result.has_pos_list);
  EXPECT_EQ(runs_kept.codec_recipe, std::vector{CodecAccessAction::decode_run_values});

  // Gather directly composes random-access codecs in both streams.
  ColumnEncoding const packed_values_behind_codes{for_bitpack_spec(), true, for_bitpack_spec()};
  EXPECT_TRUE(plan_materialization(int64,
                                   packed_values_behind_codes,
                                   MaterializationTarget{AccessClass::plain, RowLayout::dense},
                                   "test")
                .gather_to_dense);
  ColumnEncoding const runs_behind_codes{
    rle_spec(plain_spec(), plain_spec()), true, for_bitpack_spec()};
  MaterializationPlan const coded_runs =
    plan_materialization(int64,
                         runs_behind_codes,
                         MaterializationTarget{AccessClass::random, RowLayout::positioned},
                         "test");
  EXPECT_EQ(coded_runs.codec_recipe,
            (std::vector{CodecAccessAction::decode_position_list,
                         CodecAccessAction::dispatch_rle_strategy}));

  // Gather can compose FOR-bitpacked or LINEAR codes with its value reader.
  for (std::shared_ptr<CodecSpec const> const& codes : {for_bitpack_spec(), linear_spec()}) {
    ColumnEncoding const random_codes{plain_spec(), true, codes};
    EXPECT_TRUE(
      plan_materialization(int64,
                           random_codes,
                           MaterializationTarget{AccessClass::random, RowLayout::positioned},
                           "test")
        .codec_recipe.empty());
    EXPECT_TRUE(
      plan_materialization(
        int64, random_codes, MaterializationTarget{AccessClass::plain, RowLayout::dense}, "test")
        .gather_to_dense);
    EXPECT_FALSE(
      plan_materialization(int64,
                           random_codes,
                           MaterializationTarget{AccessClass::plain, RowLayout::positioned},
                           "test")
        .codec_recipe.empty());
  }

  // A delta stream behind a position list is restored whole before the remaining gather.
  ColumnEncoding const reindexed_deltas{delta_bitpack_spec(), true, plain_spec()};
  MaterializationPlan const delta_values =
    plan_materialization(int64,
                         reindexed_deltas,
                         MaterializationTarget{AccessClass::random, RowLayout::positioned},
                         "test");
  EXPECT_EQ(delta_values.codec_recipe, std::vector{CodecAccessAction::decode_value_stream});
  MaterializationPlan const gathered_deltas = plan_materialization(
    int64, reindexed_deltas, MaterializationTarget{AccessClass::plain, RowLayout::dense}, "test");
  EXPECT_EQ(gathered_deltas.codec_recipe, std::vector{CodecAccessAction::decode_value_stream});
  EXPECT_TRUE(gathered_deltas.gather_to_dense);

  // A column that already meets its target is left exactly as it is, and with nothing to run.
  ColumnEncoding const packed_values{for_bitpack_spec(), false, plain_spec()};
  MaterializationPlan const untouched = plan_materialization(
    int64, packed_values, MaterializationTarget{AccessClass::random, RowLayout::dense}, "test");
  EXPECT_EQ(untouched.result.value_spec, for_bitpack_spec());
  EXPECT_TRUE(untouched.codec_recipe.empty());
  EXPECT_FALSE(untouched.gather_to_dense);
  EXPECT_EQ(
    plan_materialization(
      int64, packed_values, MaterializationTarget{AccessClass::plain, RowLayout::dense}, "test")
      .result.value_spec,
    plain_spec());
}

TEST(MaterializationPlanTest, RleRecipesPrepareStreamsBeforeRuntimeDispatch)
{
  DataType const int64{DataType::INT64};
  auto plan_for = [&int64](ColumnEncoding const& encoding, MaterializationTarget target) {
    return plan_materialization(int64, encoding, target, "test");
  };

  // A filtered RLE column always reaches the same predicted random-access shape. Runtime chooses
  // between mapping its named rows to runs and expanding all runs.
  ColumnEncoding const linear_runs_behind_codes{
    rle_spec(linear_spec(), plain_spec()), true, plain_spec()};
  MaterializationPlan const adaptive = plan_for(
    linear_runs_behind_codes, MaterializationTarget{AccessClass::random, RowLayout::positioned});
  EXPECT_EQ(adaptive.codec_recipe, std::vector{CodecAccessAction::dispatch_rle_strategy});
  EXPECT_EQ(adaptive.result, (ColumnEncoding{plain_spec(), true, plain_spec()}));

  MaterializationPlan const plain_runs =
    plan_for({rle_spec(plain_spec(), plain_spec()), true, plain_spec()},
             MaterializationTarget{AccessClass::random, RowLayout::positioned});
  EXPECT_EQ(plain_runs.codec_recipe, std::vector{CodecAccessAction::dispatch_rle_strategy});
  EXPECT_EQ(plain_runs.result, adaptive.result);

  MaterializationPlan const prepared_gather =
    plan_for({rle_spec(linear_spec(), delta_bitpack_spec()), true, delta_bitpack_spec()},
             MaterializationTarget{AccessClass::plain, RowLayout::dense});
  EXPECT_EQ(prepared_gather.codec_recipe,
            (std::vector{CodecAccessAction::decode_run_ends,
                         CodecAccessAction::decode_position_list,
                         CodecAccessAction::dispatch_rle_strategy}));
  EXPECT_TRUE(prepared_gather.gather_to_dense);

  // Streams both runtime strategies need to address are still restored before the shared action.
  EXPECT_EQ(plan_for({rle_spec(linear_spec(), delta_bitpack_spec()), true, linear_spec()},
                     MaterializationTarget{AccessClass::random, RowLayout::positioned})
              .codec_recipe,
            (std::vector{CodecAccessAction::decode_run_ends,
                         CodecAccessAction::decode_position_list,
                         CodecAccessAction::dispatch_rle_strategy}));
}

TEST(MaterializationPlanTest, RewritesThatDoNotExistAreRejectedBeforeAnythingRuns)
{
  DataType const int64{DataType::INT64};
  // Materialization never creates a position list.
  EXPECT_THROW(
    (void)plan_materialization(int64,
                               ColumnEncoding{},
                               MaterializationTarget{AccessClass::plain, RowLayout::positioned},
                               "test"),
    dbcompiler::NotImplementedError);
  // A random value codec behind a position list cannot be restored while retaining that list,
  // because its metadata does not carry the physical value count.
  EXPECT_THROW(
    (void)plan_materialization(int64,
                               {for_bitpack_spec(), true, plain_spec()},
                               MaterializationTarget{AccessClass::plain, RowLayout::positioned},
                               "test"),
    dbcompiler::NotImplementedError);

  // Encoded nullable values are not a supported column representation.
  ColumnEncoding const dictionary{for_bitpack_spec(), true, plain_spec()};
  EXPECT_THROW(
    (void)plan_materialization(DataType{DataType::INT64, /*nullable=*/true},
                               dictionary,
                               MaterializationTarget{AccessClass::plain, RowLayout::dense},
                               "test"),
    dbcompiler::NotImplementedError);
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
