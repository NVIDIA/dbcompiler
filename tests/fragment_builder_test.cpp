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

#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using dbcompiler::CodecSpec;
using dbcompiler::ColumnDescriptor;
using dbcompiler::DataType;
using dbcompiler::for_bitpack_spec;
using dbcompiler::FragmentBuilder;
using dbcompiler::FragmentKind;
using dbcompiler::FragmentSide;
using dbcompiler::linear_spec;
using dbcompiler::plain_spec;
using dbcompiler::rle_spec;

ColumnDescriptor int64_column() { return ColumnDescriptor{.type = DataType{DataType::INT64}}; }

ColumnDescriptor date_column() { return ColumnDescriptor{.type = DataType{DataType::DATE}}; }

ColumnDescriptor string_column() { return ColumnDescriptor{.type = DataType{DataType::STRING}}; }

/// Renders a single-column filter predicate whose body simply returns, so the assertions can focus
/// on the emitted binding line.
std::string render_filter(ColumnDescriptor descriptor, std::vector<dbcompiler::SizeType> preload)
{
  return FragmentBuilder{FragmentKind::filter_predicate}
    .set_columns(FragmentSide::primary, {std::move(descriptor)}, std::move(preload))
    .bind("value", 0)
    .set_body("  return value != 0;")
    .render_source();
}

TEST(FragmentBuilderTest, PlainColumnReadsGlobalSlotAtGlobalRow)
{
  std::string const source = render_filter(int64_column(), {});
  EXPECT_NE(source.find("long long const value = static_cast<long long const*>(slot_ptr(cols, 0u))"
                        "[global_idx];"),
            std::string::npos)
    << source;
  // Nothing is staged or encoded, so neither helper header is pulled in.
  EXPECT_EQ(source.find("for_bitpack_device.cuh"), std::string::npos) << source;
  EXPECT_NE(source.find("#include <dbcompiler/nvrtc/table.cuh>"), std::string::npos) << source;
}

TEST(FragmentBuilderTest, PreloadedColumnReadsStagedSliceAtLocalRow)
{
  std::string const source = render_filter(date_column(), {0});
  EXPECT_NE(source.find("int const value = static_cast<int const*>("
                        "preload_slot_ptr(cols, shared_base, 0u))[local_idx];"),
            std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, BitpackedColumnDecodesThroughItsSlotMetadata)
{
  ColumnDescriptor descriptor = int64_column();
  descriptor.value_spec       = for_bitpack_spec();
  std::string const source    = render_filter(descriptor, {});
  EXPECT_NE(source.find("long long const value = decode_for_bitpack_slot_i64("
                        "cols, slot_ptr(cols, 0u), 0u, global_idx);"),
            std::string::npos)
    << source;
  EXPECT_NE(source.find("#include <dbcompiler/compression/for_bitpack_device.cuh>"),
            std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, PreloadedBitpackedColumnDecodesFromStagedSlice)
{
  ColumnDescriptor descriptor = date_column();
  descriptor.value_spec       = for_bitpack_spec();
  std::string const source    = render_filter(descriptor, {0});
  EXPECT_NE(source.find("int const value = decode_for_bitpack_slot_i32("
                        "cols, preload_slot_ptr(cols, shared_base, 0u), 0u, local_idx);"),
            std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, PreloadedLinearColumnDecodesTheStagedResidualAgainstTheGlobalRow)
{
  ColumnDescriptor descriptor = date_column();
  descriptor.value_spec       = linear_spec();
  std::string const source    = render_filter(descriptor, {0});
  // The staged slice starts at the tile's first row, so the residual sits at `local_idx` while the
  // line is still evaluated at `global_idx`.
  EXPECT_NE(source.find("int const value = decode_linear_slot_i32("
                        "cols, preload_slot_ptr(cols, shared_base, 0u), 0u, "
                        "local_idx, global_idx);"),
            std::string::npos)
    << source;
  EXPECT_NE(source.find("#include <dbcompiler/compression/linear_device.cuh>"), std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, PositionListColumnGathersThroughItsIndex)
{
  ColumnDescriptor descriptor = int64_column();
  descriptor.has_pos_list     = true;
  std::string const source    = render_filter(descriptor, {});
  // The row addresses the position-list slot, which follows the value's; the value comes from the
  // data slot behind it.
  EXPECT_NE(source.find("unsigned int const value_index = "
                        "static_cast<unsigned int const*>(slot_ptr(cols, 1u))[global_idx];"),
            std::string::npos)
    << source;
  EXPECT_NE(source.find("long long const value = "
                        "static_cast<long long const*>(slot_ptr(cols, 0u))[value_index];"),
            std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, BitpackedPositionListDecodesTheIndex)
{
  ColumnDescriptor descriptor = int64_column();
  descriptor.has_pos_list     = true;
  descriptor.pos_list_spec    = for_bitpack_spec();
  std::string const source    = render_filter(descriptor, {0});
  // Preloading a position-list-backed column stages the indices, not the values.
  EXPECT_NE(source.find("unsigned int const value_index = static_cast<unsigned int>("
                        "decode_for_bitpack_slot_i32(cols, "
                        "preload_slot_ptr(cols, shared_base, 1u), 1u, local_idx));"),
            std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, LinearPositionListsDecodeTheIndex)
{
  auto const render = [](std::shared_ptr<CodecSpec const> codes_spec) {
    ColumnDescriptor descriptor = int64_column();
    descriptor.has_pos_list     = true;
    descriptor.pos_list_spec    = std::move(codes_spec);
    return render_filter(descriptor, {0});
  };

  std::string const linear = render(linear_spec());
  EXPECT_NE(linear.find("decode_linear_slot_i32("
                        "cols, preload_slot_ptr(cols, shared_base, 1u), 1u, "
                        "local_idx, global_idx)"),
            std::string::npos)
    << linear;
}

TEST(FragmentBuilderTest, AColumnsSlotDependsOnEveryColumnBeforeIt)
{
  // The property the variable-slot layout buys, and the one that makes a descriptor list a
  // contract: the same column read emits a different slot depending on what precedes it. Here
  // column 1's value lands at slot 1 behind a plain column and at slot 2 behind a STRING one,
  // because the STRING column also owns a varlen slot.
  auto const render_second_column = [](ColumnDescriptor first) {
    return FragmentBuilder{FragmentKind::filter_predicate}
      .set_columns(FragmentSide::primary, {std::move(first), int64_column()})
      .bind("value", 1)
      .set_body("  return value != 0;")
      .render_source();
  };
  EXPECT_NE(render_second_column(int64_column())
              .find("static_cast<long long const*>(slot_ptr(cols, 1u))[global_idx]"),
            std::string::npos);
  EXPECT_NE(render_second_column(string_column())
              .find("static_cast<long long const*>(slot_ptr(cols, 2u))[global_idx]"),
            std::string::npos);
}

TEST(FragmentBuilderTest, StringColumnBindsWordAndVarlenBase)
{
  std::string const source = render_filter(string_column(), {});
  EXPECT_NE(source.find("unsigned long long const value = "
                        "static_cast<unsigned long long const*>(slot_ptr(cols, 0u))[global_idx];"),
            std::string::npos)
    << source;
  EXPECT_NE(source.find("char const* const value_chars = "
                        "static_cast<char const*>(slot_ptr(cols, 1u));"),
            std::string::npos)
    << source;
  EXPECT_NE(source.find("#include <dbcompiler/nvrtc/string_view.cuh>"), std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, DeclareReturnsExactlyWhatBindWouldHoist)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, {date_column()});
  // The body places the same declaration itself, so the two forms must agree character for
  // character; only the placement differs.
  std::string const declaration = builder.declare("value", 0);
  EXPECT_EQ(declaration,
            "  int const value = static_cast<int const*>(slot_ptr(cols, 0u))[global_idx];\n");
  EXPECT_NE(render_filter(date_column(), {}).find(declaration), std::string::npos);
}

TEST(FragmentBuilderTest, DeclarePlacesTheReadWhereTheBodyPutsIt)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, {date_column(), int64_column()}).bind("shipdate", 0);
  std::string const source = builder
                               .set_body("  if (shipdate < 100) { return false; }\n" +
                                         builder.declare("quantity", 1) + "  return quantity > 0;")
                               .render_source();
  // The bound column is hoisted above the early-out; the declared one sits after it.
  std::size_t const early_out = source.find("if (shipdate < 100)");
  EXPECT_NE(early_out, std::string::npos) << source;
  EXPECT_LT(source.find("int const shipdate ="), early_out) << source;
  EXPECT_GT(source.find("long long const quantity ="), early_out) << source;
}

TEST(FragmentBuilderTest, DeclareOnAStringColumnAlsoDeclaresItsVarlenBase)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, {string_column()});
  std::string const declaration = builder.declare("name", 0);
  EXPECT_NE(declaration.find("unsigned long long const name ="), std::string::npos) << declaration;
  EXPECT_NE(declaration.find("char const* const name_chars ="), std::string::npos) << declaration;
}

TEST(FragmentBuilderTest, DeclareRejectsAColumnWithNoDescriptor)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, {int64_column()});
  EXPECT_THROW((void)builder.declare("missing", 3), dbcompiler::LogicError);
}

TEST(FragmentBuilderTest, TwoSidedFragmentUsesEachSidesRowIndex)
{
  std::string const source = FragmentBuilder{FragmentKind::row_equal}
                               .set_columns(FragmentSide::primary, {int64_column()})
                               .set_columns(FragmentSide::secondary, {int64_column()})
                               .bind("lhs_key", 0, FragmentSide::primary)
                               .bind("rhs_key", 0, FragmentSide::secondary)
                               .set_body("  return lhs_key == rhs_key;")
                               .render_source();
  EXPECT_NE(source.find("static_cast<long long const*>(slot_ptr(lhs_cols, 0u))[lhs_global_idx]"),
            std::string::npos)
    << source;
  EXPECT_NE(source.find("static_cast<long long const*>(slot_ptr(rhs_cols, 0u))[rhs_global_idx]"),
            std::string::npos)
    << source;
  EXPECT_NE(source.find("extern \"C\" __device__ unsigned int row_equal("), std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, JoinPredicateUsesA32BitResultABI)
{
  std::string const source = FragmentBuilder{FragmentKind::join_row_predicate}
                               .set_columns(FragmentSide::primary, {int64_column()})
                               .set_columns(FragmentSide::secondary, {int64_column()})
                               .bind("left_key", 0, FragmentSide::primary)
                               .bind("right_key", 0, FragmentSide::secondary)
                               .set_body("  return left_key == right_key;")
                               .render_source();
  EXPECT_NE(source.find("extern \"C\" __device__ unsigned int row_predicate("), std::string::npos)
    << source;
}

TEST(FragmentBuilderTest, EntryPointNameDefaultsToTheKindAndCanBeOverridden)
{
  std::string const source = render_filter(int64_column(), {});
  EXPECT_NE(source.find("extern \"C\" __device__ unsigned int filter_predicate("),
            std::string::npos)
    << source;

  std::string const renamed = FragmentBuilder{FragmentKind::row_hash}
                                .set_columns(FragmentSide::primary, {int64_column()})
                                .bind("key", 0)
                                .set_body("  return static_cast<unsigned int>(key);")
                                .set_entry_name("row_hash_left")
                                .render_source();
  EXPECT_NE(renamed.find("extern \"C\" __device__ unsigned int row_hash_left("), std::string::npos)
    << renamed;
}

TEST(FragmentBuilderTest, ColumnsOfASideWithoutSharedBaseCannotBeStaged)
{
  // Extract runs after the staged tile is gone, so its input side has no shared base in scope.
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  EXPECT_THROW(builder.set_columns(FragmentSide::primary, {int64_column()}, {0}),
               dbcompiler::LogicError);
}

TEST(FragmentBuilderTest, SingleSidedFragmentRejectsASecondarySide)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  EXPECT_THROW(builder.set_columns(FragmentSide::secondary, {int64_column()}),
               dbcompiler::LogicError);
}

TEST(FragmentBuilderTest, RejectsDuplicateBindingNames)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, {int64_column(), int64_column()}).bind("value", 0);
  EXPECT_THROW(builder.bind("value", 1), dbcompiler::LogicError);
}

TEST(FragmentBuilderTest, RejectsBindingAColumnWithNoDescriptor)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, {int64_column()})
    .bind("missing", 3)
    .set_body("  return true;");
  EXPECT_THROW((void)builder.render_source(), dbcompiler::LogicError);
}

TEST(FragmentBuilderTest, RejectsRenderingWithoutABody)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, {int64_column()});
  EXPECT_THROW((void)builder.render_source(), dbcompiler::LogicError);
}

TEST(FragmentBuilderTest, RejectsGatheringFromACompressedDataBufferWhenItIsRead)
{
  ColumnDescriptor descriptor = int64_column();
  descriptor.has_pos_list     = true;
  descriptor.value_spec       = for_bitpack_spec();
  FragmentBuilder builder{FragmentKind::filter_predicate};
  // Declaring the column is fine; only reading it needs a route that can be emitted.
  builder.set_columns(FragmentSide::primary, {descriptor});
  EXPECT_THROW((void)builder.declare("value", 0), dbcompiler::NotImplementedError);
}

TEST(FragmentBuilderTest, AnUnreadColumnNeverHasToBeReadable)
{
  // A table may legitimately hold a column encoded in a way no fragment can decode -- an RLE
  // column consumed by the kernel itself rather than by a fragment, say. Describing it truthfully
  // must not block fragments that read only its neighbours.
  ColumnDescriptor rle_column = int64_column();
  rle_column.value_spec       = rle_spec(plain_spec(), plain_spec());
  std::string const source    = FragmentBuilder{FragmentKind::filter_predicate}
                                  .set_columns(FragmentSide::primary, {rle_column, int64_column()})
                                  .bind("readable", 1)
                                  .set_body("  return readable != 0;")
                                  .render_source();
  EXPECT_NE(source.find("long long const readable ="), std::string::npos) << source;
}

TEST(FragmentBuilderTest, ReadingAnUnsupportedlyEncodedColumnStillThrows)
{
  ColumnDescriptor rle_column = int64_column();
  rle_column.value_spec       = rle_spec(plain_spec(), plain_spec());
  FragmentBuilder builder{FragmentKind::filter_predicate};
  builder.set_columns(FragmentSide::primary, {rle_column});
  EXPECT_THROW((void)builder.value_expression(0), dbcompiler::NotImplementedError);
}

TEST(FragmentBuilderTest, ASequentialStreamIsRejectedEvenWhenUnread)
{
  // Unlike an unreadable-but-describable encoding, there is no generated read for a stream
  // reachable only from its start and no prospect of one, so declaring it is the mistake. The
  // refusal has to name the way out, because the fix is a pipeline change and not a fragment
  // change.
  ColumnDescriptor delta_values = int64_column();
  delta_values.value_spec       = dbcompiler::delta_bitpack_spec();
  ColumnDescriptor delta_codes  = int64_column();
  delta_codes.has_pos_list      = true;
  delta_codes.pos_list_spec     = dbcompiler::delta_bitpack_spec();
  for (ColumnDescriptor const& descriptor : {delta_values, delta_codes}) {
    FragmentBuilder builder{FragmentKind::filter_predicate};
    try {
      builder.set_columns(FragmentSide::primary, {descriptor, int64_column()});
      FAIL() << "declaring a delta-bitpacked stream was accepted";
    } catch (dbcompiler::NotImplementedError const& error) {
      EXPECT_NE(std::string{error.what()}.find("MaterializeOperator"), std::string::npos)
        << error.what();
    }
  }

  // A delta leaf inside another codec's tree is a different matter: the column as a whole is not
  // one a fragment reads, and its owner restores that child before consuming it.
  ColumnDescriptor delta_run_ends = int64_column();
  delta_run_ends.value_spec       = rle_spec(plain_spec(), dbcompiler::delta_bitpack_spec());
  std::string const source = FragmentBuilder{FragmentKind::filter_predicate}
                               .set_columns(FragmentSide::primary, {delta_run_ends, int64_column()})
                               .bind("readable", 1)
                               .set_body("  return readable != 0;")
                               .render_source();
  EXPECT_NE(source.find("long long const readable ="), std::string::npos) << source;
}

TEST(FragmentBuilderTest, MalformedDescriptorsAreRejectedEvenWhenUnread)
{
  // Well-formedness is a property of the descriptor itself, so it is checked up front for every
  // column, unlike whether a read can be emitted for it.
  ColumnDescriptor descriptor = int64_column();
  descriptor.pos_list_spec    = for_bitpack_spec();  // but has_pos_list is false
  FragmentBuilder builder{FragmentKind::filter_predicate};
  EXPECT_THROW(builder.set_columns(FragmentSide::primary, {descriptor}), dbcompiler::LogicError);

  descriptor.has_pos_list  = true;
  descriptor.pos_list_spec = rle_spec(plain_spec(), plain_spec());
  EXPECT_THROW(builder.set_columns(FragmentSide::primary, {descriptor}),
               dbcompiler::NotImplementedError);
}

TEST(FragmentBuilderTest, ReadingANullableColumnIsRefused)
{
  // The builder emits the value alone, and a NULL row's value is a sentinel, so a fragment reading
  // a nullable column would fold the sentinel into its predicate or aggregate. Until a binding form
  // can carry validity, every read of one is refused -- the same case `DualIndexAccess` refuses.
  ColumnDescriptor const nullable{.type = DataType{DataType::INT64, /*nullable=*/true}};
  auto const build = [&nullable] {
    FragmentBuilder builder{FragmentKind::filter_predicate};
    builder.set_columns(FragmentSide::primary, {nullable});
    return builder;
  };
  EXPECT_THROW((void)build().bind("value", 0).set_body("  return true;").render_source(),
               dbcompiler::NotImplementedError);
  EXPECT_THROW((void)build().declare("value", 0), dbcompiler::NotImplementedError);
  EXPECT_THROW((void)build().value_expression(0), dbcompiler::NotImplementedError);
}

TEST(FragmentBuilderTest, ANullableColumnNoFragmentReadsIsStillDescribable)
{
  // Refusal is per read, not per table: a column the fragment never touches only has to be
  // described truthfully. This is the same lazy resolution that lets an RLE column ride along.
  ColumnDescriptor const nullable{.type = DataType{DataType::INT64, /*nullable=*/true}};
  std::string const source = FragmentBuilder{FragmentKind::filter_predicate}
                               .set_columns(FragmentSide::primary, {int64_column(), nullable})
                               .bind("value", 0)
                               .set_body("  return value != 0;")
                               .render_source();
  EXPECT_NE(source.find("slot_ptr(cols, 0u)"), std::string::npos) << source;
}

TEST(FragmentBuilderTest, PreambleAndBodyAreEmittedVerbatim)
{
  std::string const source = FragmentBuilder{FragmentKind::reduce_aggregate_update}
                               .set_columns(FragmentSide::primary, {int64_column()})
                               .add_preamble("struct AggState {\n  long long total;\n};")
                               .bind("price", 0)
                               .set_body("  static_cast<AggState*>(aggregate)->total += price;")
                               .render_source();
  EXPECT_NE(source.find("struct AggState {\n  long long total;\n};"), std::string::npos) << source;
  EXPECT_NE(source.find("static_cast<AggState*>(aggregate)->total += price;"), std::string::npos)
    << source;
}

// ---- Output columns (the write side of the extract fragments) ----

TEST(FragmentBuilderTest, OutputExpressionResolvesTheSlotFromTheOutputShape)
{
  // (STRING key, INT64 sum): the key owns a varlen slot, so the aggregate is slot 2, not slot 1.
  // Resolving that from the shape is the whole point of the write side going through the builder.
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, {int64_column()})
    .set_output_columns({string_column(), int64_column()});

  EXPECT_EQ(builder.output_expression(0),
            "static_cast<unsigned long long*>(output_cols[0u])[output_row_idx]");
  EXPECT_EQ(builder.output_expression(1),
            "static_cast<long long*>(output_cols[2u])[output_row_idx]");
}

TEST(FragmentBuilderTest, OutputColumnsRejectAPositionList)
{
  // An output table is written densely, so `Table::mutable_column_layout` refuses a position list.
  // Accepting one here would add a slot on this side only and shift every later column's.
  ColumnDescriptor indirected = int64_column();
  indirected.has_pos_list     = true;

  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  EXPECT_THROW(builder.set_output_columns({indirected, int64_column()}), dbcompiler::LogicError);
}

TEST(FragmentBuilderTest, OutputColumnsRejectACompressedValue)
{
  ColumnDescriptor encoded = int64_column();
  encoded.value_spec       = for_bitpack_spec();

  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  EXPECT_THROW(builder.set_output_columns({encoded}), dbcompiler::NotImplementedError);

  // A sequential codec is refused for the same reason as any other compressed one, and has to be
  // refused in those terms: the input side's advice to restore the column upstream names no fix for
  // a column this fragment is itself producing.
  ColumnDescriptor delta_values = int64_column();
  delta_values.value_spec       = dbcompiler::delta_bitpack_spec();

  FragmentBuilder output_builder{FragmentKind::groupby_aggregate_extract};
  try {
    output_builder.set_output_columns({delta_values});
    FAIL() << "a delta-bitpacked output column was accepted";
  } catch (dbcompiler::NotImplementedError const& error) {
    EXPECT_NE(std::string{error.what()}.find("output column"), std::string::npos) << error.what();
  }
}

TEST(FragmentBuilderTest, AFragmentKindThatWritesNoOutputRejectsOutputColumns)
{
  FragmentBuilder builder{FragmentKind::filter_predicate};
  EXPECT_THROW(builder.set_output_columns({int64_column()}), dbcompiler::LogicError);
  EXPECT_THROW((void)builder.output_expression(0), dbcompiler::LogicError);
}

TEST(FragmentBuilderTest, OutputExpressionRejectsAColumnWithNoDescriptor)
{
  FragmentBuilder builder{FragmentKind::groupby_aggregate_extract};
  builder.set_columns(FragmentSide::primary, {int64_column()}).set_output_columns({int64_column()});
  EXPECT_THROW((void)builder.output_expression(1), dbcompiler::LogicError);
}

}  // namespace
