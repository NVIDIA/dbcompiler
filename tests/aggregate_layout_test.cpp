/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace {

using dbcompiler::AggregationNode;
using dbcompiler::BinaryExpression;
using dbcompiler::BinaryOperator;
using dbcompiler::ColumnRefExpression;
using dbcompiler::DataType;
using dbcompiler::Expression;
using dbcompiler::PartialAccumulator;
using dbcompiler::SizeType;
using Fn = AggregationNode::AggregateFunction;

std::shared_ptr<Expression const> decimal_column(SizeType column_idx, int32_t scale)
{ return std::make_shared<ColumnRefExpression>(column_idx, DataType{DataType::DECIMAL64, scale}); }

AggregationNode::Aggregate sum(std::shared_ptr<Expression const> expr)
{ return AggregationNode::Aggregate{std::move(expr), Fn::SUM}; }

AggregationNode::Aggregate avg(std::shared_ptr<Expression const> expr)
{ return AggregationNode::Aggregate{std::move(expr), Fn::AVG}; }

AggregationNode::Aggregate min(std::shared_ptr<Expression const> expr)
{ return AggregationNode::Aggregate{std::move(expr), Fn::MIN}; }

AggregationNode::Aggregate max(std::shared_ptr<Expression const> expr)
{ return AggregationNode::Aggregate{std::move(expr), Fn::MAX}; }

AggregationNode::Aggregate count_star() { return AggregationNode::Aggregate{nullptr, Fn::COUNT}; }

AggregationNode::Aggregate count_column(SizeType column_idx)
{
  return AggregationNode::Aggregate{
    std::make_shared<ColumnRefExpression>(column_idx, DataType{DataType::INT32, /*nullable=*/true}),
    Fn::COUNT};
}

void expect_decimal(DataType type, int32_t expected_scale)
{
  EXPECT_EQ(type.type_id(), DataType::DECIMAL64);
  EXPECT_EQ(type.scale(), expected_scale);
}

// A single SUM produces one partial that the only output reads.
TEST(AggregateLayoutTest, SingleSumOnePartial)
{
  std::vector<AggregationNode::Aggregate> aggregates{sum(decimal_column(2, 2))};
  auto const layout = dbcompiler::build_aggregate_layout(aggregates);

  ASSERT_EQ(layout.partials.size(), 1u);
  EXPECT_EQ(layout.partials[0].kind, PartialAccumulator::Kind::sum);
  EXPECT_EQ(layout.state_size_bytes, static_cast<SizeType>(sizeof(int64_t)));

  ASSERT_EQ(layout.outputs.size(), 1u);
  EXPECT_EQ(layout.outputs[0].function, Fn::SUM);
  EXPECT_EQ(layout.outputs[0].value_partial_idx, 0u);
  expect_decimal(layout.outputs[0].output_type, 2);
}

TEST(AggregateLayoutTest, SumInt64RetainsInt64OutputAndPartial)
{
  auto const input  = std::make_shared<ColumnRefExpression>(2u, DataType{DataType::INT64});
  auto const layout = dbcompiler::build_aggregate_layout({sum(input)});

  ASSERT_EQ(layout.outputs.size(), 1u);
  EXPECT_EQ(layout.outputs[0].output_type, DataType{DataType::INT64});

  std::vector<DataType> const partial_types = dbcompiler::partial_column_types(layout);
  ASSERT_EQ(partial_types.size(), 1u);
  EXPECT_EQ(partial_types[0], DataType{DataType::INT64});
}

// SUM(x) and AVG(x) on the same column share the sum partial; AVG adds one count partial.
TEST(AggregateLayoutTest, SumAndAvgOnSameColumnShareSumPartial)
{
  std::vector<AggregationNode::Aggregate> aggregates{sum(decimal_column(2, 2)),
                                                     avg(decimal_column(2, 2))};
  auto const layout = dbcompiler::build_aggregate_layout(aggregates);

  // One shared sum partial + one count partial.
  ASSERT_EQ(layout.partials.size(), 2u);
  EXPECT_EQ(layout.partials[0].kind, PartialAccumulator::Kind::sum);
  EXPECT_EQ(layout.partials[1].kind, PartialAccumulator::Kind::count);

  ASSERT_EQ(layout.outputs.size(), 2u);
  // The SUM output and the AVG output point at the same sum partial.
  EXPECT_EQ(layout.outputs[0].value_partial_idx, layout.outputs[1].value_partial_idx);
  EXPECT_EQ(layout.outputs[1].function, Fn::AVG);
  EXPECT_EQ(layout.outputs[1].count_partial_idx, 1u);
}

// SUMs over different columns do not merge.
TEST(AggregateLayoutTest, DistinctColumnsDoNotMerge)
{
  std::vector<AggregationNode::Aggregate> aggregates{sum(decimal_column(2, 2)),
                                                     sum(decimal_column(3, 2))};
  auto const layout = dbcompiler::build_aggregate_layout(aggregates);

  ASSERT_EQ(layout.partials.size(), 2u);
  EXPECT_NE(layout.outputs[0].value_partial_idx, layout.outputs[1].value_partial_idx);
}

// COUNT(*) and every AVG share the single count partial.
TEST(AggregateLayoutTest, CountSharedAcrossAvgsAndCountStar)
{
  std::vector<AggregationNode::Aggregate> aggregates{
    avg(decimal_column(2, 2)), avg(decimal_column(3, 2)), count_star()};
  auto const layout = dbcompiler::build_aggregate_layout(aggregates);

  // sum(col2), sum(col3), count -> 3 partials.
  ASSERT_EQ(layout.partials.size(), 3u);
  SizeType const count_idx = layout.outputs[0].count_partial_idx;
  EXPECT_EQ(layout.outputs[1].count_partial_idx, count_idx);
  EXPECT_EQ(layout.outputs[2].count_partial_idx, count_idx);  // COUNT(*) reuses it
  EXPECT_EQ(layout.partials[count_idx].kind, PartialAccumulator::Kind::count);
}

TEST(AggregateLayoutTest, WideSumAndFloatingAverageShareOneSum)
{
  auto amount = decimal_column(0, 6);
  auto wide =
    std::make_shared<dbcompiler::CastExpression>(amount, DataType{DataType::DECIMAL128, 6});
  auto const layout =
    dbcompiler::build_aggregate_layout({sum(wide), {amount, Fn::AVG_FLOAT64}, count_star()});

  ASSERT_EQ(layout.partials.size(), 2u);
  ASSERT_EQ(layout.outputs.size(), 3u);
  SizeType const sum_idx   = layout.outputs[0].value_partial_idx;
  SizeType const count_idx = layout.outputs[2].count_partial_idx;
  ASSERT_LT(sum_idx, layout.partials.size());
  ASSERT_LT(count_idx, layout.partials.size());
  EXPECT_EQ(layout.partials[sum_idx].kind, PartialAccumulator::Kind::sum);
  EXPECT_EQ(layout.partials[sum_idx].size_bytes, 16u);
  EXPECT_EQ(layout.partials[count_idx].kind, PartialAccumulator::Kind::count);
  EXPECT_EQ(layout.partials[count_idx].size_bytes, 8u);
  EXPECT_EQ(layout.outputs[1].value_partial_idx, sum_idx);
  EXPECT_EQ(layout.outputs[1].count_partial_idx, count_idx);
  EXPECT_EQ(layout.outputs[1].input_scale, 6);

  // The 128-bit sum is one DECIMAL128 column of the local output at the scale of its input.
  std::vector<DataType> const partial_types = dbcompiler::partial_column_types(layout);
  ASSERT_EQ(partial_types.size(), 2u);
  EXPECT_EQ(partial_types[sum_idx], (DataType{DataType::DECIMAL128, 6}));
  EXPECT_EQ(partial_types[count_idx], DataType{DataType::INT64});
}

// A 128-bit sum of plain integers has no scale, so its column is DECIMAL128 at scale 0.
TEST(AggregateLayoutTest, WideIntegerSumUsesDecimal128AtScaleZero)
{
  auto const input  = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  auto const layout = dbcompiler::build_aggregate_layout({{input, Fn::AVG_FLOAT64}});

  std::vector<DataType> const partial_types = dbcompiler::partial_column_types(layout);
  ASSERT_EQ(partial_types.size(), 2u);
  EXPECT_EQ(partial_types[layout.outputs[0].value_partial_idx],
            (DataType{DataType::DECIMAL128, 0}));
}

TEST(AggregateLayoutTest, CountColumnsUsePerExpressionPartials)
{
  auto const layout = dbcompiler::build_aggregate_layout(
    {count_star(), count_column(2), count_column(2), count_column(3)});

  ASSERT_EQ(layout.partials.size(), 3u);
  EXPECT_EQ(layout.outputs[0].count_partial_idx, 0u);
  EXPECT_EQ(layout.outputs[1].count_partial_idx, 1u);
  EXPECT_EQ(layout.outputs[2].count_partial_idx, 1u);
  EXPECT_EQ(layout.outputs[3].count_partial_idx, 2u);
  EXPECT_EQ(layout.partials[0].input, nullptr);
  EXPECT_NE(layout.partials[1].input, nullptr);
}

// The full Q1 aggregate set collapses to the 6 shared partials the hand-written fragments use.
TEST(AggregateLayoutTest, Q1CollapsesToSixPartials)
{
  auto const qty      = decimal_column(2, 2);
  auto const extprice = decimal_column(3, 2);
  auto const discount = decimal_column(4, 2);
  auto const tax      = decimal_column(5, 2);
  // disc_price = extprice * discount (DECIMAL64 scale 4); charge = disc_price * tax (scale 6).
  auto const disc_price =
    std::make_shared<BinaryExpression>(BinaryOperator::MUL, extprice, discount);
  auto const charge = std::make_shared<BinaryExpression>(BinaryOperator::MUL, disc_price, tax);

  std::vector<AggregationNode::Aggregate> aggregates{sum(qty),
                                                     sum(extprice),
                                                     sum(disc_price),
                                                     sum(charge),
                                                     avg(qty),
                                                     avg(extprice),
                                                     avg(discount),
                                                     count_star()};
  auto const layout = dbcompiler::build_aggregate_layout(aggregates);

  ASSERT_EQ(layout.partials.size(), 6u);
  EXPECT_EQ(layout.state_size_bytes, static_cast<SizeType>(6 * sizeof(int64_t)));
  ASSERT_EQ(layout.outputs.size(), 8u);

  // AVG(qty) reuses SUM(qty)'s partial; AVG(extprice) reuses SUM(extprice)'s partial.
  EXPECT_EQ(layout.outputs[4].value_partial_idx, layout.outputs[0].value_partial_idx);
  EXPECT_EQ(layout.outputs[5].value_partial_idx, layout.outputs[1].value_partial_idx);

  // All three AVGs and COUNT(*) share one count partial.
  SizeType const count_idx = layout.outputs[4].count_partial_idx;
  EXPECT_EQ(layout.outputs[5].count_partial_idx, count_idx);
  EXPECT_EQ(layout.outputs[6].count_partial_idx, count_idx);
  EXPECT_EQ(layout.outputs[7].count_partial_idx, count_idx);

  // Output types: the four SUMs keep their scales, COUNT is INT64, the AVGs keep numerator scale.
  expect_decimal(layout.outputs[0].output_type, 2);                     // sum(qty)
  expect_decimal(layout.outputs[2].output_type, 4);                     // sum(disc_price)
  expect_decimal(layout.outputs[3].output_type, 6);                     // sum(charge)
  EXPECT_EQ(layout.outputs[7].output_type.type_id(), DataType::INT64);  // count(*)
  expect_decimal(layout.outputs[6].output_type, 2);                     // avg(discount)
}

TEST(AggregateLayoutTest, DecimalMinPreservesTypeAndSharesEquivalentPartial)
{
  auto const layout =
    dbcompiler::build_aggregate_layout({min(decimal_column(2, 2)), min(decimal_column(2, 2))});

  ASSERT_EQ(layout.partials.size(), 1u);
  EXPECT_EQ(layout.partials[0].kind, PartialAccumulator::Kind::min);
  EXPECT_EQ(layout.state_size_bytes, static_cast<SizeType>(sizeof(int64_t)));
  ASSERT_EQ(layout.outputs.size(), 2u);
  EXPECT_EQ(layout.outputs[0].function, Fn::MIN);
  EXPECT_EQ(layout.outputs[0].value_partial_idx, 0u);
  EXPECT_EQ(layout.outputs[1].value_partial_idx, 0u);
  expect_decimal(layout.outputs[0].output_type, 2);

  std::vector<DataType> const partial_types = dbcompiler::partial_column_types(layout);
  ASSERT_EQ(partial_types.size(), 1u);
  expect_decimal(partial_types[0], 2);
}

TEST(AggregateLayoutTest, DecimalMinRejectsNullableInput)
{
  auto const nullable = std::make_shared<ColumnRefExpression>(
    0u, DataType{DataType::DECIMAL64, /*scale=*/2, /*nullable=*/true});
  EXPECT_THROW((void)dbcompiler::build_aggregate_layout({min(nullable)}),
               dbcompiler::NotImplementedError);
}

TEST(AggregateLayoutTest, DecimalMaxPreservesTypeAndSharesEquivalentPartial)
{
  auto const layout =
    dbcompiler::build_aggregate_layout({max(decimal_column(3, 4)), max(decimal_column(3, 4))});

  ASSERT_EQ(layout.partials.size(), 1u);
  EXPECT_EQ(layout.partials[0].kind, PartialAccumulator::Kind::max);
  EXPECT_EQ(layout.state_size_bytes, static_cast<SizeType>(sizeof(int64_t)));
  ASSERT_EQ(layout.outputs.size(), 2u);
  EXPECT_EQ(layout.outputs[0].function, Fn::MAX);
  EXPECT_EQ(layout.outputs[0].value_partial_idx, 0u);
  EXPECT_EQ(layout.outputs[1].value_partial_idx, 0u);
  expect_decimal(layout.outputs[0].output_type, 4);

  std::vector<DataType> const partial_types = dbcompiler::partial_column_types(layout);
  ASSERT_EQ(partial_types.size(), 1u);
  expect_decimal(partial_types[0], 4);
}

TEST(AggregateLayoutTest, DecimalMaxRejectsNullableInput)
{
  auto const nullable = std::make_shared<ColumnRefExpression>(
    0u, DataType{DataType::DECIMAL64, /*scale=*/4, /*nullable=*/true});
  EXPECT_THROW((void)dbcompiler::build_aggregate_layout({max(nullable)}),
               dbcompiler::NotImplementedError);
}

TEST(AggregateLayoutTest, MinAndMaxRejectUnsupportedType)
{
  auto const int64_column = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT64});
  EXPECT_THROW((void)dbcompiler::build_aggregate_layout({min(int64_column)}),
               dbcompiler::NotImplementedError);
  EXPECT_THROW((void)dbcompiler::build_aggregate_layout({max(int64_column)}),
               dbcompiler::NotImplementedError);
}

TEST(AggregateOutputTypeTest, ReturnsTheEngineAggregateTypes)
{
  EXPECT_EQ(dbcompiler::aggregate_output_type(Fn::SUM, DataType{DataType::INT32}),
            DataType{DataType::INT64});
  EXPECT_EQ(dbcompiler::aggregate_output_type(Fn::COUNT, std::nullopt), DataType{DataType::INT64});
  EXPECT_EQ(
    dbcompiler::aggregate_output_type(Fn::COUNT, DataType{DataType::INT32, /*nullable=*/true}),
    DataType{DataType::INT64});
  expect_decimal(
    dbcompiler::aggregate_output_type(Fn::AVG, DataType{DataType::DECIMAL64, /*scale=*/4}), 4);
  expect_decimal(
    dbcompiler::aggregate_output_type(Fn::MIN, DataType{DataType::DECIMAL64, /*scale=*/2}), 2);
  expect_decimal(
    dbcompiler::aggregate_output_type(Fn::MAX, DataType{DataType::DECIMAL64, /*scale=*/6}), 6);
}

TEST(AggregateOutputTypeTest, MinAndMaxPreserveDecimal128)
{
  DataType const wide{DataType::DECIMAL128, 6};
  for (Fn function : {Fn::MIN, Fn::MAX}) {
    EXPECT_EQ(dbcompiler::aggregate_output_type(function, wide), wide);
  }
}

// The kind, size, and offset of one partial, for comparing a whole layout at once.
struct PartialPlacement {
  PartialAccumulator::Kind kind;
  SizeType size_bytes;
  SizeType offset_bytes;

  bool operator==(PartialPlacement const&) const = default;
};

std::vector<PartialPlacement> partial_placements(dbcompiler::AggregateLayout const& layout)
{
  std::vector<PartialPlacement> placements;
  for (PartialAccumulator const& partial : layout.partials) {
    placements.push_back({partial.kind, partial.size_bytes, partial.offset_bytes});
  }
  return placements;
}

// A 128-bit extremum is one 16-byte value that starts on a 16-byte boundary, which its
// compare-and-swap needs. The partials keep the order in which the aggregates ask for them, but
// the state holds these values first, ahead of the COUNT(*) that was asked for first, and its
// size is rounded up to a multiple of 16. MIN and MAX of the same input keep separate values.
TEST(AggregateLayoutTest, WideMinAndMaxComeFirstOnSixteenByteBoundaries)
{
  DataType const wide_type{DataType::DECIMAL128, 2};
  auto const wide = std::make_shared<ColumnRefExpression>(0u, wide_type);
  auto const layout =
    dbcompiler::build_aggregate_layout({count_star(), min(wide), max(wide), min(wide)});

  using Kind = PartialAccumulator::Kind;
  EXPECT_EQ(
    partial_placements(layout),
    (std::vector<PartialPlacement>{{Kind::count, 8, 32}, {Kind::min, 16, 0}, {Kind::max, 16, 16}}));
  EXPECT_EQ(layout.state_alignment, 16u);
  // The 40 bytes of values are rounded up to the next multiple of 16.
  EXPECT_EQ(layout.state_size_bytes, 48u);

  ASSERT_EQ(layout.outputs.size(), 4u);
  EXPECT_EQ(layout.outputs[0].count_partial_idx, 0u);
  EXPECT_EQ(layout.outputs[1].value_partial_idx, 1u);
  EXPECT_EQ(layout.outputs[2].value_partial_idx, 2u);
  EXPECT_EQ(layout.outputs[3].value_partial_idx, 1u);  // The repeated MIN shares the first one.
  EXPECT_EQ(layout.outputs[1].output_type, wide_type);
  EXPECT_EQ(layout.outputs[2].output_type, wide_type);

  // The local output has one column per partial, and a 128-bit value is one DECIMAL128 column.
  EXPECT_EQ(dbcompiler::partial_column_types(layout),
            (std::vector<DataType>{DataType{DataType::INT64}, wide_type, wide_type}));
}

// The 16-byte alignment and the rounding of the size appear only where they are needed.
TEST(AggregateLayoutTest, WideExtremumAlignmentOnlyWhereNeeded)
{
  using Kind = PartialAccumulator::Kind;
  auto const wide =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::DECIMAL128, /*scale=*/2});
  auto const narrow = decimal_column(1, 2);

  // Two 16-byte values already end on a 16-byte boundary. The 128-bit sum follows the maximum in
  // the state, although it was asked for first.
  auto const even = dbcompiler::build_aggregate_layout({sum(wide), max(wide)});
  EXPECT_EQ(partial_placements(even),
            (std::vector<PartialPlacement>{{Kind::sum, 16, 16}, {Kind::max, 16, 0}}));
  EXPECT_EQ(even.state_alignment, 16u);
  EXPECT_EQ(even.state_size_bytes, 32u);
  EXPECT_EQ(even.outputs[0].value_partial_idx, 0u);
  EXPECT_EQ(even.outputs[1].value_partial_idx, 1u);

  // Without a 128-bit minimum or maximum the state keeps the order of its aggregates, an 8-byte
  // alignment, and a size that may be an odd number of 8-byte words. A 128-bit sum does not
  // change that, because threads update its two halves separately.
  auto const unaligned = dbcompiler::build_aggregate_layout({count_star(), sum(wide)});
  EXPECT_EQ(partial_placements(unaligned),
            (std::vector<PartialPlacement>{{Kind::count, 8, 0}, {Kind::sum, 16, 8}}));
  EXPECT_EQ(unaligned.state_alignment, 8u);
  EXPECT_EQ(unaligned.state_size_bytes, 24u);

  auto const narrow_extrema = dbcompiler::build_aggregate_layout({min(narrow), max(narrow)});
  EXPECT_EQ(partial_placements(narrow_extrema),
            (std::vector<PartialPlacement>{{Kind::min, 8, 0}, {Kind::max, 8, 8}}));
  EXPECT_EQ(narrow_extrema.state_alignment, 8u);
  EXPECT_EQ(narrow_extrema.state_size_bytes, 16u);
}

TEST(AggregateOutputTypeTest, RejectsMissingAndNullableValueInputs)
{
  EXPECT_THROW((void)dbcompiler::aggregate_output_type(Fn::SUM, std::nullopt),
               dbcompiler::LogicError);
  EXPECT_THROW((void)dbcompiler::aggregate_output_type(
                 Fn::AVG, DataType{DataType::DECIMAL64, /*scale=*/2, /*nullable=*/true}),
               dbcompiler::NotImplementedError);
}

}  // namespace
