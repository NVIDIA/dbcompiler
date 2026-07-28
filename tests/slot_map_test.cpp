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

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <vector>

namespace {

using dbcompiler::ColumnDescriptor;
using dbcompiler::ColumnSlots;
using dbcompiler::DataType;
using dbcompiler::make_slot_map;
using dbcompiler::no_slot;
using dbcompiler::SlotMap;

ColumnDescriptor plain_column(DataType::TypeId type_id, bool nullable = false)
{ return ColumnDescriptor{.type = DataType{type_id, nullable}}; }

TEST(SlotMapTest, APlainNonNullableColumnCostsExactlyOneSlot)
{
  SlotMap const slot_map = make_slot_map({plain_column(DataType::INT64)});
  EXPECT_EQ(slot_map.num_slots, 1u);
  EXPECT_EQ(slot_map.columns[0].data, 0u);
  EXPECT_EQ(slot_map.columns[0].num_data_slots, 1u);
  EXPECT_EQ(slot_map.columns[0].varlen, no_slot);
  EXPECT_EQ(slot_map.columns[0].pos_list, no_slot);
  EXPECT_EQ(slot_map.columns[0].validity, no_slot);
}

TEST(SlotMapTest, AssignsBuffersInTheCanonicalOrder)
{
  // The one column that needs every buffer: a nullable STRING read through a position list.
  ColumnDescriptor descriptor = plain_column(DataType::STRING, /*nullable=*/true);
  descriptor.has_pos_list     = true;
  ColumnSlots const slots     = make_slot_map({descriptor}).columns[0];
  // Value, then varlen, then position list, then validity.
  EXPECT_EQ(slots.data, 0u);
  EXPECT_EQ(slots.varlen, 1u);
  EXPECT_EQ(slots.pos_list, 2u);
  EXPECT_EQ(slots.validity, 3u);
}

TEST(SlotMapTest, OnlyStringColumnsGetAVarlenSlot)
{
  SlotMap const slot_map =
    make_slot_map({plain_column(DataType::INT64), plain_column(DataType::STRING)});
  EXPECT_EQ(slot_map.columns[0].varlen, no_slot);
  EXPECT_NE(slot_map.columns[1].varlen, no_slot);
  EXPECT_EQ(slot_map.num_slots, 3u);
}

TEST(SlotMapTest, OnlyPositionListBackedColumnsGetAPositionListSlot)
{
  ColumnDescriptor indirected = plain_column(DataType::INT64);
  indirected.has_pos_list     = true;
  SlotMap const slot_map      = make_slot_map({plain_column(DataType::INT64), indirected});
  EXPECT_EQ(slot_map.columns[0].pos_list, no_slot);
  EXPECT_EQ(slot_map.columns[1].pos_list, 2u);
  EXPECT_EQ(slot_map.num_slots, 3u);
}

TEST(SlotMapTest, ValiditySlotFollowsSchemaNullabilityNotMaskPresence)
{
  // Descriptors deliberately carry no notion of whether a mask is materialized: a nullable column
  // always gets its slot and stores a null pointer when the mask is absent, so the layout's shape
  // stays stable across runs of one compiled kernel.
  SlotMap const slot_map = make_slot_map({plain_column(DataType::INT64, /*nullable=*/false),
                                          plain_column(DataType::INT64, /*nullable=*/true)});
  EXPECT_EQ(slot_map.columns[0].validity, no_slot);
  EXPECT_EQ(slot_map.columns[1].validity, 2u);
}

TEST(SlotMapTest, SlotsAccumulateAcrossColumnsOfMixedShape)
{
  ColumnDescriptor dict_string = plain_column(DataType::STRING);
  dict_string.has_pos_list     = true;
  SlotMap const slot_map       = make_slot_map(
    {plain_column(DataType::DATE), dict_string, plain_column(DataType::INT64, /*nullable=*/true)});
  EXPECT_EQ(slot_map.columns[0].data, 0u);  // 1 slot
  EXPECT_EQ(slot_map.columns[1].data, 1u);  // 3 slots: value, varlen, position list
  EXPECT_EQ(slot_map.columns[1].varlen, 2u);
  EXPECT_EQ(slot_map.columns[1].pos_list, 3u);
  EXPECT_EQ(slot_map.columns[2].data, 4u);  // 2 slots: value, validity
  EXPECT_EQ(slot_map.columns[2].validity, 5u);
  EXPECT_EQ(slot_map.num_slots, 6u);
}

TEST(SlotMapTest, CompactAssignmentCarriesFarMoreColumnsThanTheFixedStride)
{
  // The point of the variable-slot layout: an all-plain, non-nullable input costs one slot per
  // column instead of four, so the same parameter budget holds four times as many columns.
  std::vector<ColumnDescriptor> descriptors(dbcompiler::column_layout_max_slots,
                                            plain_column(DataType::INT64));
  SlotMap const slot_map = make_slot_map(descriptors);
  EXPECT_EQ(slot_map.num_slots, descriptors.size());
}

TEST(SlotMapTest, RejectsAnAssignmentThatExceedsTheLayoutCapacity)
{
  // One slot past the budget, from the cheapest possible column, so the rejection is about the
  // total and not about any one column's shape.
  std::vector<ColumnDescriptor> descriptors(dbcompiler::column_layout_max_slots + 1u,
                                            plain_column(DataType::INT64));
  EXPECT_THROW((void)make_slot_map(descriptors), dbcompiler::LogicError);
}

TEST(SlotMapTest, TheBudgetIsSlotsAndNotColumns)
{
  // A column needing every buffer costs four slots, so the same budget carries a quarter as many
  // of them: capacity is spent per buffer, never per column.
  ColumnDescriptor wide = plain_column(DataType::STRING, /*nullable=*/true);
  wide.has_pos_list     = true;
  std::vector<ColumnDescriptor> descriptors(dbcompiler::column_layout_max_slots / 4u, wide);
  EXPECT_EQ(make_slot_map(descriptors).num_slots, dbcompiler::column_layout_max_slots);

  descriptors.push_back(wide);
  EXPECT_THROW((void)make_slot_map(descriptors), dbcompiler::LogicError);
}

TEST(SlotMapTest, AnEmptyTableAssignsNoSlots)
{
  SlotMap const slot_map = make_slot_map({});
  EXPECT_TRUE(slot_map.columns.empty());
  EXPECT_EQ(slot_map.num_slots, 0u);
}

}  // namespace
