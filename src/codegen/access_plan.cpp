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

#include <dbcompiler/codegen/access_plan.hpp>
#include <dbcompiler/compression/column_encoding.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/table.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dbcompiler {

namespace {

/// Whether a stream's encoding is one the backends can emit a read for.
bool is_emittable_codec(CodecSpec const& spec)
{
  return spec.kind() == CodecKind::plain || spec.kind() == CodecKind::for_bitpack ||
         spec.kind() == CodecKind::linear;
}

/**
 * @brief Names the part of a column's shape no generated read covers, empty when one does.
 *
 * Sole statement of what `resolve_access` can emit, so the predicate `is_directly_readable` and the
 * gate `resolve_access` itself passes through cannot come to disagree about it.
 */
std::string unreadable_stream(ColumnDescriptor const& descriptor)
{
  if (!is_emittable_codec(*descriptor.value_spec)) {
    return "a " + descriptor.value_spec->serialize() + " value stream";
  }
  if (!is_emittable_codec(*descriptor.pos_list_spec)) {
    return "a " + descriptor.pos_list_spec->serialize() + " position list";
  }
  if (!descriptor.has_pos_list) { return {}; }

  // The row addresses the position list; the value is gathered from the data buffer behind it,
  // which must therefore be plain and unstaged.
  if (!descriptor.value_spec->is_plain()) {
    return "a " + descriptor.value_spec->serialize() + " value stream behind a position list";
  }

  if (descriptor.pos_list_spec->kind() == CodecKind::linear) {
    return "a " + descriptor.pos_list_spec->serialize() + " position list to gather through";
  }
  return {};
}

/// Refuses a shape while the caller's name is still around to say who wanted it.
void expect_directly_readable(ColumnDescriptor const& descriptor, std::string_view context)
{
  validate_column_encoding(descriptor.encoding(), context);
  std::string const unreadable = unreadable_stream(descriptor);
  DBCOMPILER_EXPECTS(
    unreadable.empty(),
    "no generated read exists for " + unreadable + " (" + std::string{context} + ")",
    NotImplementedError);
}

}  // namespace

void validate_column_descriptors(std::vector<ColumnDescriptor> const& descriptors,
                                 std::vector<SizeType> const& preload_columns)
{
  for (ColumnDescriptor const& descriptor : descriptors) {
    validate_column_encoding(descriptor.encoding(), "validate_column_descriptors");
  }
  for (SizeType const column_idx : preload_columns) {
    DBCOMPILER_EXPECTS(column_idx < descriptors.size(),
                       "validate_column_descriptors: preload column index has no descriptor");
  }
}

bool is_directly_readable(ColumnDescriptor const& descriptor)
{ return unreadable_stream(descriptor).empty(); }

AccessPlan resolve_access(ColumnDescriptor const& descriptor,
                          ColumnSlots const& slots,
                          bool preloaded)
{
  expect_directly_readable(descriptor, "resolve_access");
  // The assignment is keyed on the same descriptor, so a slot count that disagrees with the spec's
  // node count means the two were built from different descriptions of this column -- exactly the
  // drift the slot map exists to prevent. Every node after the first would read the wrong slot.
  DBCOMPILER_EXPECTS(
    slots.data != no_slot && slots.num_data_slots == descriptor.value_spec->num_nodes(),
    "resolve_access: the slot assignment does not match the value's codec tree");
  DBCOMPILER_EXPECTS(descriptor.type.type_id() != DataType::STRING || slots.varlen != no_slot,
                     "resolve_access: the slot assignment gave this STRING column no varlen slot");
  DBCOMPILER_EXPECTS(!descriptor.has_pos_list || slots.pos_list != no_slot,
                     "resolve_access: the slot assignment gave this position-list-backed column no "
                     "position-list slot");
  DBCOMPILER_EXPECTS(!descriptor.type.nullable() || slots.validity != no_slot,
                     "resolve_access: the slot assignment gave this nullable column no validity "
                     "slot");

  AccessPlan plan{.route         = AccessRoute::direct,
                  .row_slot      = {},
                  .data_slot     = slots.data,
                  .varlen_slot   = slots.varlen,
                  .validity_slot = slots.validity};

  if (descriptor.has_pos_list) {
    plan.route    = AccessRoute::gather_pos_list;
    plan.row_slot = {.slot_idx  = slots.pos_list,
                     .preloaded = preloaded,
                     .codec     = descriptor.pos_list_spec->kind()};
  } else {
    plan.route    = AccessRoute::direct;
    plan.row_slot = {
      .slot_idx = slots.data, .preloaded = preloaded, .codec = descriptor.value_spec->kind()};
  }
  return plan;
}

std::vector<std::optional<AccessPlan>> make_access_plans(
  std::vector<ColumnDescriptor> const& descriptors, std::vector<SizeType> const& preload_columns)
{
  for (SizeType const column_idx : preload_columns) {
    DBCOMPILER_EXPECTS(column_idx < descriptors.size(),
                       "make_access_plans: preload column index has no descriptor");
  }

  SlotMap const slot_map = make_slot_map(descriptors);
  std::vector<std::optional<AccessPlan>> plans;
  plans.reserve(descriptors.size());
  for (SizeType column_idx = 0; column_idx < descriptors.size(); ++column_idx) {
    // Slots are assigned across the whole table, so a column that cannot be read still occupies its
    // own; skipping it here would shift every later column's slots.
    if (!is_directly_readable(descriptors[column_idx])) {
      plans.emplace_back(std::nullopt);
      continue;
    }
    bool const preloaded = std::find(preload_columns.begin(), preload_columns.end(), column_idx) !=
                           preload_columns.end();
    plans.push_back(
      resolve_access(descriptors[column_idx], slot_map.columns[column_idx], preloaded));
  }
  return plans;
}

}  // namespace dbcompiler
