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
#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/table.hpp>

#include <algorithm>
#include <memory>
#include <vector>

namespace dbcompiler {

namespace {

/// Whether a stream's encoding is one the backends can emit a read for.
bool is_emittable_codec(CodecSpec const& spec)
{
  return spec.kind() == CodecKind::plain || spec.kind() == CodecKind::for_bitpack ||
         spec.kind() == CodecKind::linear;
}

}  // namespace

void validate_column_descriptors(std::vector<ColumnDescriptor> const& descriptors,
                                 std::vector<SizeType> const& preload_columns)
{
  for (ColumnDescriptor const& descriptor : descriptors) {
    DBCOMPILER_EXPECTS(descriptor.has_pos_list || descriptor.pos_list_spec->is_plain(),
                       "validate_column_descriptors: position-list encoding declared on a column "
                       "without a position list");
  }
  for (SizeType const column_idx : preload_columns) {
    DBCOMPILER_EXPECTS(column_idx < descriptors.size(),
                       "validate_column_descriptors: preload column index has no descriptor");
  }
}

AccessPlan resolve_access(ColumnDescriptor const& descriptor,
                          ColumnSlots const& slots,
                          bool preloaded)
{
  DBCOMPILER_EXPECTS(
    descriptor.has_pos_list || descriptor.pos_list_spec->is_plain(),
    "resolve_access: position-list encoding declared on a column without a position list");
  DBCOMPILER_EXPECTS(is_emittable_codec(*descriptor.value_spec),
                     "resolve_access: unsupported data buffer codec",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(is_emittable_codec(*descriptor.pos_list_spec),
                     "resolve_access: unsupported position-list codec",
                     NotImplementedError);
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
    // The row addresses the position list; the value is gathered from the data buffer behind it,
    // which must therefore be plain and unstaged.
    DBCOMPILER_EXPECTS(descriptor.value_spec->is_plain(),
                       "resolve_access: gathering from a compressed data buffer is not supported",
                       NotImplementedError);

    DBCOMPILER_EXPECTS(descriptor.pos_list_spec->kind() != CodecKind::linear,
                       "resolve_access: LINEAR position lists are not supported",
                       NotImplementedError);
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

std::vector<AccessPlan> make_access_plans_from_index_sets(
  std::vector<DataType> const& column_types,
  std::vector<SizeType> const& preload_columns,
  std::vector<SizeType> const& bitpacked_columns,
  std::vector<SizeType> const& pos_list_columns)
{
  SizeType const num_columns = column_types.size();
  auto const expect_in_range = [num_columns](SizeType column_idx) {
    DBCOMPILER_EXPECTS(column_idx < num_columns,
                       "make_access_plans_from_index_sets: column index has no type");
  };

  std::vector<ColumnDescriptor> descriptors;
  descriptors.reserve(column_types.size());
  for (DataType const type : column_types) {
    descriptors.push_back(ColumnDescriptor{.type = type});
  }
  for (SizeType const column_idx : pos_list_columns) {
    expect_in_range(column_idx);
    descriptors[column_idx].has_pos_list = true;
  }
  auto const set_codec = [&](std::vector<SizeType> const& column_indices,
                             std::shared_ptr<CodecSpec const> const& spec) {
    for (SizeType const column_idx : column_indices) {
      expect_in_range(column_idx);
      ColumnDescriptor& descriptor = descriptors[column_idx];
      if (descriptor.has_pos_list) {
        descriptor.pos_list_spec = spec;
      } else {
        descriptor.value_spec = spec;
      }
    }
  };
  set_codec(bitpacked_columns, for_bitpack_spec());
  for (SizeType const column_idx : preload_columns) {
    expect_in_range(column_idx);
  }
  return make_access_plans(descriptors, preload_columns);
}

std::vector<AccessPlan> make_access_plans(std::vector<ColumnDescriptor> const& descriptors,
                                          std::vector<SizeType> const& preload_columns)
{
  for (SizeType const column_idx : preload_columns) {
    DBCOMPILER_EXPECTS(column_idx < descriptors.size(),
                       "make_access_plans: preload column index has no descriptor");
  }

  SlotMap const slot_map = make_slot_map(descriptors);
  std::vector<AccessPlan> plans;
  plans.reserve(descriptors.size());
  for (SizeType column_idx = 0; column_idx < descriptors.size(); ++column_idx) {
    bool const preloaded = std::find(preload_columns.begin(), preload_columns.end(), column_idx) !=
                           preload_columns.end();
    plans.push_back(
      resolve_access(descriptors[column_idx], slot_map.columns[column_idx], preloaded));
  }
  return plans;
}

}  // namespace dbcompiler
