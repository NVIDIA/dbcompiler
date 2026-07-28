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

#include <vector>

namespace dbcompiler {

SlotMap make_slot_map(std::vector<ColumnDescriptor> const& descriptors)
{
  SlotMap slot_map;
  slot_map.columns.reserve(descriptors.size());

  unsigned int next_slot = 0;
  for (ColumnDescriptor const& descriptor : descriptors) {
    ColumnSlots slots;
    // One slot per codec-tree node, in the pre-order the spec numbers them by, so a node's slot is
    // `data + preorder_offset`.
    slots.data           = next_slot;
    slots.num_data_slots = descriptor.value_spec->num_nodes();
    next_slot += slots.num_data_slots;

    if (descriptor.type.type_id() == DataType::STRING) { slots.varlen = next_slot++; }
    if (descriptor.has_pos_list) { slots.pos_list = next_slot++; }
    // Keyed on the schema, not on whether a mask is currently materialized; see the header.
    if (descriptor.type.nullable()) { slots.validity = next_slot++; }

    slot_map.columns.push_back(slots);
  }

  DBCOMPILER_EXPECTS(next_slot <= column_layout_max_slots,
                     "make_slot_map: column layout slot capacity exceeded");
  slot_map.num_slots = next_slot;
  return slot_map;
}

}  // namespace dbcompiler
