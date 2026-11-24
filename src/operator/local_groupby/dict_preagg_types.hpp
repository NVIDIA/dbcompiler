/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace dbcompiler {

/// Upper bound on the number of key columns for the dict-encoding preagg path.
constexpr unsigned dict_preagg_max_key_columns = 2;

/// Key position-list slots and cardinalities passed as __grid_constant__ to the dict-encoding
/// preagg aggregate kernel. The kernel reads each key's dictionary codes from its position-list
/// slot, so the host resolves that slot through the table's slot map and passes it here; a column
/// index would be useless on the device, where `ColumnLayout` has no per-column stride.
struct DictKeyColumns {
  unsigned int pos_list_slots[dict_preagg_max_key_columns];
  unsigned int cardinalities[dict_preagg_max_key_columns];
  unsigned int num_keys;
};

}  // namespace dbcompiler
