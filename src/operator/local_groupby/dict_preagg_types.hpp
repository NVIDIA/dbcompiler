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
