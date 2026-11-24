/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/plan/tma_preload.hpp>

#include <cstddef>

namespace dbcompiler {

std::string unstageable_reason(ColumnDescriptor const& descriptor)
{
  // Position-list-backed columns stage fixed-width indices.
  if (descriptor.has_pos_list) {
    switch (descriptor.pos_list_spec->kind()) {
      case CodecKind::rle: return "an RLE position list";
      case CodecKind::delta_bitpack: return "a delta-bitpacked position list";
      default: return {};
    }
  }
  if (!descriptor.type.is_fixed_width()) {
    return "variable-length values not reached through a position list";
  }
  std::size_t const elem_size = fixed_element_size(descriptor.type.type_id());
  if (elem_size == 0 || elem_size > 8) { return "values wider than 8 bytes"; }
  switch (descriptor.value_spec->kind()) {
    // RLE payloads are indexed by run rather than row.
    case CodecKind::rle: return "an RLE value stream";
    // Delta decoding depends on preceding values.
    case CodecKind::delta_bitpack: return "a delta-bitpacked value stream";
    default: return {};
  }
}

}  // namespace dbcompiler
