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

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/types.hpp>

#include <memory>

namespace dbcompiler {

/**
 * @brief Plan-time description of one column flowing between operators.
 *
 * A descriptor says everything code generation needs to know about a column before any data
 * exists: its element type, whether its rows indirect through a position list, and how its value
 * and position-list streams are encoded. Physical choices that are not properties of the column,
 * such as which columns a kernel stages into shared memory, stay separate and are passed alongside
 * the descriptors.
 *
 * The encodings are `CodecSpec` pointers rather than tags, which is what lets a descriptor name a
 * cascade. They are never null: an unencoded stream carries the shared plain spec, so every
 * consumer can ask a spec its shape without first asking whether there is one.
 *
 * Descriptors are the single source of truth from which `AccessPlan`s and layout slot assignments
 * are derived, so the routing seen by the LLVM and NVRTC backends cannot drift from what the layout
 * builder produced. They are currently constructed by hand at query assembly sites; the plan layer
 * will derive them per operator from its children.
 */
struct ColumnDescriptor {
  DataType type;              ///< Element type; carries schema nullability.
  bool has_pos_list = false;  ///< Rows indirect through a position list.
  /// Encoding of the fixed-width value stream.
  std::shared_ptr<CodecSpec const> value_spec = plain_spec();
  /// Encoding of the position-list stream; meaningful only when `has_pos_list`.
  std::shared_ptr<CodecSpec const> pos_list_spec = plain_spec();
};

}  // namespace dbcompiler
