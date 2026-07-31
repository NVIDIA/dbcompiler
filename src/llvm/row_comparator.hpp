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

namespace llvm {
class Function;
class Module;
}  // namespace llvm

namespace dbcompiler {

/**
 * @brief Defines or returns the internal string-column equality helper.
 *
 * The helper has signature
 * `bool dbc_string_column_equal(i64 lhs_word, ptr lhs_varlen_slot_ptr, i64 rhs_word,
 * ptr rhs_varlen_slot_ptr)`. The caller resolves both StringView words and varlen slot addresses
 * through their column access plans before calling the helper. Length mismatches and short strings
 * do not load either varlen slot; long strings load both and compare ceil(len / 4) zero-padded
 * 32-bit words from the varlen buffers.
 *
 * @param[in,out] module Module that owns the helper function.
 *
 * @return Existing or newly emitted helper function.
 */
[[nodiscard]] llvm::Function* emit_string_column_equal(llvm::Module& module);

}  // namespace dbcompiler
