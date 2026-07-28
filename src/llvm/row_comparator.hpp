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
 * The helper has signature `bool dbc_string_column_equal(ptr lhs_columns, i32 lhs_data_slot,
 * i32 lhs_varlen_slot, i32 lhs_row, ptr rhs_columns, i32 rhs_data_slot, i32 rhs_varlen_slot,
 * i32 rhs_row)`. It compares the project StringView layout: short strings are masked-word
 * compares, and long strings compare ceil(len / 4) zero-padded 32-bit words from the varlen
 * buffers. The slots are runtime arguments so one body serves every string column.
 *
 * @param[in,out] module Module that owns the helper function.
 *
 * @return Existing or newly emitted helper function.
 */
[[nodiscard]] llvm::Function* emit_string_column_equal(llvm::Module& module);

}  // namespace dbcompiler
