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

#include <dbcompiler/types.hpp>

#include <llvm/IR/IRBuilder.h>

namespace llvm {
class LLVMContext;
class Type;
class Value;
}  // namespace llvm

namespace dbcompiler {

/**
 * @brief Emits IR to load a fixed-width value from a table column data slot at a row index.
 *
 * Follows the project-wide 4-slot column layout, where slot `4 * column_idx` is the data pointer.
 *
 * @param[in,out] builder IR builder positioned at the insertion point for the load sequence.
 * @param[in] columns Pointer to the table column-slot array.
 * @param[in] row_idx Row index to load.
 * @param[in] column_idx Input column index.
 * @param[in] elem_ty Element type for the data load.
 * @param[in] ptr_ty Opaque pointer type for slot loads.
 *
 * @return Loaded fixed-width value.
 */
[[nodiscard]] llvm::Value* emit_load_fixed_width_column(llvm::IRBuilder<>& builder,
                                                        llvm::Value* columns,
                                                        llvm::Value* row_idx,
                                                        SizeType column_idx,
                                                        llvm::Type* elem_ty,
                                                        llvm::Type* ptr_ty);

/**
 * @brief Emits IR to load the 8-byte StringView word from a string column.
 *
 * The column and row are runtime i32 values so one emitted helper body can serve every string
 * column.
 *
 * @param[in,out] builder IR builder positioned at the insertion point for the load sequence.
 * @param[in] columns Pointer to the table column-slot array.
 * @param[in] col Runtime string column index.
 * @param[in] row Runtime row index.
 * @param[in] i64_ty i64 element type for the StringView word.
 * @param[in] i32_ty i32 type for slot arithmetic.
 * @param[in] ptr_ty Opaque pointer type for slot loads.
 *
 * @return Loaded StringView word.
 */
[[nodiscard]] llvm::Value* emit_load_string_word(llvm::IRBuilder<>& builder,
                                                 llvm::Value* columns,
                                                 llvm::Value* col,
                                                 llvm::Value* row,
                                                 llvm::Type* i64_ty,
                                                 llvm::Type* i32_ty,
                                                 llvm::Type* ptr_ty);

/**
 * @brief Emits IR to load the varlen byte-buffer pointer for a string column.
 *
 * @param[in,out] builder IR builder positioned at the insertion point for the load sequence.
 * @param[in] columns Pointer to the table column-slot array.
 * @param[in] col Runtime string column index.
 * @param[in] i32_ty i32 type for slot arithmetic.
 * @param[in] ptr_ty Opaque pointer type for slot loads.
 *
 * @return Loaded varlen byte-buffer pointer.
 */
[[nodiscard]] llvm::Value* emit_load_string_varlen(llvm::IRBuilder<>& builder,
                                                   llvm::Value* columns,
                                                   llvm::Value* col,
                                                   llvm::Type* i32_ty,
                                                   llvm::Type* ptr_ty);

/**
 * @brief Emits an i64 mask covering a short string's meaningful StringView bits.
 *
 * The mask covers the 2-byte length field plus `length_i64` inline character bytes. At length 6
 * all 64 bits are significant, so the shift is guarded.
 *
 * @param[in,out] builder IR builder positioned at the insertion point for the mask.
 * @param[in] context LLVM context for i64 constants.
 * @param[in] length_i64 Runtime short-string length.
 *
 * @return i64 mask value.
 */
[[nodiscard]] llvm::Value* emit_short_string_mask(llvm::IRBuilder<>& builder,
                                                  llvm::LLVMContext& context,
                                                  llvm::Value* length_i64);

}  // namespace dbcompiler
