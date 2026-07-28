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
 * @brief Emits IR to load the 8-byte StringView word from a string column's value slot.
 *
 * The slot and row are runtime i32 values so one emitted helper body can serve every string
 * column. `columns` addresses the layout's `buffer_ptr` array, which a column contributes a
 * variable number of slots to, so the caller resolves the slot through the column's `AccessPlan`
 * rather than deriving it from a column index here.
 *
 * @param[in,out] builder IR builder positioned at the insertion point for the load sequence.
 * @param[in] columns Pointer to the table's buffer-pointer slot array.
 * @param[in] data_slot Runtime slot index of the column's StringView words.
 * @param[in] row Runtime row index.
 * @param[in] i64_ty i64 element type for the StringView word.
 * @param[in] ptr_ty Opaque pointer type for slot loads.
 *
 * @return Loaded StringView word.
 */
[[nodiscard]] llvm::Value* emit_load_string_word(llvm::IRBuilder<>& builder,
                                                 llvm::Value* columns,
                                                 llvm::Value* data_slot,
                                                 llvm::Value* row,
                                                 llvm::Type* i64_ty,
                                                 llvm::Type* ptr_ty);

/**
 * @brief Emits IR to load the varlen byte-buffer pointer from a string column's varlen slot.
 *
 * @param[in,out] builder IR builder positioned at the insertion point for the load sequence.
 * @param[in] columns Pointer to the table's buffer-pointer slot array.
 * @param[in] varlen_slot Runtime slot index of the column's varlen byte heap.
 * @param[in] ptr_ty Opaque pointer type for slot loads.
 *
 * @return Loaded varlen byte-buffer pointer.
 */
[[nodiscard]] llvm::Value* emit_load_string_varlen(llvm::IRBuilder<>& builder,
                                                   llvm::Value* columns,
                                                   llvm::Value* varlen_slot,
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
