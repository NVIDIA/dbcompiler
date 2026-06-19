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

#include "table.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Type.h>

namespace dbcompiler {

llvm::Value* emit_load_fixed_width_column(llvm::IRBuilder<>& builder,
                                          llvm::Value* columns,
                                          llvm::Value* row_idx,
                                          SizeType column_idx,
                                          llvm::Type* elem_ty,
                                          llvm::Type* ptr_ty)
{
  unsigned const data_slot = 4u * column_idx;
  auto* slot_ptr = builder.CreateConstInBoundsGEP1_32(ptr_ty, columns, data_slot, "key_col_slot");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "key_col_data");
  auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, data_ptr, row_idx, "key_col_elem");
  return builder.CreateLoad(elem_ty, elem_ptr, "key_col_value");
}

llvm::Value* emit_load_string_word(llvm::IRBuilder<>& builder,
                                   llvm::Value* columns,
                                   llvm::Value* col,
                                   llvm::Value* row,
                                   llvm::Type* i64_ty,
                                   llvm::Type* i32_ty,
                                   llvm::Type* ptr_ty)
{
  auto* slot     = builder.CreateMul(col, llvm::ConstantInt::get(i32_ty, 4), "str_data_slot");
  auto* slot_ptr = builder.CreateInBoundsGEP(ptr_ty, columns, slot, "str_col_slot");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "str_col_data");
  auto* elem_ptr = builder.CreateInBoundsGEP(i64_ty, data_ptr, row, "str_word_ptr");
  return builder.CreateLoad(i64_ty, elem_ptr, "str_word");
}

llvm::Value* emit_load_string_varlen(llvm::IRBuilder<>& builder,
                                     llvm::Value* columns,
                                     llvm::Value* col,
                                     llvm::Type* i32_ty,
                                     llvm::Type* ptr_ty)
{
  auto* slot     = builder.CreateAdd(builder.CreateMul(col, llvm::ConstantInt::get(i32_ty, 4)),
                                     llvm::ConstantInt::get(i32_ty, 1),
                                     "str_varlen_slot");
  auto* slot_ptr = builder.CreateInBoundsGEP(ptr_ty, columns, slot, "str_varlen_col_slot");
  return builder.CreateLoad(ptr_ty, slot_ptr, "str_varlen");
}

llvm::Value* emit_short_string_mask(llvm::IRBuilder<>& builder,
                                    llvm::LLVMContext& context,
                                    llvm::Value* length_i64)
{
  auto* i64_ty = llvm::Type::getInt64Ty(context);
  auto* bits   = builder.CreateAdd(builder.CreateMul(length_i64, llvm::ConstantInt::get(i64_ty, 8)),
                                   llvm::ConstantInt::get(i64_ty, 16),
                                   "mask_bits");
  auto* full   = builder.CreateICmpUGE(bits, llvm::ConstantInt::get(i64_ty, 64), "mask_full");
  auto* shamt =
    builder.CreateSelect(full, llvm::ConstantInt::get(i64_ty, 0), bits, "mask_shift_guarded");
  auto* ones = builder.CreateSub(builder.CreateShl(llvm::ConstantInt::get(i64_ty, 1), shamt),
                                 llvm::ConstantInt::get(i64_ty, 1),
                                 "mask_ones");
  return builder.CreateSelect(full, llvm::ConstantInt::getAllOnesValue(i64_ty), ones, "short_mask");
}

}  // namespace dbcompiler
