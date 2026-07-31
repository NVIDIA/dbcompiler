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
