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

#include "row_comparator.hpp"

#include "table.hpp"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

namespace dbcompiler {

llvm::Function* emit_string_column_equal(llvm::Module& module)
{
  auto& context = module.getContext();
  if (auto* existing = module.getFunction("dbc_string_column_equal")) { return existing; }

  auto* i1_ty  = llvm::Type::getInt1Ty(context);
  auto* i8_ty  = llvm::Type::getInt8Ty(context);
  auto* i32_ty = llvm::Type::getInt32Ty(context);
  auto* i64_ty = llvm::Type::getInt64Ty(context);
  auto* ptr_ty = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(i1_ty, {i64_ty, ptr_ty, i64_ty, ptr_ty}, false);
  auto* func    = llvm::Function::Create(
    func_ty, llvm::Function::InternalLinkage, "dbc_string_column_equal", &module);
  auto args_it   = func->arg_begin();
  auto* lhs_word = &*args_it++;
  lhs_word->setName("lhs_word");
  auto* lhs_varlen_slot_ptr = &*args_it++;
  lhs_varlen_slot_ptr->setName("lhs_varlen_slot_ptr");
  auto* rhs_word = &*args_it++;
  rhs_word->setName("rhs_word");
  auto* rhs_varlen_slot_ptr = &*args_it++;
  rhs_varlen_slot_ptr->setName("rhs_varlen_slot_ptr");

  auto* entry    = llvm::BasicBlock::Create(context, "entry", func);
  auto* len_ok   = llvm::BasicBlock::Create(context, "len.ok", func);
  auto* short_bb = llvm::BasicBlock::Create(context, "short", func);
  auto* long_bb  = llvm::BasicBlock::Create(context, "long", func);
  auto* loop_hdr = llvm::BasicBlock::Create(context, "loop.header", func);
  auto* loop_bdy = llvm::BasicBlock::Create(context, "loop.body", func);
  auto* true_bb  = llvm::BasicBlock::Create(context, "ret.true", func);
  auto* false_bb = llvm::BasicBlock::Create(context, "ret.false", func);
  auto* merge    = llvm::BasicBlock::Create(context, "merge", func);

  llvm::IRBuilder<> builder{entry};
  auto* mask16  = llvm::ConstantInt::get(i64_ty, 0xFFFFu);
  auto* lhs_len = builder.CreateAnd(lhs_word, mask16, "lhs_len");
  auto* rhs_len = builder.CreateAnd(rhs_word, mask16, "rhs_len");
  builder.CreateCondBr(builder.CreateICmpEQ(lhs_len, rhs_len, "len_eq"), len_ok, false_bb);

  builder.SetInsertPoint(len_ok);
  auto* is_short = builder.CreateICmpULE(lhs_len, llvm::ConstantInt::get(i64_ty, 6), "is_short");
  builder.CreateCondBr(is_short, short_bb, long_bb);

  builder.SetInsertPoint(short_bb);
  auto* mask     = emit_short_string_mask(builder, context, lhs_len);
  auto* short_eq = builder.CreateICmpEQ(
    builder.CreateAnd(lhs_word, mask), builder.CreateAnd(rhs_word, mask), "short_eq");
  builder.CreateBr(merge);

  builder.SetInsertPoint(long_bb);
  auto* lhs_varlen = builder.CreateLoad(ptr_ty, lhs_varlen_slot_ptr, "lhs_varlen");
  auto* rhs_varlen = builder.CreateLoad(ptr_ty, rhs_varlen_slot_ptr, "rhs_varlen");
  auto* lhs_base =
    builder.CreateInBoundsGEP(i8_ty, lhs_varlen, builder.CreateLShr(lhs_word, 16), "lhs_base");
  auto* rhs_base =
    builder.CreateInBoundsGEP(i8_ty, rhs_varlen, builder.CreateLShr(rhs_word, 16), "rhs_base");
  auto* num_words = builder.CreateTrunc(
    builder.CreateLShr(builder.CreateAdd(lhs_len, llvm::ConstantInt::get(i64_ty, 3)), 2),
    i32_ty,
    "num_words");
  builder.CreateBr(loop_hdr);

  builder.SetInsertPoint(loop_hdr);
  auto* index = builder.CreatePHI(i32_ty, 2, "i");
  index->addIncoming(llvm::ConstantInt::get(i32_ty, 0), long_bb);
  builder.CreateCondBr(builder.CreateICmpULT(index, num_words, "loop_cond"), loop_bdy, true_bb);

  builder.SetInsertPoint(loop_bdy);
  auto* lhs_w =
    builder.CreateLoad(i32_ty, builder.CreateInBoundsGEP(i32_ty, lhs_base, index), "lhs_w");
  auto* rhs_w =
    builder.CreateLoad(i32_ty, builder.CreateInBoundsGEP(i32_ty, rhs_base, index), "rhs_w");
  auto* index_next = builder.CreateAdd(index, llvm::ConstantInt::get(i32_ty, 1), "i_next");
  index->addIncoming(index_next, loop_bdy);
  builder.CreateCondBr(builder.CreateICmpEQ(lhs_w, rhs_w, "word_eq"), loop_hdr, false_bb);

  builder.SetInsertPoint(true_bb);
  builder.CreateBr(merge);
  builder.SetInsertPoint(false_bb);
  builder.CreateBr(merge);

  builder.SetInsertPoint(merge);
  auto* result = builder.CreatePHI(i1_ty, 3, "equal");
  result->addIncoming(short_eq, short_bb);
  result->addIncoming(llvm::ConstantInt::getTrue(context), true_bb);
  result->addIncoming(llvm::ConstantInt::getFalse(context), false_bb);
  builder.CreateRet(result);
  return func;
}

}  // namespace dbcompiler
