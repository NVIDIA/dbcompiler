/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/error.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Value.h>

#include <cstddef>

namespace dbcompiler {

/** Emits a Boolean AND/OR, evaluating the right side only when the left side cannot decide it. */
template <typename EmitLeft, typename EmitRight>
llvm::Value* emit_short_circuit_boolean(llvm::IRBuilder<>& builder,
                                        bool conjunction,
                                        EmitLeft emit_left,
                                        EmitRight emit_right)
{
  llvm::Value* left          = emit_left();
  llvm::LLVMContext& context = builder.getContext();
  llvm::BasicBlock* left_end = builder.GetInsertBlock();
  llvm::Function* function   = left_end->getParent();
  llvm::BasicBlock* right_block =
    llvm::BasicBlock::Create(context, conjunction ? "and_rhs" : "or_rhs", function);
  llvm::BasicBlock* merge =
    llvm::BasicBlock::Create(context, conjunction ? "and_merge" : "or_merge", function);
  builder.CreateCondBr(left, conjunction ? right_block : merge, conjunction ? merge : right_block);
  builder.SetInsertPoint(right_block);
  llvm::Value* right          = emit_right();
  llvm::BasicBlock* right_end = builder.GetInsertBlock();
  builder.CreateBr(merge);
  builder.SetInsertPoint(merge);
  llvm::PHINode* result = builder.CreatePHI(builder.getInt1Ty(), 2);
  result->addIncoming(builder.getInt1(!conjunction), left_end);
  result->addIncoming(right, right_end);
  return result;
}

/// Emits an ordered conjunction without evaluating a term after an earlier term is false.
/// Every term except the last branches to `false_block` or a new block for the next term. The
/// returned final term remains unterminated so the caller can return it or branch to further work.
///
/// entry:
///   %a = ...
///   br i1 %a, label %next1, label %false
/// next1:
///   %b = ...
///   br i1 %b, label %next2, label %false
/// next2:
///   %c = ...
///   ; caller decides how to branch/return %c
template <typename EmitCondition>
llvm::Value* emit_short_circuit_and_terms(llvm::IRBuilder<>& builder,
                                          std::size_t condition_count,
                                          llvm::BasicBlock* false_block,
                                          char const* next_block_name,
                                          EmitCondition emit_condition)
{
  DBCOMPILER_EXPECTS(condition_count > 0, "short-circuit conjunction must have a term");
  for (std::size_t condition_idx = 0; condition_idx < condition_count; ++condition_idx) {
    llvm::Value* condition = emit_condition(condition_idx);
    DBCOMPILER_EXPECTS(condition->getType()->isIntegerTy(1),
                       "short-circuit conjunction term must have BOOL type");
    if (condition_idx + 1 == condition_count) { return condition; }

    DBCOMPILER_EXPECTS(false_block != nullptr,
                       "multi-term short-circuit conjunction needs a false block");
    llvm::BasicBlock* condition_block = builder.GetInsertBlock();
    llvm::Function* function          = condition_block->getParent();
    llvm::BasicBlock* next_block =
      llvm::BasicBlock::Create(builder.getContext(), next_block_name, function);
    builder.CreateCondBr(condition, next_block, false_block);
    builder.SetInsertPoint(next_block);
  }
  return nullptr;
}

}  // namespace dbcompiler
