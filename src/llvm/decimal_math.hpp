/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <dbcompiler/error.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>

#include <cstdint>

namespace dbcompiler {

inline int64_t decimal_scale_factor(int64_t exponent)
{
  DBCOMPILER_EXPECTS(exponent >= 0 && exponent <= 18,
                     "decimal scale-factor exponent must be between 0 and 18");
  int64_t factor = 1;
  for (int64_t decimal_place = 0; decimal_place < exponent; ++decimal_place) {
    factor *= 10;
  }
  return factor;
}

// The numerator may be signed. The denominator must be nonnegative. A zero denominator returns 0.
// Binary long division keeps the ratio in integer arithmetic until the final rounding to binary64.
// Converting the numerator to binary64 first could round the result twice.
inline llvm::Value* emit_integer_ratio(llvm::IRBuilder<>& caller,
                                       llvm::Value* numerator,
                                       llvm::Value* denominator)
{
  llvm::LLVMContext& context = caller.getContext();
  llvm::Module* module       = caller.GetInsertBlock()->getParent()->getParent();
  llvm::Type* wide_type      = llvm::Type::getInt128Ty(context);
  llvm::Function* function   = module->getFunction("dbc_integer_ratio");
  if (!function) {
    function = llvm::Function::Create(
      llvm::FunctionType::get(caller.getDoubleTy(), {wide_type, wide_type}, false),
      llvm::Function::InternalLinkage,
      "dbc_integer_ratio",
      module);
    llvm::Value* value   = function->getArg(0);
    llvm::Value* divisor = function->getArg(1);
    llvm::IRBuilder<> builder{llvm::BasicBlock::Create(context, "entry", function)};
    llvm::Value* zero               = llvm::ConstantInt::get(wide_type, 0);
    llvm::BasicBlock* empty         = llvm::BasicBlock::Create(context, "zero", function);
    llvm::BasicBlock* check_divisor = llvm::BasicBlock::Create(context, "divisor", function);
    llvm::BasicBlock* prepare       = llvm::BasicBlock::Create(context, "prepare", function);
    builder.CreateCondBr(builder.CreateICmpEQ(value, zero), empty, check_divisor);
    builder.SetInsertPoint(check_divisor);
    builder.CreateCondBr(builder.CreateICmpEQ(divisor, zero), empty, prepare);
    builder.SetInsertPoint(empty);
    builder.CreateRet(llvm::ConstantFP::get(builder.getDoubleTy(), 0.0));
    builder.SetInsertPoint(prepare);
    llvm::Value* negative  = builder.CreateICmpSLT(value, zero);
    llvm::Value* magnitude = builder.CreateSelect(negative, builder.CreateNeg(value), value);
    llvm::Function* count_zeros =
      llvm::Intrinsic::getOrInsertDeclaration(module, llvm::Intrinsic::ctlz, {wide_type});
    llvm::Value* numerator_zeros = builder.CreateCall(count_zeros, {magnitude, builder.getFalse()});
    llvm::Value* denominator_zeros = builder.CreateCall(count_zeros, {divisor, builder.getFalse()});
    llvm::Value* exponent          = builder.CreateTrunc(
      builder.CreateSub(denominator_zeros, numerator_zeros), builder.getInt32Ty());
    llvm::Value* positive_exponent = builder.CreateICmpSGE(exponent, builder.getInt32(0));
    llvm::Value* numerator_shift =
      builder.CreateSelect(positive_exponent, builder.getInt32(0), builder.CreateNeg(exponent));
    llvm::Value* denominator_shift =
      builder.CreateSelect(positive_exponent, exponent, builder.getInt32(0));
    llvm::Value* normalized_numerator =
      builder.CreateShl(magnitude, builder.CreateZExt(numerator_shift, wide_type));
    llvm::Value* normalized_denominator =
      builder.CreateShl(divisor, builder.CreateZExt(denominator_shift, wide_type));
    llvm::Value* below_one = builder.CreateICmpULT(normalized_numerator, normalized_denominator);
    llvm::Value* remainder_start = builder.CreateSelect(
      below_one,
      builder.CreateSub(normalized_numerator,
                        builder.CreateSub(normalized_denominator, normalized_numerator)),
      builder.CreateSub(normalized_numerator, normalized_denominator));
    exponent = builder.CreateSub(exponent, builder.CreateZExt(below_one, builder.getInt32Ty()));
    llvm::BasicBlock* loop  = llvm::BasicBlock::Create(context, "mantissa", function);
    llvm::BasicBlock* round = llvm::BasicBlock::Create(context, "round", function);
    builder.CreateBr(loop);
    builder.SetInsertPoint(loop);
    llvm::PHINode* remainder = builder.CreatePHI(wide_type, 2);
    llvm::PHINode* mantissa  = builder.CreatePHI(builder.getInt64Ty(), 2);
    llvm::PHINode* bit_count = builder.CreatePHI(builder.getInt32Ty(), 2);
    remainder->addIncoming(remainder_start, prepare);
    mantissa->addIncoming(builder.getInt64(1), prepare);
    bit_count->addIncoming(builder.getInt32(0), prepare);
    llvm::Value* complement     = builder.CreateSub(normalized_denominator, remainder);
    llvm::Value* next_bit       = builder.CreateICmpUGE(remainder, complement);
    llvm::Value* next_remainder = builder.CreateSelect(
      next_bit, builder.CreateSub(remainder, complement), builder.CreateAdd(remainder, remainder));
    llvm::Value* next_mantissa = builder.CreateOr(
      builder.CreateShl(mantissa, 1), builder.CreateZExt(next_bit, builder.getInt64Ty()));
    llvm::Value* next_count = builder.CreateAdd(bit_count, builder.getInt32(1));
    remainder->addIncoming(next_remainder, loop);
    mantissa->addIncoming(next_mantissa, loop);
    bit_count->addIncoming(next_count, loop);
    builder.CreateCondBr(builder.CreateICmpULT(next_count, builder.getInt32(52)), loop, round);
    builder.SetInsertPoint(round);
    llvm::Value* remaining_complement = builder.CreateSub(normalized_denominator, next_remainder);
    llvm::BasicBlock* tie             = llvm::BasicBlock::Create(context, "tie", function);
    llvm::BasicBlock* tie_bit         = llvm::BasicBlock::Create(context, "tie_bit", function);
    llvm::BasicBlock* pack            = llvm::BasicBlock::Create(context, "pack", function);
    builder.CreateCondBr(builder.CreateICmpUGT(next_remainder, remaining_complement), pack, tie);
    builder.SetInsertPoint(tie);
    builder.CreateCondBr(builder.CreateICmpEQ(next_remainder, remaining_complement), tie_bit, pack);
    builder.SetInsertPoint(tie_bit);
    llvm::Value* odd = builder.CreateAnd(next_mantissa, builder.getInt64(1));
    builder.CreateBr(pack);
    builder.SetInsertPoint(pack);
    llvm::PHINode* increment = builder.CreatePHI(builder.getInt64Ty(), 3);
    increment->addIncoming(builder.getInt64(1), round);
    increment->addIncoming(builder.getInt64(0), tie);
    increment->addIncoming(odd, tie_bit);
    llvm::Value* bits = builder.CreateAdd(
      builder.CreateShl(builder.CreateZExt(builder.CreateAdd(exponent, builder.getInt32(1022)),
                                           builder.getInt64Ty()),
                        52),
      builder.CreateAdd(next_mantissa, increment));
    bits = builder.CreateOr(
      bits, builder.CreateShl(builder.CreateZExt(negative, builder.getInt64Ty()), 63));
    builder.CreateRet(builder.CreateBitCast(bits, builder.getDoubleTy()));
  }
  return caller.CreateCall(function, {numerator, denominator});
}

}  // namespace dbcompiler
