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

#include "hash.hpp"

#include "module.hpp"
#include "table.hpp"

#include <dbcompiler/codegen/access_plan.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/llvm/row_hash.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace dbcompiler {

namespace {

// xxHash32 constants (same as include/dbcompiler/nvrtc/row_hasher.cuh). Emitted inline as IR.
// 32-bit unsigned wrap-around arithmetic maps directly onto LLVM i32 add/mul; the `>>` steps use
// logical shifts (LShr).
constexpr uint32_t xxhash32_prime2 = 0x85EBCA77u;
constexpr uint32_t xxhash32_prime3 = 0xC2B2AE3Du;
constexpr uint32_t xxhash32_prime4 = 0x27D4EB2Fu;
constexpr uint32_t xxhash32_prime5 = 0x165667B1u;

llvm::Constant* imm32(llvm::LLVMContext& context, uint32_t value)
{ return llvm::ConstantInt::get(llvm::Type::getInt32Ty(context), value); }

// Rotate-left by 17 on an i32: (v << 17) | (v >> 15).
llvm::Value* emit_xxhash32_rotl17(llvm::IRBuilder<>& builder, llvm::Value* value)
{
  auto* left  = builder.CreateShl(value, 17, "rotl_shl");
  auto* right = builder.CreateLShr(value, 15, "rotl_shr");
  return builder.CreateOr(left, right, "rotl");
}

llvm::Value* emit_xxhash32_accumulate_u32(llvm::IRBuilder<>& builder,
                                          llvm::LLVMContext& context,
                                          llvm::Value* acc,
                                          llvm::Value* value)
{
  return builder.CreateMul(
    emit_xxhash32_rotl17(
      builder, builder.CreateAdd(acc, builder.CreateMul(value, imm32(context, xxhash32_prime3)))),
    imm32(context, xxhash32_prime4),
    "acc_next");
}

llvm::Value* emit_xxhash32_avalanche(llvm::IRBuilder<>& builder,
                                     llvm::LLVMContext& context,
                                     llvm::Value* hash)
{
  hash = builder.CreateXor(hash, builder.CreateLShr(hash, 15));
  hash = builder.CreateMul(hash, imm32(context, xxhash32_prime2));
  hash = builder.CreateXor(hash, builder.CreateLShr(hash, 13));
  hash = builder.CreateMul(hash, imm32(context, xxhash32_prime3));
  hash = builder.CreateXor(hash, builder.CreateLShr(hash, 16));
  return hash;
}

llvm::Value* emit_xxhash32_seed_accumulator(llvm::IRBuilder<>& builder,
                                            llvm::LLVMContext& context,
                                            llvm::Value* seed)
{ return builder.CreateAdd(seed, imm32(context, xxhash32_prime5), "acc_init"); }

llvm::Value* emit_xxhash32_u32(llvm::IRBuilder<>& builder,
                               llvm::LLVMContext& context,
                               llvm::Value* value,
                               llvm::Value* seed)
{
  auto* acc =
    builder.CreateAdd(emit_xxhash32_seed_accumulator(builder, context, seed), imm32(context, 4u));
  acc = emit_xxhash32_accumulate_u32(builder, context, acc, value);
  return emit_xxhash32_avalanche(builder, context, acc);
}

llvm::Value* emit_xxhash32_u64(llvm::IRBuilder<>& builder,
                               llvm::LLVMContext& context,
                               llvm::Value* value,
                               llvm::Value* seed)
{
  auto* i32_ty = llvm::Type::getInt32Ty(context);
  auto* acc =
    builder.CreateAdd(emit_xxhash32_seed_accumulator(builder, context, seed), imm32(context, 8u));
  auto* low  = builder.CreateTrunc(value, i32_ty, "value_lo");
  auto* high = builder.CreateTrunc(builder.CreateLShr(value, 32), i32_ty, "value_hi");
  acc        = emit_xxhash32_accumulate_u32(builder, context, acc, low);
  acc        = emit_xxhash32_accumulate_u32(builder, context, acc, high);
  return emit_xxhash32_avalanche(builder, context, acc);
}

}  // namespace

llvm::Value* emit_xxhash32_value(llvm::IRBuilder<>& builder,
                                 llvm::LLVMContext& context,
                                 llvm::Value* value,
                                 llvm::Value* seed)
{
  return value->getType()->isIntegerTy(32) ? emit_xxhash32_u32(builder, context, value, seed)
                                           : emit_xxhash32_u64(builder, context, value, seed);
}

llvm::Function* emit_string_key_hash_helper(llvm::Module& module)
{
  auto& context = module.getContext();
  if (auto* existing = module.getFunction("dbc_string_key_hash")) { return existing; }

  auto* i8_ty  = llvm::Type::getInt8Ty(context);
  auto* i32_ty = llvm::Type::getInt32Ty(context);
  auto* i64_ty = llvm::Type::getInt64Ty(context);
  auto* ptr_ty = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(i32_ty, {i64_ty, ptr_ty, i32_ty}, false);
  auto* func    = llvm::Function::Create(
    func_ty, llvm::Function::InternalLinkage, "dbc_string_key_hash", &module);
  auto args_it = func->arg_begin();
  auto* word   = &*args_it++;
  word->setName("string_word");
  auto* varlen_slot_ptr = &*args_it++;
  varlen_slot_ptr->setName("varlen_slot_ptr");
  auto* seed = &*args_it++;
  seed->setName("seed");

  auto* entry     = llvm::BasicBlock::Create(context, "entry", func);
  auto* short_bb  = llvm::BasicBlock::Create(context, "short", func);
  auto* long_bb   = llvm::BasicBlock::Create(context, "long", func);
  auto* loop_hdr  = llvm::BasicBlock::Create(context, "loop.header", func);
  auto* loop_bdy  = llvm::BasicBlock::Create(context, "loop.body", func);
  auto* long_done = llvm::BasicBlock::Create(context, "long.done", func);
  auto* merge     = llvm::BasicBlock::Create(context, "merge", func);

  llvm::IRBuilder<> builder{entry};
  auto* len      = builder.CreateAnd(word, llvm::ConstantInt::get(i64_ty, 0xFFFFu), "len");
  auto* is_short = builder.CreateICmpULE(len, llvm::ConstantInt::get(i64_ty, 6), "is_short");
  builder.CreateCondBr(is_short, short_bb, long_bb);

  builder.SetInsertPoint(short_bb);
  auto* masked   = builder.CreateAnd(word, emit_short_string_mask(builder, context, len), "masked");
  auto* hash_sht = emit_xxhash32_u64(builder, context, masked, seed);
  builder.CreateBr(merge);

  builder.SetInsertPoint(long_bb);
  auto* varlen    = builder.CreateLoad(ptr_ty, varlen_slot_ptr, "varlen");
  auto* base      = builder.CreateInBoundsGEP(i8_ty, varlen, builder.CreateLShr(word, 16), "base");
  auto* num_words = builder.CreateTrunc(
    builder.CreateLShr(builder.CreateAdd(len, llvm::ConstantInt::get(i64_ty, 3)), 2),
    i32_ty,
    "num_words");
  auto* acc_init = emit_xxhash32_seed_accumulator(builder, context, seed);
  builder.CreateBr(loop_hdr);

  builder.SetInsertPoint(loop_hdr);
  auto* index = builder.CreatePHI(i32_ty, 2, "i");
  auto* acc   = builder.CreatePHI(i32_ty, 2, "acc");
  index->addIncoming(llvm::ConstantInt::get(i32_ty, 0), long_bb);
  acc->addIncoming(acc_init, long_bb);
  builder.CreateCondBr(builder.CreateICmpULT(index, num_words, "loop_cond"), loop_bdy, long_done);

  builder.SetInsertPoint(loop_bdy);
  auto* word32 =
    builder.CreateLoad(i32_ty, builder.CreateInBoundsGEP(i32_ty, base, index), "word32");
  auto* mixed      = emit_xxhash32_accumulate_u32(builder, context, acc, word32);
  auto* index_next = builder.CreateAdd(index, llvm::ConstantInt::get(i32_ty, 1), "i_next");
  index->addIncoming(index_next, loop_bdy);
  acc->addIncoming(mixed, loop_bdy);
  builder.CreateBr(loop_hdr);

  builder.SetInsertPoint(long_done);
  auto* with_len  = builder.CreateAdd(acc, builder.CreateTrunc(len, i32_ty), "acc_with_len");
  auto* hash_long = emit_xxhash32_avalanche(builder, context, with_len);
  builder.CreateBr(merge);

  builder.SetInsertPoint(merge);
  auto* hash = builder.CreatePHI(i32_ty, 2, "hash");
  hash->addIncoming(hash_sht, short_bb);
  hash->addIncoming(hash_long, long_done);
  builder.CreateRet(hash);
  return func;
}

NvvmSource emit_row_hash_bitcode(std::vector<std::shared_ptr<Expression const>> const& keys,
                                 std::vector<ColumnDescriptor> const& input_columns,
                                 std::vector<SizeType> const& preload_columns)
{
  DBCOMPILER_EXPECTS(!keys.empty(), "row hash requires at least one key");
  std::vector<std::optional<AccessPlan>> const access_plans =
    make_access_plans(input_columns, preload_columns);

  return emit_symbol_module("row_hash", preload_columns, [&](llvm::Module& module) {
    llvm::LLVMContext& context = module.getContext();
    llvm::Type* i32_ty         = llvm::Type::getInt32Ty(context);
    llvm::PointerType* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
    llvm::FunctionType* function_type =
      llvm::FunctionType::get(i32_ty, {ptr_ty, ptr_ty, i32_ty, i32_ty}, /*isVarArg=*/false);
    llvm::Function* function =
      llvm::Function::Create(function_type, llvm::Function::ExternalLinkage, "row_hash", &module);
    llvm::Function::arg_iterator argument = function->arg_begin();
    llvm::Value* columns                  = &*argument++;
    columns->setName("cols");
    llvm::Value* shared_base = &*argument++;
    shared_base->setName("shared_base");
    llvm::Value* local_idx = &*argument++;
    local_idx->setName("local_idx");
    llvm::Value* global_idx = &*argument++;
    global_idx->setName("global_idx");

    llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
    llvm::IRBuilder<> builder{entry};
    DualIndexAccess access{columns, shared_base, local_idx, global_idx, access_plans};
    llvm::Function* string_hash_helper = nullptr;
    llvm::Value* hash                  = llvm::ConstantInt::get(i32_ty, hash_partition_seed);
    for (std::shared_ptr<Expression const> const& key : keys) {
      DBCOMPILER_EXPECTS(key != nullptr, "row hash key must not be null");
      DataType const type = key->type();
      DBCOMPILER_EXPECTS(
        !type.nullable(), "nullable row-hash keys are not supported", NotImplementedError);
      DataType::TypeId const type_id = type.type_id();
      DBCOMPILER_EXPECTS(type_id == DataType::INT32 || type_id == DataType::INT64 ||
                           type_id == DataType::DATE || type_id == DataType::DECIMAL64 ||
                           type_id == DataType::STRING,
                         "row-hash key type is not supported",
                         NotImplementedError);
      if (type_id == DataType::STRING) {
        ColumnRefExpression const* column = dynamic_cast<ColumnRefExpression const*>(key.get());
        DBCOMPILER_EXPECTS(
          column != nullptr, "derived STRING row-hash keys are not supported", NotImplementedError);
        if (string_hash_helper == nullptr) {
          string_hash_helper = emit_string_key_hash_helper(module);
        }
        llvm::Value* string_word = access.emit_column_data(builder, *column);
        llvm::Value* varlen_slot = access.emit_column_varlen_slot_ptr(builder, *column);
        hash                     = builder.CreateCall(
          string_hash_helper, {string_word, varlen_slot, hash}, "string_key_hash");
      } else {
        ExpressionCompiler compiler{builder, access};
        llvm::Value* value = compiler.compile(*key);
        hash               = emit_xxhash32_value(builder, context, value, hash);
      }
    }
    builder.CreateRet(hash);
  });
}

}  // namespace dbcompiler
