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

#include "aggregate_common.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/AtomicOrdering.h>

#include <limits>

namespace dbcompiler {

llvm::Value* aggregate_partial_slot_ptr(llvm::IRBuilder<>& builder,
                                        llvm::Value* state,
                                        SizeType idx)
{
  // Both the reduce and groupby emitters lay the state out as a dense array of i64 partials in
  // `AggregateLayout::partials` order, so a slot address is a constant GEP off the state base.
  return builder.CreateConstInBoundsGEP1_32(builder.getInt64Ty(), state, idx, "partial_slot");
}

void aggregate_atomic_add_i64(llvm::IRBuilder<>& builder,
                              llvm::LLVMContext& context,
                              llvm::Value* slot_ptr,
                              llvm::Value* value_i64)
{
  auto const device_scope = context.getOrInsertSyncScopeID("device");
  builder.CreateAtomicRMW(llvm::AtomicRMWInst::Add,
                          slot_ptr,
                          value_i64,
                          llvm::MaybeAlign(8),
                          llvm::AtomicOrdering::Monotonic,
                          device_scope);
}

void aggregate_atomic_min_i64(llvm::IRBuilder<>& builder,
                              llvm::LLVMContext& context,
                              llvm::Value* slot_ptr,
                              llvm::Value* value_i64)
{
  auto const device_scope = context.getOrInsertSyncScopeID("device");
  builder.CreateAtomicRMW(llvm::AtomicRMWInst::Min,
                          slot_ptr,
                          value_i64,
                          llvm::MaybeAlign(8),
                          llvm::AtomicOrdering::Monotonic,
                          device_scope);
}

void aggregate_atomic_max_i64(llvm::IRBuilder<>& builder,
                              llvm::LLVMContext& context,
                              llvm::Value* slot_ptr,
                              llvm::Value* value_i64)
{
  auto const device_scope = context.getOrInsertSyncScopeID("device");
  builder.CreateAtomicRMW(llvm::AtomicRMWInst::Max,
                          slot_ptr,
                          value_i64,
                          llvm::MaybeAlign(8),
                          llvm::AtomicOrdering::Monotonic,
                          device_scope);
}

void expect_supported_sum_partial(PartialAccumulator const& partial)
{
  DBCOMPILER_EXPECTS(partial.input != nullptr, "SUM partial requires an input expression");
  DataType::TypeId const type_id = partial.input->type().type_id();
  DBCOMPILER_EXPECTS(
    type_id == DataType::INT32 || type_id == DataType::INT64 || type_id == DataType::DECIMAL64,
    "SUM partial supports INT32, INT64, or DECIMAL64 input only",
    NotImplementedError);
}

void emit_aggregate_init(llvm::Module& module, AggregateLayout const& layout)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty = llvm::FunctionType::get(void_ty, {ptr_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_init", &module);
  auto* state = &*func->arg_begin();
  state->setName("state");

  // SUM and COUNT start at zero. Signed extrema start at the opposite bound so the first input,
  // including a negative raw DECIMAL64 value, replaces the identity.
  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  auto* zero = llvm::ConstantInt::get(i64_ty, 0);
  for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
    llvm::Value* initial_value = zero;
    switch (layout.partials[idx].kind) {
      case PartialAccumulator::Kind::sum:
      case PartialAccumulator::Kind::count: break;
      case PartialAccumulator::Kind::min:
        initial_value = llvm::ConstantInt::getSigned(i64_ty, std::numeric_limits<int64_t>::max());
        break;
      case PartialAccumulator::Kind::max:
        initial_value = llvm::ConstantInt::getSigned(i64_ty, std::numeric_limits<int64_t>::min());
        break;
    }
    builder.CreateStore(initial_value, aggregate_partial_slot_ptr(builder, state, idx));
  }
  builder.CreateRetVoid();
}

llvm::Value* emit_sum_partial_value(llvm::IRBuilder<>& builder,
                                    DualIndexAccess const& access,
                                    PartialAccumulator const& partial,
                                    llvm::Type* i64_ty)
{
  // The ExpressionCompiler returns an SSA value whose LLVM type matches the input type's storage:
  // i32 for INT32, i64 for INT64 and DECIMAL64. The accumulator slot is i64-wide in every case, so
  // INT32 needs a sign-extend.
  expect_supported_sum_partial(partial);
  ExpressionCompiler compiler{builder, access};
  auto* value = compiler.compile(*partial.input);
  return (partial.input->type().type_id() == DataType::INT32)
           ? static_cast<llvm::Value*>(builder.CreateSExt(value, i64_ty, "value_i64"))
           : value;
}

llvm::Value* emit_extremum_partial_value(llvm::IRBuilder<>& builder,
                                         DualIndexAccess const& access,
                                         PartialAccumulator const& partial)
{
  DBCOMPILER_EXPECTS(
    partial.kind == PartialAccumulator::Kind::min || partial.kind == PartialAccumulator::Kind::max,
    "extremum value emission requires a MIN or MAX partial");
  DBCOMPILER_EXPECTS(partial.input != nullptr, "MIN/MAX partial requires an input expression");
  DBCOMPILER_EXPECTS(partial.input->type().type_id() == DataType::DECIMAL64,
                     "MIN/MAX partial supports DECIMAL64 input only",
                     NotImplementedError);
  ExpressionCompiler compiler{builder, access};
  return compiler.compile(*partial.input);
}

llvm::Value* emit_aggregate_output_value(llvm::IRBuilder<>& builder,
                                         llvm::Value* state,
                                         llvm::Type* i64_ty,
                                         AggregateOutput const& output)
{
  auto const load_slot = [&](SizeType partial_idx) {
    return builder.CreateLoad(
      i64_ty, aggregate_partial_slot_ptr(builder, state, partial_idx), "slot");
  };
  switch (output.function) {
    // SUM and COUNT load their partial slot directly.
    case AggregationNode::AggregateFunction::SUM: return load_slot(output.value_partial_idx);
    case AggregationNode::AggregateFunction::COUNT: return load_slot(output.count_partial_idx);
    case AggregationNode::AggregateFunction::AVG: {
      // AVG divides sum by count with `sdiv`, truncated toward zero.
      // A zero count -- possible for a nongrouping agg whose filter matched no rows -- divides by 1
      // instead so the extract yields 0 rather than the undefined behavior of an integer division
      // by zero. Groupby always hold at least one row, so for them the guard is constant-true and
      // costless.
      auto* sum      = load_slot(output.value_partial_idx);
      auto* count    = load_slot(output.count_partial_idx);
      auto* is_empty = builder.CreateICmpEQ(count, llvm::ConstantInt::get(i64_ty, 0), "is_empty");
      auto* divisor =
        builder.CreateSelect(is_empty, llvm::ConstantInt::get(i64_ty, 1), count, "avg_divisor");
      return builder.CreateSDiv(sum, divisor, "avg");
    }
    case AggregationNode::AggregateFunction::MIN:
    case AggregationNode::AggregateFunction::MAX: return load_slot(output.value_partial_idx);
  }
  throw LogicError{"unreachable: unhandled aggregate function in emit_aggregate_output_value"};
}

}  // namespace dbcompiler
