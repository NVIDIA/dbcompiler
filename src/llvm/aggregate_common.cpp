/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aggregate_common.hpp"

#include "decimal_math.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/AtomicOrdering.h>

#include <cstdint>

namespace dbcompiler {

llvm::Value* aggregate_add_i64(llvm::IRBuilder<>& builder,
                               llvm::Value* slot,
                               llvm::Value* value,
                               bool atomic)
{
  if (!atomic) {
    llvm::Value* previous = builder.CreateLoad(builder.getInt64Ty(), slot);
    builder.CreateStore(builder.CreateAdd(previous, value), slot);
    return previous;
  }
  return builder.CreateAtomicRMW(llvm::AtomicRMWInst::Add,
                                 slot,
                                 value,
                                 llvm::MaybeAlign(8),
                                 llvm::AtomicOrdering::Monotonic,
                                 builder.getContext().getOrInsertSyncScopeID("device"));
}

void aggregate_add_i128(llvm::IRBuilder<>& builder,
                        llvm::Value* low_slot,
                        llvm::Value* high_slot,
                        llvm::Value* low,
                        llvm::Value* high,
                        bool atomic)
{
  llvm::LLVMContext& context = builder.getContext();
  llvm::Value* old_low       = aggregate_add_i64(builder, low_slot, low, atomic);
  llvm::Value* new_low       = builder.CreateAdd(old_low, low);
  llvm::Value* carry =
    builder.CreateZExt(builder.CreateICmpULT(new_low, old_low), builder.getInt64Ty());
  llvm::Value* increment = builder.CreateAdd(high, carry);
  if (!atomic) {
    aggregate_add_i64(builder, high_slot, increment, /*atomic=*/false);
    return;
  }
  // Most narrow inputs do not change the high word. Avoid a second contended atomic in that case.
  llvm::Function* function = builder.GetInsertBlock()->getParent();
  llvm::BasicBlock* update = llvm::BasicBlock::Create(context, "wide_carry", function);
  llvm::BasicBlock* done   = llvm::BasicBlock::Create(context, "wide_done", function);
  builder.CreateCondBr(builder.CreateICmpNE(increment, builder.getInt64(0)), update, done);
  builder.SetInsertPoint(update);
  aggregate_add_i64(builder, high_slot, increment, /*atomic=*/true);
  builder.CreateBr(done);
  builder.SetInsertPoint(done);
}

namespace {

/// Reads an 8-byte aligned i64 that other threads may be updating with atomics at the same time.
llvm::Value* load_shared_i64(llvm::IRBuilder<>& builder, llvm::Value* address)
{
  // An ordinary load that races with an atomic update is not guaranteed to return a value that
  // was ever stored. The instruction LLVM offers for this case, `load atomic`, is listed as
  // unsupported in the NVVM IR specification. PTX has a relaxed read that may run alongside
  // device-scope atomic updates without a data race, so it is spelled out here. It is slower than
  // an ordinary load while a few groups receive most of the rows.
  llvm::FunctionType* load_type =
    llvm::FunctionType::get(builder.getInt64Ty(), {builder.getPtrTy()}, /*isVarArg=*/false);
  llvm::InlineAsm* load = llvm::InlineAsm::get(
    load_type, "ld.relaxed.gpu.b64 $0,[$1];", "=l,l,~{memory}", /*hasSideEffects=*/true);
  return builder.CreateCall(load_type, load, {address});
}

}  // namespace

void aggregate_min_max_i64(llvm::IRBuilder<>& builder,
                           llvm::Value* slot,
                           llvm::Value* value,
                           PartialAccumulator::Kind kind,
                           bool atomic)
{
  using Kind = PartialAccumulator::Kind;
  DBCOMPILER_EXPECTS(kind == Kind::min || kind == Kind::max, "Expected an i64 MIN or MAX partial");
  auto const improves = [&](llvm::Value* current) {
    return kind == Kind::min ? builder.CreateICmpSLT(value, current)
                             : builder.CreateICmpSGT(value, current);
  };
  if (!atomic) {
    llvm::Value* current = builder.CreateLoad(builder.getInt64Ty(), slot);
    builder.CreateStore(builder.CreateSelect(improves(current), value, current), slot);
    return;
  }

  // Read the slot first and issue the atomic update only for a value that improves on it. The
  // atomic update writes the slot even when the stored value stays the same, and on a table larger
  // than the GPU cache that write costs far more than a read. Most rows do not improve on the
  // extremum of their group.
  //
  // The reading may be out of date by the time it is compared. That is safe, because a slot only
  // ever moves towards its extremum: a value that does not improve on an older reading cannot
  // improve on the current one, and a value that does is still applied by the atomic update,
  // which compares again.
  llvm::LLVMContext& context             = builder.getContext();
  llvm::SyncScope::ID const device_scope = context.getOrInsertSyncScopeID("device");
  llvm::Function* function               = builder.GetInsertBlock()->getParent();
  llvm::BasicBlock* update = llvm::BasicBlock::Create(context, "extremum_update", function);
  llvm::BasicBlock* done   = llvm::BasicBlock::Create(context, "extremum_done", function);
  llvm::Value* current     = load_shared_i64(builder, slot);
  builder.CreateCondBr(improves(current), update, done);

  builder.SetInsertPoint(update);
  builder.CreateAtomicRMW(kind == Kind::min ? llvm::AtomicRMWInst::Min : llvm::AtomicRMWInst::Max,
                          slot,
                          value,
                          llvm::MaybeAlign(8),
                          llvm::AtomicOrdering::Monotonic,
                          device_scope);
  builder.CreateBr(done);

  builder.SetInsertPoint(done);
}

namespace {

/// Reads a 16-byte aligned i128 that other threads may be replacing at the same time.
llvm::Value* load_shared_i128(llvm::IRBuilder<>& builder, llvm::Value* address)
{
  // LLVM offers no instruction that fits. A plain i128 load is not guaranteed to return both
  // halves of the same value, and libNVVM expands `load atomic i128` into a plain load followed
  // by a compare-and-swap, which is a write. PTX reads all 128 bits with a single instruction, so
  // it is spelled out here in the same way libcu++ does for `cuda::atomic_ref<__int128>`.
  llvm::Type* i64_type          = builder.getInt64Ty();
  llvm::StructType* halves_type = llvm::StructType::get(i64_type, i64_type);
  llvm::FunctionType* load_type =
    llvm::FunctionType::get(halves_type, {builder.getPtrTy()}, /*isVarArg=*/false);
  llvm::InlineAsm* load = llvm::InlineAsm::get(load_type,
                                               "{\n"
                                               "  .reg .b128 _d;\n"
                                               "  ld.relaxed.gpu.b128 _d,[$2];\n"
                                               "  mov.b128 {$0, $1}, _d;\n"
                                               "}",
                                               "=l,=l,l,~{memory}",
                                               /*hasSideEffects=*/true);
  llvm::Value* halves   = builder.CreateCall(load_type, load, {address});
  return combine_i128(
    builder, builder.CreateExtractValue(halves, 0), builder.CreateExtractValue(halves, 1));
}

}  // namespace

void aggregate_min_max_i128(llvm::IRBuilder<>& builder,
                            llvm::Value* extremum,
                            llvm::Value* value,
                            PartialAccumulator::Kind kind,
                            bool atomic)
{
  using Kind = PartialAccumulator::Kind;
  DBCOMPILER_EXPECTS(kind == Kind::min || kind == Kind::max, "Expected a MIN or MAX partial");
  llvm::LLVMContext& context = builder.getContext();
  llvm::Type* wide_type      = builder.getInt128Ty();
  auto const improves        = [&](llvm::Value* current) -> llvm::Value* {
    return kind == Kind::min ? builder.CreateICmpSLT(value, current)
                             : builder.CreateICmpSGT(value, current);
  };
  if (!atomic) {
    llvm::Value* current = builder.CreateLoad(wide_type, extremum);
    builder.CreateStore(builder.CreateSelect(improves(current), value, current), extremum);
    return;
  }

  // Replace the stored value for as long as this row improves on it. A failed attempt means
  // another thread stored a value in the meantime. The instruction returns that value, and the
  // row tries again only if it still improves on it. No thread waits for another, and a row that
  // does not change the result leaves after one read.
  llvm::Function* function  = builder.GetInsertBlock()->getParent();
  llvm::BasicBlock* check   = llvm::BasicBlock::Create(context, "wide_check", function);
  llvm::BasicBlock* attempt = llvm::BasicBlock::Create(context, "wide_attempt", function);
  llvm::BasicBlock* done    = llvm::BasicBlock::Create(context, "wide_done", function);
  llvm::Value* first        = load_shared_i128(builder, extremum);
  llvm::BasicBlock* entry   = builder.GetInsertBlock();
  builder.CreateBr(check);

  builder.SetInsertPoint(check);
  llvm::PHINode* current = builder.CreatePHI(wide_type, 2, "wide_current");
  current->addIncoming(first, entry);
  builder.CreateCondBr(improves(current), attempt, done);

  builder.SetInsertPoint(attempt);
  llvm::Value* exchange = builder.CreateAtomicCmpXchg(extremum,
                                                      current,
                                                      value,
                                                      llvm::MaybeAlign(16),
                                                      llvm::AtomicOrdering::Monotonic,
                                                      llvm::AtomicOrdering::Monotonic,
                                                      context.getOrInsertSyncScopeID("device"));
  current->addIncoming(builder.CreateExtractValue(exchange, 0, "wide_seen"), attempt);
  builder.CreateCondBr(builder.CreateExtractValue(exchange, 1, "wide_stored"), done, check);

  builder.SetInsertPoint(done);
}

namespace {

/// Returns whether the 128-bit value of `partial` is read and written as two 64-bit halves. Only a
/// 128-bit minimum or maximum is placed on the 16-byte boundary that a 128-bit load or store
/// requires.
bool is_stored_in_halves(PartialAccumulator const& partial)
{ return is_wide(partial) && !is_wide_extremum(partial); }

/// Returns the address of the high 64 bits of the 128-bit value at `address`.
llvm::Value* high_half_ptr(llvm::IRBuilder<>& builder, llvm::Value* address)
{ return builder.CreateConstInBoundsGEP1_32(builder.getInt64Ty(), address, 1, "high_half"); }

/// Returns the low 64 bits of the i128 `value`.
llvm::Value* low_half(llvm::IRBuilder<>& builder, llvm::Value* value)
{ return builder.CreateTrunc(value, builder.getInt64Ty()); }

/// Returns the high 64 bits of the i128 `value`.
llvm::Value* high_half(llvm::IRBuilder<>& builder, llvm::Value* value)
{ return builder.CreateTrunc(builder.CreateLShr(value, 64), builder.getInt64Ty()); }

/// Returns the integer type of the value of `partial`.
llvm::IntegerType* partial_value_type(llvm::IRBuilder<>& builder, PartialAccumulator const& partial)
{ return is_wide(partial) ? builder.getInt128Ty() : builder.getInt64Ty(); }

}  // namespace

llvm::Value* aggregate_partial_ptr(llvm::IRBuilder<>& builder,
                                   llvm::Value* state,
                                   PartialAccumulator const& partial)
{
  // Every value starts on an 8-byte boundary of the state, so its address is a constant GEP over
  // 64-bit words off the state base.
  return builder.CreateConstInBoundsGEP1_32(
    builder.getInt64Ty(), state, partial.offset_bytes / sizeof(int64_t), "partial");
}

llvm::Value* aggregate_load_partial(llvm::IRBuilder<>& builder,
                                    PartialAccumulator const& partial,
                                    llvm::Value* address)
{
  if (is_stored_in_halves(partial)) {
    llvm::Type* i64_type = builder.getInt64Ty();
    llvm::Value* low     = builder.CreateLoad(i64_type, address);
    return combine_i128(
      builder, low, builder.CreateLoad(i64_type, high_half_ptr(builder, address)));
  }
  return builder.CreateLoad(partial_value_type(builder, partial), address);
}

void aggregate_store_partial(llvm::IRBuilder<>& builder,
                             PartialAccumulator const& partial,
                             llvm::Value* address,
                             llvm::Value* value)
{
  if (is_stored_in_halves(partial)) {
    builder.CreateStore(low_half(builder, value), address);
    builder.CreateStore(high_half(builder, value), high_half_ptr(builder, address));
    return;
  }
  builder.CreateStore(value, address);
}

void aggregate_fold_partial(llvm::IRBuilder<>& builder,
                            PartialAccumulator const& partial,
                            llvm::Value* address,
                            llvm::Value* value,
                            bool atomic)
{
  using Kind = PartialAccumulator::Kind;
  switch (partial.kind) {
    case Kind::sum:
    case Kind::count:
      if (is_wide(partial)) {
        aggregate_add_i128(builder,
                           address,
                           high_half_ptr(builder, address),
                           low_half(builder, value),
                           high_half(builder, value),
                           atomic);
      } else {
        aggregate_add_i64(builder, address, value, atomic);
      }
      return;
    case Kind::min:
    case Kind::max:
      if (is_wide(partial)) {
        aggregate_min_max_i128(builder, address, value, partial.kind, atomic);
      } else {
        aggregate_min_max_i64(builder, address, value, partial.kind, atomic);
      }
      return;
  }
  throw LogicError{"unreachable: unhandled partial kind in aggregate_fold_partial"};
}

llvm::Value* aggregate_initial_value(llvm::IRBuilder<>& builder, PartialAccumulator const& partial)
{
  using Kind                  = PartialAccumulator::Kind;
  unsigned int const num_bits = partial_value_type(builder, partial)->getBitWidth();
  llvm::LLVMContext& context  = builder.getContext();
  switch (partial.kind) {
    case Kind::min:
      return llvm::ConstantInt::get(context, llvm::APInt::getSignedMaxValue(num_bits));
    case Kind::max:
      return llvm::ConstantInt::get(context, llvm::APInt::getSignedMinValue(num_bits));
    case Kind::sum:
    case Kind::count: return llvm::ConstantInt::get(context, llvm::APInt::getZero(num_bits));
  }
  throw LogicError{"unreachable: unhandled partial kind in aggregate_initial_value"};
}

void emit_aggregate_init(llvm::Module& module, AggregateLayout const& layout)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(void_ty, {ptr_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_init", &module);
  auto* state = &*func->arg_begin();
  state->setName("state");

  // SUM and COUNT start at zero. Signed extrema start at the opposite bound so the first input,
  // including a negative raw DECIMAL64 value, replaces the identity.
  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  for (PartialAccumulator const& partial : layout.partials) {
    aggregate_store_partial(builder,
                            partial,
                            aggregate_partial_ptr(builder, state, partial),
                            aggregate_initial_value(builder, partial));
  }
  builder.CreateRetVoid();
}

namespace {

// Emits the value that the current row contributes to `partial`, as an integer of the width of
// the partial.
llvm::Value* emit_row_contribution(llvm::IRBuilder<>& builder,
                                   ExpressionCompiler& compiler,
                                   DualIndexAccess const& access,
                                   PartialAccumulator const& partial)
{
  using Kind                        = PartialAccumulator::Kind;
  auto const& input                 = partial.input;
  llvm::IntegerType* const value_ty = partial_value_type(builder, partial);
  if (partial.kind == Kind::count) {
    if (!input) { return llvm::ConstantInt::get(value_ty, 1); }
    auto const* column = dynamic_cast<ColumnRefExpression const*>(input.get());
    DBCOMPILER_EXPECTS(column != nullptr,
                       "COUNT(expr) currently requires a bare column reference",
                       NotImplementedError);
    return builder.CreateZExt(
      access.emit_column_validity(builder, *column), value_ty, "count_contribution");
  }

  DBCOMPILER_EXPECTS(input != nullptr, "SUM, MIN, and MAX partials require an input expression");
  if (!is_wide(partial)) {
    DataType::TypeId const type_id = input->type().type_id();
    if (partial.kind == Kind::sum) {
      DBCOMPILER_EXPECTS(
        type_id == DataType::INT32 || type_id == DataType::INT64 || type_id == DataType::DECIMAL64,
        "SUM partial supports INT32, INT64, or DECIMAL64 input only",
        NotImplementedError);
    } else {
      DBCOMPILER_EXPECTS(type_id == DataType::DECIMAL64,
                         "MIN/MAX partial supports DECIMAL64 input only",
                         NotImplementedError);
    }
  }
  // An input narrower than the partial needs only sign extension. Raw input for a 128-bit partial
  // may be 32 or 64 bits wide, and a local aggregate provides all 128 bits.
  return builder.CreateSExt(compiler.compile(*input), value_ty);
}

}  // namespace

void emit_aggregate_update(llvm::IRBuilder<>& builder,
                           DualIndexAccess const& access,
                           AggregateLayout const& layout,
                           llvm::function_ref<llvm::Value*(SizeType)> destination,
                           bool atomic)
{
  ExpressionCompiler compiler{builder, access};
  for (SizeType partial_idx = 0; partial_idx < layout.partials.size(); ++partial_idx) {
    PartialAccumulator const& partial = layout.partials[partial_idx];
    llvm::Value* contribution         = emit_row_contribution(builder, compiler, access, partial);
    aggregate_fold_partial(builder, partial, destination(partial_idx), contribution, atomic);
  }
}

llvm::Value* emit_aggregate_output_value(llvm::IRBuilder<>& builder,
                                         llvm::Value* state,
                                         AggregateLayout const& layout,
                                         AggregateOutput const& output)
{
  auto const load_partial = [&](SizeType partial_idx) {
    PartialAccumulator const& partial = layout.partials[partial_idx];
    return aggregate_load_partial(builder, partial, aggregate_partial_ptr(builder, state, partial));
  };
  switch (output.function) {
    case AggregationNode::AggregateFunction::AVG_FLOAT64: {
      llvm::Type* wide_type      = llvm::Type::getInt128Ty(builder.getContext());
      llvm::Value* sum           = load_partial(output.value_partial_idx);
      int64_t const scale_factor = decimal_scale_factor(output.input_scale);
      llvm::Value* denominator =
        builder.CreateMul(builder.CreateZExt(load_partial(output.count_partial_idx), wide_type),
                          llvm::ConstantInt::get(wide_type, scale_factor));
      return emit_integer_ratio(builder, sum, denominator);
    }
    // The partial of a SUM, MIN, or MAX has the width of the output type.
    case AggregationNode::AggregateFunction::MIN:
    case AggregationNode::AggregateFunction::MAX:
    case AggregationNode::AggregateFunction::SUM: return load_partial(output.value_partial_idx);
    case AggregationNode::AggregateFunction::COUNT: return load_partial(output.count_partial_idx);
    case AggregationNode::AggregateFunction::AVG: {
      // AVG divides sum by count with `sdiv`, truncated toward zero.
      // A zero count -- possible for a nongrouping agg whose filter matched no rows -- divides by 1
      // instead so the extract yields 0 rather than the undefined behavior of an integer division
      // by zero. Groupby always hold at least one row, so for them the guard is constant-true and
      // costless.
      auto* sum      = load_partial(output.value_partial_idx);
      auto* count    = load_partial(output.count_partial_idx);
      auto* is_empty = builder.CreateICmpEQ(count, builder.getInt64(0), "is_empty");
      auto* divisor  = builder.CreateSelect(is_empty, builder.getInt64(1), count, "avg_divisor");
      return builder.CreateSDiv(sum, divisor, "avg");
    }
  }
  throw LogicError{"unreachable: unhandled aggregate function in emit_aggregate_output_value"};
}

}  // namespace dbcompiler
