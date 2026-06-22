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

#include "module.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/llvm/reduce.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/plan/aggregate.hpp>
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

#include <cstdint>
#include <vector>

namespace dbcompiler {

namespace {

/// Emits the trivial `aggregate_init` that writes a zero i64 to the single-slot
/// accumulator. SUM accumulators are i64-wide in IR for every v1 input type (INT32 sums
/// into INT64; DECIMAL64(s) sums into DECIMAL64(s), and DECIMAL64 storage is i64).
void emit_sum_aggregate_init(llvm::Module& module)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty = llvm::FunctionType::get(void_ty, {ptr_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_init", &module);
  auto* aggregate = &*func->arg_begin();
  aggregate->setName("aggregate");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  builder.CreateStore(llvm::ConstantInt::get(i64_ty, 0), aggregate);
  builder.CreateRetVoid();
}

void emit_sum_aggregate_update(llvm::Module& module,
                               Expression const& input_expr,
                               std::vector<SizeType> const& preload_columns,
                               std::vector<SizeType> const& bitpacked_columns)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  // (cols, shared_base, local_idx, global_idx, aggregate).
  auto* func_ty =
    llvm::FunctionType::get(void_ty, {ptr_ty, ptr_ty, i32_ty, i32_ty, ptr_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_update", &module);

  auto args_it = func->arg_begin();
  auto* cols   = &*args_it++;
  cols->setName("cols");
  auto* shared_base = &*args_it++;
  shared_base->setName("shared_base");
  auto* local_idx = &*args_it++;
  local_idx->setName("local_idx");
  auto* global_idx = &*args_it++;
  global_idx->setName("global_idx");
  auto* aggregate = &*args_it++;
  aggregate->setName("aggregate");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  // Evaluate the input expression. The ExpressionCompiler returns an SSA value whose LLVM type
  // matches the AST type's storage: i32 for INT32, i64 for DECIMAL64. The SUM accumulator is
  // i64-wide in both cases, so INT32 needs a sign-extend.
  DualIndexAccess access{
    cols, shared_base, local_idx, global_idx, preload_columns, bitpacked_columns};
  ExpressionCompiler compiler{builder, access};
  auto* value = compiler.compile(input_expr);
  llvm::Value* value_i64 =
    (input_expr.type().type_id() == DataType::INT32)
      ? static_cast<llvm::Value*>(builder.CreateSExt(value, i64_ty, "value_i64"))
      : value;

  // Each thread owns a private shared accumulator slot, so a plain read-modify-write is correct.
  auto* current = builder.CreateLoad(i64_ty, aggregate, "agg_current");
  auto* updated = builder.CreateAdd(current, value_i64, "agg_updated");
  builder.CreateStore(updated, aggregate);
  builder.CreateRetVoid();
}

/// Emits `aggregate_merge` for the i64 SUM slot. Loads `*src` and atomically adds it
/// into `*dst` with the same device-scope monotonic ordering as aggregate_update.
void emit_sum_aggregate_merge(llvm::Module& module)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty = llvm::FunctionType::get(void_ty, {ptr_ty, ptr_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_merge", &module);

  auto args_it = func->arg_begin();
  auto* dst    = &*args_it++;
  dst->setName("dst");
  auto* src = &*args_it++;
  src->setName("src");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  auto* src_val           = builder.CreateLoad(i64_ty, src, "src_val");
  auto const device_scope = context.getOrInsertSyncScopeID("device");
  builder.CreateAtomicRMW(llvm::AtomicRMWInst::Add,
                          dst,
                          src_val,
                          llvm::MaybeAlign(8),
                          llvm::AtomicOrdering::Monotonic,
                          device_scope);
  builder.CreateRetVoid();
}

/// Emits `aggregate_extract` for the i64 SUM slot. Reads the slot and writes the i64
/// value to row 0 of the first output column. The function is called single-threaded by
/// the reduce framework so no atomics are needed here.
void emit_sum_aggregate_extract(llvm::Module& module)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty = llvm::FunctionType::get(void_ty, {ptr_ty, ptr_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_extract", &module);

  auto args_it = func->arg_begin();
  auto* state  = &*args_it++;
  state->setName("state");
  auto* output_columns = &*args_it++;
  output_columns->setName("output_columns");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  // Single-aggregate single-column output: the data slot for output column 0 lives at
  // `output_columns[0]` (the 4*i+0 slot, with i=0). Load that pointer and write the i64
  // SUM value to its first row.
  auto* state_val   = builder.CreateLoad(i64_ty, state, "state_val");
  auto* out_col_ptr = builder.CreateLoad(ptr_ty, output_columns, "out_col_ptr");
  builder.CreateStore(state_val, out_col_ptr);
  builder.CreateRetVoid();
}

/// SUM output-type rule: INT32 widens to INT64 (avoid overflow); DECIMAL64(s) preserves
/// the scale. Other input types are not yet supported in v1 (FLOAT*, STRING, INT64).
DataType sum_output_type(DataType const input)
{
  switch (input.type_id()) {
    case DataType::INT32: return DataType{DataType::INT64};
    case DataType::DECIMAL64: return DataType{DataType::DECIMAL64, input.scale()};
    default: throw NotImplementedError{"SUM aggregate v1 supports INT32 or DECIMAL64 input only"};
  }
}

}  // namespace

ReduceBitcode emit_reduce(Expression const* predicate,
                          std::vector<AggregationNode::Aggregate> const& aggregates,
                          std::vector<SizeType> const& preload_columns,
                          std::vector<SizeType> const& bitpacked_columns)
{
  // v1 validation: single SUM(INT32 or DECIMAL64) aggregate with non-nullable input.
  // Multi-aggregate state layout, other aggregate functions, and INT64/FLOAT/STRING
  // inputs land in follow-up commits.
  DBCOMPILER_EXPECTS(
    aggregates.size() == 1, "v1 emit_reduce supports a single Aggregate only", NotImplementedError);
  auto const& agg = aggregates[0];
  DBCOMPILER_EXPECTS(agg.expression_ != nullptr,
                     "AggregationNode::Aggregate::expression_ must not be null");
  DBCOMPILER_EXPECTS(agg.function_ == AggregationNode::AggregateFunction::SUM,
                     "v1 emit_reduce supports SUM only",
                     NotImplementedError);
  auto const input_type_id = agg.expression_->type().type_id();
  DBCOMPILER_EXPECTS(input_type_id == DataType::INT32 || input_type_id == DataType::DECIMAL64,
                     "v1 emit_reduce supports INT32 or DECIMAL64 input expressions only",
                     NotImplementedError);
  // ExpressionCompiler loads the column data buffer directly. For nullable columns the
  // sentinel value lives in the data slot for NULL rows, so without a validity guard the
  // sentinel would silently contribute to the SUM. v1 rejects nullable inputs entirely;
  // null-aware aggregate semantics land with their own commit.
  DBCOMPILER_EXPECTS(!agg.expression_->type().nullable(),
                     "emit_reduce does not support nullable aggregate input expressions",
                     NotImplementedError);
  // Preload and bitpack routing are baked per column, so each index must fit the ColumnLayout cap.
  for (SizeType const col : preload_columns) {
    DBCOMPILER_EXPECTS(col < static_cast<SizeType>(column_layout_max_columns),
                       "emit_reduce: preload column index exceeds column_layout_max_columns");
  }
  for (SizeType const col : bitpacked_columns) {
    DBCOMPILER_EXPECTS(col < static_cast<SizeType>(column_layout_max_columns),
                       "emit_reduce: bitpacked column index exceeds column_layout_max_columns");
  }

  // Build the aggregate bitcode in its own LLVMContext, scoped to this call. The four
  // emit_sum_* helpers produce IR whose storage is i64-wide for any SUM (INT32 widens
  // via sext inside aggregate_update; DECIMAL64(s) keeps the i64 width unchanged).
  llvm::LLVMContext agg_context;
  auto agg_module = create_nvvm_module("aggregate_module", agg_context);
  emit_sum_aggregate_init(*agg_module);
  emit_sum_aggregate_update(*agg_module, *agg.expression_, preload_columns, bitpacked_columns);
  emit_sum_aggregate_merge(*agg_module);
  emit_sum_aggregate_extract(*agg_module);

  ReduceBitcode bitcode{NvvmSource{serialize_to_bitcode(*agg_module), "aggregate.bc"},
                        {},
                        static_cast<SizeType>(sizeof(int64_t)),
                        std::vector<DataType>{sum_output_type(agg.expression_->type())}};
  if (predicate != nullptr) {
    bitcode.filter_source =
      NvvmSource{emit_dual_index_filter_bitcode(*predicate, preload_columns, bitpacked_columns),
                 "filter_predicate.bc"};
  }
  return bitcode;
}

}  // namespace dbcompiler
