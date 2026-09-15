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
#include "filter_internal.hpp"
#include "module.hpp"

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/reduce.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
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

#include <optional>
#include <vector>

namespace dbcompiler {

namespace {

/// Emits `aggregate_update` folding one input row into a thread-private state: for each partial
/// slot, a plain read-modify-write (the reduce kernel hands every thread its own accumulator, so
/// no atomics are needed here). SUM and COUNT add their row contribution; MIN and MAX select the
/// signed extremum against the current slot value.
void emit_reduce_aggregate_update(llvm::Module& module,
                                  AggregateLayout const& layout,
                                  std::vector<std::optional<AccessPlan>> const& access_info)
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

  DualIndexAccess const access{cols, shared_base, local_idx, global_idx, access_info};
  for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
    PartialAccumulator const& partial = layout.partials[idx];
    llvm::Value* slot                 = aggregate_partial_slot_ptr(builder, aggregate, idx);
    llvm::Value* current              = builder.CreateLoad(i64_ty, slot, "agg_current");
    llvm::Value* updated              = nullptr;
    switch (partial.kind) {
      case PartialAccumulator::Kind::count:
        if (partial.input == nullptr) {
          updated =
            builder.CreateAdd(current, llvm::ConstantInt::get(i64_ty, 1), "agg_count_updated");
        } else {
          ColumnRefExpression const* column =
            dynamic_cast<ColumnRefExpression const*>(partial.input.get());
          DBCOMPILER_EXPECTS(column != nullptr,
                             "COUNT(expr) currently requires a bare column reference",
                             NotImplementedError);
          llvm::Value* is_valid = access.emit_column_validity(builder, *column);
          llvm::Value* contribution =
            builder.CreateZExt(is_valid, i64_ty, "agg_count_contribution");
          updated = builder.CreateAdd(current, contribution, "agg_count_updated");
        }
        break;
      case PartialAccumulator::Kind::sum: {
        llvm::Value* value = emit_sum_partial_value(builder, access, partial, i64_ty);
        updated            = builder.CreateAdd(current, value, "agg_sum_updated");
        break;
      }
      case PartialAccumulator::Kind::min: {
        llvm::Value* value      = emit_extremum_partial_value(builder, access, partial);
        llvm::Value* is_smaller = builder.CreateICmpSLT(value, current, "agg_is_smaller");
        updated = builder.CreateSelect(is_smaller, value, current, "agg_min_updated");
        break;
      }
      case PartialAccumulator::Kind::max: {
        llvm::Value* value     = emit_extremum_partial_value(builder, access, partial);
        llvm::Value* is_larger = builder.CreateICmpSGT(value, current, "agg_is_larger");
        updated                = builder.CreateSelect(is_larger, value, current, "agg_max_updated");
        break;
      }
    }
    builder.CreateStore(updated, slot);
  }
  builder.CreateRetVoid();
}

/// Emits `aggregate_merge`: for each partial slot, loads `src`'s value and atomically combines it
/// into `dst` with the partial's operation. The device scope is required because merge targets
/// include the operator's global state, written concurrently by accumulate kernels launched on
/// different streams.
void emit_reduce_aggregate_merge(llvm::Module& module, AggregateLayout const& layout)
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

  for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
    llvm::Value* source_value =
      builder.CreateLoad(i64_ty, aggregate_partial_slot_ptr(builder, src, idx), "src_val");
    llvm::Value* destination_slot = aggregate_partial_slot_ptr(builder, dst, idx);
    switch (layout.partials[idx].kind) {
      case PartialAccumulator::Kind::sum:
      case PartialAccumulator::Kind::count:
        aggregate_atomic_add_i64(builder, context, destination_slot, source_value);
        break;
      case PartialAccumulator::Kind::min:
        aggregate_atomic_min_i64(builder, context, destination_slot, source_value);
        break;
      case PartialAccumulator::Kind::max:
        aggregate_atomic_max_i64(builder, context, destination_slot, source_value);
        break;
    }
  }
  builder.CreateRetVoid();
}

/// Emits `aggregate_extract`: computes each output aggregate's final value from the partial slots
/// and writes it to row 0 of its output column. The function is called single-threaded by the
/// reduce framework so no atomics are needed here.
void emit_reduce_aggregate_extract(llvm::Module& module, AggregateLayout const& layout)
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

  // The output table holds one plain, non-nullable, fixed-width column per aggregate, so
  // `make_slot_map` assigns each output column exactly one value slot, in output order.
  std::vector<ColumnDescriptor> descriptors;
  descriptors.reserve(layout.outputs.size());
  for (AggregateOutput const& output : layout.outputs) {
    descriptors.push_back(ColumnDescriptor{.type = output.output_type});
  }
  SlotMap const output_slots = make_slot_map(descriptors);

  for (SizeType out_idx = 0; out_idx < static_cast<SizeType>(layout.outputs.size()); ++out_idx) {
    //  Every supported output type (INT64, DECIMAL64) stores as i64, so we hardcode the type here.
    auto* value    = emit_aggregate_output_value(builder, state, i64_ty, layout.outputs[out_idx]);
    auto* slot_ptr = builder.CreateConstInBoundsGEP1_32(
      ptr_ty, output_columns, output_slots.columns[out_idx].data, "out_slot_ptr");
    auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "out_slot_data");
    builder.CreateStore(value, data_ptr);
  }
  builder.CreateRetVoid();
}

}  // namespace

ReduceBitcode emit_reduce(Expression const* predicate,
                          std::vector<AggregationNode::Aggregate> const& aggregates,
                          std::vector<ColumnDescriptor> const& input_columns,
                          std::vector<SizeType> const& preload_columns)
{
  DBCOMPILER_EXPECTS(!aggregates.empty(), "emit_reduce requires at least one aggregate");
  // The layout builder deduplicates the aggregates into partial slots and enforces what the
  // emitters support.
  AggregateLayout const layout = build_aggregate_layout(aggregates);

  // Per-column routing descriptors shared by the aggregate and filter emission below; the
  // DualIndexAccess constructor validates them.
  std::vector<std::optional<AccessPlan>> const access_info =
    make_access_plans(input_columns, preload_columns);

  // Share the state layout among the four fragments, so they agree on slot addresses by
  // construction.
  llvm::LLVMContext agg_context;
  auto agg_module = create_nvvm_module("aggregate_module", agg_context);
  emit_aggregate_init(*agg_module, layout);
  emit_reduce_aggregate_update(*agg_module, layout, access_info);
  emit_reduce_aggregate_merge(*agg_module, layout);
  emit_reduce_aggregate_extract(*agg_module, layout);

  std::vector<DataType> output_column_types;
  output_column_types.reserve(layout.outputs.size());
  for (AggregateOutput const& output : layout.outputs) {
    output_column_types.push_back(output.output_type);
  }

  ReduceBitcode bitcode{
    NvvmSource{serialize_to_bitcode(*agg_module), "aggregate.bc", preload_columns},
    {},
    layout.state_size_bytes,
    std::move(output_column_types)};
  if (predicate != nullptr) {
    bitcode.filter_source =
      NvvmSource{emit_filter_bitcode_from_access_plans(*predicate, access_info),
                 "filter_predicate.bc",
                 preload_columns};
  }
  return bitcode;
}

}  // namespace dbcompiler
