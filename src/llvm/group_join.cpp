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
#include "module.hpp"
#include "types.hpp"

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/llvm/group_join.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <optional>
#include <vector>

namespace dbcompiler {

namespace {

struct BuildGroupKey {
  std::shared_ptr<Expression const> expression;
  DataType type;
};

std::vector<BuildGroupKey> resolve_build_group_keys(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<ColumnDescriptor> const& build_columns)
{
  DBCOMPILER_EXPECTS(!keys.empty(), "GroupJoin requires at least one group key");
  std::vector<BuildGroupKey> resolved;
  resolved.reserve(keys.size());
  for (std::shared_ptr<Expression const> const& key : keys) {
    ColumnRefExpression const* column = dynamic_cast<ColumnRefExpression const*>(key.get());
    DBCOMPILER_EXPECTS(column != nullptr && column->input_side() == ExpressionInputSide::unscoped,
                       "GroupJoin group keys must be unscoped build column references",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(column->column_idx() < build_columns.size(),
                       "GroupJoin group key column index is out of range");
    DBCOMPILER_EXPECTS(column->type() == build_columns[column->column_idx()].type,
                       "GroupJoin group key type does not match the build column");
    DBCOMPILER_EXPECTS(!column->type().nullable() && column->type().is_fixed_width(),
                       "GroupJoin group keys must be non-nullable fixed-width columns",
                       NotImplementedError);
    resolved.push_back({key, column->type()});
  }
  return resolved;
}

std::vector<ColumnRefExpression const*> resolve_probe_count_inputs(
  AggregateLayout const& layout, std::vector<ColumnDescriptor> const& probe_columns)
{
  std::vector<ColumnRefExpression const*> inputs;
  inputs.reserve(layout.partials.size());
  for (PartialAccumulator const& partial : layout.partials) {
    DBCOMPILER_EXPECTS(partial.kind == PartialAccumulator::Kind::count,
                       "GroupJoin supports COUNT aggregates only",
                       NotImplementedError);
    if (partial.input == nullptr) {
      inputs.push_back(nullptr);
      continue;
    }
    ColumnRefExpression const* column =
      dynamic_cast<ColumnRefExpression const*>(partial.input.get());
    DBCOMPILER_EXPECTS(column != nullptr && column->input_side() == ExpressionInputSide::unscoped,
                       "GroupJoin COUNT input must be an unscoped probe column reference",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(column->column_idx() < probe_columns.size(),
                       "GroupJoin COUNT input column index is out of range");
    DBCOMPILER_EXPECTS(column->type() == probe_columns[column->column_idx()].type,
                       "GroupJoin COUNT input type does not match the probe column");
    inputs.push_back(column);
  }
  for (AggregateOutput const& output : layout.outputs) {
    DBCOMPILER_EXPECTS(output.function == AggregationNode::AggregateFunction::COUNT,
                       "GroupJoin supports COUNT aggregates only",
                       NotImplementedError);
  }
  return inputs;
}

void emit_group_join_update(llvm::Module& module,
                            AggregateLayout const& layout,
                            std::vector<std::optional<AccessPlan>> const& access_plans,
                            std::vector<ColumnRefExpression const*> const& count_inputs)
{
  DBCOMPILER_EXPECTS(count_inputs.size() == layout.partials.size(),
                     "GroupJoin COUNT inputs must match aggregate partials");
  llvm::LLVMContext& context      = module.getContext();
  llvm::Type* void_type           = llvm::Type::getVoidTy(context);
  llvm::Type* int32_type          = llvm::Type::getInt32Ty(context);
  llvm::Type* int64_type          = llvm::Type::getInt64Ty(context);
  llvm::PointerType* pointer_type = llvm::PointerType::get(context, /*AddressSpace=*/0);
  llvm::FunctionType* function_type =
    llvm::FunctionType::get(void_type,
                            {pointer_type, pointer_type, pointer_type, int32_type, int32_type},
                            /*isVarArg=*/false);
  llvm::Function* function = llvm::Function::Create(
    function_type, llvm::Function::ExternalLinkage, "aggregate_update", &module);

  llvm::Function::arg_iterator arguments = function->arg_begin();
  llvm::Value* state                     = &*arguments++;
  llvm::Value* probe_columns             = &*arguments++;
  llvm::Value* shared_base               = &*arguments++;
  llvm::Value* local_idx                 = &*arguments++;
  llvm::Value* global_idx                = &*arguments++;

  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  llvm::IRBuilder<> builder{entry};
  DualIndexAccess access{probe_columns, shared_base, local_idx, global_idx, access_plans};
  llvm::Value* one = llvm::ConstantInt::get(int64_type, 1);
  for (SizeType partial_idx = 0; partial_idx < static_cast<SizeType>(layout.partials.size());
       ++partial_idx) {
    ColumnRefExpression const* column = count_inputs[partial_idx];
    llvm::Value* slot                 = aggregate_partial_slot_ptr(builder, state, partial_idx);
    if (column == nullptr || !column->type().nullable()) {
      aggregate_atomic_add_i64(builder, context, slot, one);
      continue;
    }

    llvm::Value* is_valid          = access.emit_column_validity(builder, *column);
    llvm::BasicBlock* count_update = llvm::BasicBlock::Create(context, "count_valid", function);
    llvm::BasicBlock* count_continue =
      llvm::BasicBlock::Create(context, "count_continue", function);
    builder.CreateCondBr(is_valid, count_update, count_continue);

    builder.SetInsertPoint(count_update);
    aggregate_atomic_add_i64(builder, context, slot, one);
    builder.CreateBr(count_continue);

    builder.SetInsertPoint(count_continue);
  }
  builder.CreateRetVoid();
}

SlotMap make_output_slot_map(std::vector<BuildGroupKey> const& keys, AggregateLayout const& layout)
{
  std::vector<ColumnDescriptor> output_columns;
  output_columns.reserve(keys.size() + layout.outputs.size());
  for (BuildGroupKey const& key : keys) {
    output_columns.push_back(ColumnDescriptor{key.type});
  }
  for (AggregateOutput const& output : layout.outputs) {
    output_columns.push_back(ColumnDescriptor{output.output_type});
  }
  return make_slot_map(output_columns);
}

void emit_output_value(llvm::IRBuilder<>& builder,
                       llvm::Value* output_columns,
                       SizeType output_slot,
                       llvm::Value* output_row_idx,
                       llvm::Value* value,
                       llvm::Type* value_type)
{
  llvm::PointerType* pointer_type =
    llvm::PointerType::get(builder.getContext(), /*AddressSpace=*/0);
  llvm::Value* slot_ptr =
    builder.CreateConstInBoundsGEP1_32(pointer_type, output_columns, output_slot, "out_slot_ptr");
  llvm::Value* data_ptr = builder.CreateLoad(pointer_type, slot_ptr, "out_slot_data");
  llvm::Value* element_ptr =
    builder.CreateInBoundsGEP(value_type, data_ptr, output_row_idx, "out_element");
  builder.CreateStore(value, element_ptr);
}

void emit_group_join_extract(llvm::Module& module,
                             std::vector<BuildGroupKey> const& keys,
                             AggregateLayout const& layout,
                             std::vector<std::optional<AccessPlan>> const& build_access_plans)
{
  llvm::LLVMContext& context        = module.getContext();
  llvm::Type* void_type             = llvm::Type::getVoidTy(context);
  llvm::Type* int16_type            = llvm::Type::getInt16Ty(context);
  llvm::Type* int32_type            = llvm::Type::getInt32Ty(context);
  llvm::Type* int64_type            = llvm::Type::getInt64Ty(context);
  llvm::PointerType* pointer_type   = llvm::PointerType::get(context, /*AddressSpace=*/0);
  llvm::FunctionType* function_type = llvm::FunctionType::get(
    void_type,
    {pointer_type, int32_type, pointer_type, pointer_type, int32_type, int16_type},
    /*isVarArg=*/false);
  llvm::Function* function = llvm::Function::Create(
    function_type, llvm::Function::ExternalLinkage, "aggregate_extract", &module);

  llvm::Function::arg_iterator arguments = function->arg_begin();
  llvm::Value* build_columns             = &*arguments++;
  llvm::Value* build_row_idx             = &*arguments++;
  llvm::Value* state                     = &*arguments++;
  llvm::Value* output_columns            = &*arguments++;
  llvm::Value* output_row_idx            = &*arguments++;
  ++arguments;  // chunk_idx is unused because the concatenate build has one dense row space.

  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  llvm::IRBuilder<> builder{entry};
  llvm::Value* null_shared = llvm::ConstantPointerNull::get(pointer_type);
  DualIndexAccess build_access{
    build_columns, null_shared, build_row_idx, build_row_idx, build_access_plans};
  SlotMap const output_slots = make_output_slot_map(keys, layout);

  for (SizeType key_idx = 0; key_idx < static_cast<SizeType>(keys.size()); ++key_idx) {
    BuildGroupKey const& key = keys[key_idx];
    ExpressionCompiler compiler{builder, build_access};
    llvm::Value* value     = compiler.compile(*key.expression);
    llvm::Type* value_type = fixed_width_llvm_type(context, key.type);
    emit_output_value(builder,
                      output_columns,
                      output_slots.columns[key_idx].data,
                      output_row_idx,
                      value,
                      value_type);
  }

  SizeType const num_keys = static_cast<SizeType>(keys.size());
  for (SizeType output_idx = 0; output_idx < static_cast<SizeType>(layout.outputs.size());
       ++output_idx) {
    llvm::Value* value =
      emit_aggregate_output_value(builder, state, int64_type, layout.outputs[output_idx]);
    emit_output_value(builder,
                      output_columns,
                      output_slots.columns[num_keys + output_idx].data,
                      output_row_idx,
                      value,
                      int64_type);
  }
  builder.CreateRetVoid();
}

}  // namespace

GroupJoinBitcode emit_group_join(
  std::vector<std::shared_ptr<Expression const>> const& build_group_keys,
  std::vector<AggregationNode::Aggregate> const& probe_aggregates,
  std::vector<ColumnDescriptor> const& build_columns,
  std::vector<ColumnDescriptor> const& probe_columns,
  std::vector<SizeType> const& probe_preload_columns)
{
  std::vector<BuildGroupKey> const resolved_keys =
    resolve_build_group_keys(build_group_keys, build_columns);
  AggregateLayout const layout = build_aggregate_layout(probe_aggregates);
  std::vector<ColumnRefExpression const*> const count_inputs =
    resolve_probe_count_inputs(layout, probe_columns);

  std::vector<std::optional<AccessPlan>> const probe_access_plans =
    make_access_plans(probe_columns, probe_preload_columns);
  std::vector<std::optional<AccessPlan>> const build_access_plans =
    make_access_plans(build_columns, {});

  GroupJoinBitcode result;
  result.init_source = emit_symbol_module(
    "aggregate_init", {}, [&](llvm::Module& module) { emit_aggregate_init(module, layout); });
  result.update_source =
    emit_symbol_module("aggregate_update", probe_preload_columns, [&](llvm::Module& module) {
      emit_group_join_update(module, layout, probe_access_plans, count_inputs);
    });
  result.extract_source = emit_symbol_module("aggregate_extract", {}, [&](llvm::Module& module) {
    emit_group_join_extract(module, resolved_keys, layout, build_access_plans);
  });
  result.state_size     = layout.state_size_bytes;
  result.key_column_types.reserve(resolved_keys.size());
  for (BuildGroupKey const& key : resolved_keys) {
    result.key_column_types.push_back(key.type);
  }
  result.output_aggregate_column_types.reserve(layout.outputs.size());
  for (AggregateOutput const& output : layout.outputs) {
    result.output_aggregate_column_types.push_back(output.output_type);
  }
  return result;
}

}  // namespace dbcompiler
