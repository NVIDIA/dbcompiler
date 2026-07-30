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
#include "row_comparator.hpp"
#include "types.hpp"

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/AtomicOrdering.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// ===== Groupby aggregate emission (shared-partial state) =====

// Returns a pointer to the idx-th i64 partial slot in the state byte buffer.
llvm::Value* groupby_partial_slot_ptr(llvm::IRBuilder<>& builder,
                                      llvm::Value* state,
                                      llvm::Type* i64_ty,
                                      SizeType idx)
{ return builder.CreateConstInBoundsGEP1_32(i64_ty, state, idx, "partial_slot"); }

// Atomically adds an i64 value into a state slot with device-scope monotonic ordering, matching
// the single-slot reduction model used by the reduce emitter above.
void groupby_atomic_add_i64(llvm::IRBuilder<>& builder,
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

void expect_supported_groupby_sum_partial(PartialAccumulator const& partial)
{
  DBCOMPILER_EXPECTS(partial.input != nullptr, "SUM partial requires an input expression");
  DataType::TypeId const type_id = partial.input->type().type_id();
  DBCOMPILER_EXPECTS(type_id == DataType::INT32 || type_id == DataType::DECIMAL64,
                     "groupby SUM partial supports INT32 or DECIMAL64 input only",
                     NotImplementedError);
}

// Returns a copy of `access_plans` with the preload routing cleared, for fragments that read rows
// from global memory only (stored representatives and extract inputs are never staged).
std::vector<AccessPlan> strip_preload(std::vector<AccessPlan> access_plans)
{
  for (AccessPlan& plan : access_plans) {
    plan.row_slot.preloaded = false;
  }
  return access_plans;
}

// Emits `void aggregate_init(ptr state)` that zeroes every i64 partial slot.
void emit_groupby_aggregate_init(llvm::Module& module, AggregateLayout const& layout)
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

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  auto* zero = llvm::ConstantInt::get(i64_ty, 0);
  for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
    builder.CreateStore(zero, groupby_partial_slot_ptr(builder, state, i64_ty, idx));
  }
  builder.CreateRetVoid();
}

// Emits the local groupby's `void aggregate_update(ptr state, ptr cols, ptr shared_base,
// i32 local_idx, i32 global_idx)` that folds one raw input row into the partial aggregate state.
void emit_groupby_aggregate_update_local(llvm::Module& module,
                                         AggregateLayout const& layout,
                                         std::vector<AccessPlan> const& access_info)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty =
    llvm::FunctionType::get(void_ty, {ptr_ty, ptr_ty, ptr_ty, i32_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_update", &module);
  auto args_it = func->arg_begin();
  auto* state  = &*args_it++;
  state->setName("state");
  auto* cols = &*args_it++;
  cols->setName("cols");
  auto* shared_base = &*args_it++;
  shared_base->setName("shared_base");
  auto* local_idx = &*args_it++;
  local_idx->setName("local_idx");
  auto* global_idx = &*args_it++;
  global_idx->setName("global_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  auto* one = llvm::ConstantInt::get(i64_ty, 1);

  for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
    PartialAccumulator const& partial = layout.partials[idx];
    auto* slot                        = groupby_partial_slot_ptr(builder, state, i64_ty, idx);
    switch (partial.kind) {
      case PartialAccumulator::Kind::count:
        DBCOMPILER_EXPECTS(partial.input == nullptr, "COUNT partial must not have input");
        groupby_atomic_add_i64(builder, context, slot, one);
        continue;
      case PartialAccumulator::Kind::sum: {
        expect_supported_groupby_sum_partial(partial);
        DualIndexAccess access{cols, shared_base, local_idx, global_idx, access_info};
        ExpressionCompiler compiler{builder, access};
        auto* value = compiler.compile(*partial.input);
        llvm::Value* value_i64 =
          (partial.input->type().type_id() == DataType::INT32)
            ? static_cast<llvm::Value*>(builder.CreateSExt(value, i64_ty, "value_i64"))
            : value;
        groupby_atomic_add_i64(builder, context, slot, value_i64);
        continue;
      }
      case PartialAccumulator::Kind::min:
        throw NotImplementedError{"groupby MIN partial is not implemented"};
      case PartialAccumulator::Kind::max:
        throw NotImplementedError{"groupby MAX partial is not implemented"};
    }
  }
  builder.CreateRetVoid();
}

// Emits the global groupby's `void aggregate_update(ptr state, ptr cols, ptr shared_base,
// i32 local_idx, i32 global_idx)` that aggregates one input row into the state.
void emit_groupby_aggregate_update_global(llvm::Module& module,
                                          AggregateLayout const& layout,
                                          SizeType num_key_columns,
                                          std::vector<AccessPlan> const& access_info)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty =
    llvm::FunctionType::get(void_ty, {ptr_ty, ptr_ty, ptr_ty, i32_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_update", &module);
  auto args_it = func->arg_begin();
  auto* state  = &*args_it++;
  state->setName("state");
  auto* cols = &*args_it++;
  cols->setName("cols");
  auto* shared_base = &*args_it++;
  shared_base->setName("shared_base");
  auto* local_idx = &*args_it++;
  local_idx->setName("local_idx");
  auto* global_idx = &*args_it++;
  global_idx->setName("global_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  DualIndexAccess access{cols, shared_base, local_idx, global_idx, access_info};
  for (SizeType slot = 0; slot < static_cast<SizeType>(layout.partials.size()); ++slot) {
    PartialAccumulator const& partial = layout.partials[slot];
    switch (partial.kind) {
      case PartialAccumulator::Kind::count:
        DBCOMPILER_EXPECTS(partial.input == nullptr, "COUNT partial must not have input");
        break;
      case PartialAccumulator::Kind::sum: expect_supported_groupby_sum_partial(partial); break;
      case PartialAccumulator::Kind::min:
        throw NotImplementedError{"groupby MIN partial is not implemented"};
      case PartialAccumulator::Kind::max:
        throw NotImplementedError{"groupby MAX partial is not implemented"};
    }
    // FIXME: This is assuming the global groupby's input is the local groupby's output, which is
    // not always the case. It assumes each input column is a dense i64 partial.
    ColumnRefExpression const partial_column{num_key_columns + slot, DataType{DataType::INT64}};
    auto* value = access.emit_column_data(builder, partial_column);
    groupby_atomic_add_i64(
      builder, context, groupby_partial_slot_ptr(builder, state, i64_ty, slot), value);
  }
  builder.CreateRetVoid();
}

// ===== Groupby key emission (row_equal / row_hash) =====

// A grouping key resolved to a concrete input column and its declared type.
struct KeyColumn {
  SizeType column_idx;
  DataType type;
};

// Extracts (is_column_ref, column_idx, type) from a key expression without RTTI. v1 only supports
// bare ColumnRefExpression keys; derived key expressions are rejected by the caller.
class KeyColumnProbe : public ExpressionVisitor {
 public:
  void visit(LiteralExpression const&) override {}
  void visit(ColumnRefExpression const& node) override
  {
    is_column_ref_ = true;
    column_idx_    = node.column_idx();
    type_          = node.type();
  }
  void visit(BinaryExpression const&) override {}
  void visit(UnaryExpression const&) override {}

  [[nodiscard]] bool is_column_ref() const { return is_column_ref_; }
  [[nodiscard]] SizeType column_idx() const { return column_idx_; }
  [[nodiscard]] DataType type() const { return type_; }

 private:
  bool is_column_ref_  = false;
  SizeType column_idx_ = 0;
  DataType type_{DataType::INT32};
};

// Resolves key expressions to (column, type) pairs. v1 requires each key to be a bare
// ColumnRefExpression.
std::vector<KeyColumn> key_columns_from_expressions(
  std::vector<std::shared_ptr<Expression const>> const& keys)
{
  std::vector<KeyColumn> columns;
  columns.reserve(keys.size());
  for (auto const& key : keys) {
    DBCOMPILER_EXPECTS(key != nullptr, "groupby key expression must not be null");
    KeyColumnProbe probe;
    key->accept(probe);
    DBCOMPILER_EXPECTS(probe.is_column_ref(),
                       "groupby key must be a bare column reference (v1)",
                       NotImplementedError);
    // Reject nullable keys: row_hash/row_equal read the data slot (fixed-width) or StringView word
    // (string) directly, so a NULL row's sentinel would collide with a valid value. Null-aware
    // grouping is a separate feature.
    DBCOMPILER_EXPECTS(!probe.type().nullable(),
                       "nullable groupby key is not supported (its NULL sentinel would collide "
                       "with valid key values)",
                       NotImplementedError);
    columns.push_back(KeyColumn{probe.column_idx(), probe.type()});
  }
  return columns;
}

// Emits `bool row_equal(ptr lhs_cols, ptr shared_base, i32 lhs_local_idx, i32 lhs_global_idx, ptr
// rhs_cols, i32 rhs_global_idx)`. The lhs is the incoming row, read through the dual-index access.
// The rhs is the stored representative, which is never preloaded, so it is read global-only from
// its own ColumnLayout at rhs_global_idx.
void emit_groupby_row_equal(llvm::Module& module,
                            std::vector<KeyColumn> const& keys,
                            std::vector<AccessPlan> const& access_info)
{
  auto& context = module.getContext();
  auto* i1_ty   = llvm::Type::getInt1Ty(context);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(
    i1_ty, {ptr_ty, ptr_ty, i32_ty, i32_ty, ptr_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "row_equal", &module);
  auto args_it   = func->arg_begin();
  auto* lhs_cols = &*args_it++;
  lhs_cols->setName("lhs_cols");
  auto* shared_base = &*args_it++;
  shared_base->setName("shared_base");
  auto* lhs_local_idx = &*args_it++;
  lhs_local_idx->setName("lhs_local_idx");
  auto* lhs_global_idx = &*args_it++;
  lhs_global_idx->setName("lhs_global_idx");
  auto* rhs_cols = &*args_it++;
  rhs_cols->setName("rhs_cols");
  auto* rhs_global_idx = &*args_it++;
  rhs_global_idx->setName("rhs_global_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  // The rhs reads the stored representative from global memory only, so its shared_base and
  // local_idx are unused -- pass a null base and reuse the global index for the unused slot.
  // TODO: Consider adding a global-only DualIndexAccess factory so callers don't have to
  // synthesize unused dual-index arguments.
  DualIndexAccess lhs_access{lhs_cols, shared_base, lhs_local_idx, lhs_global_idx, access_info};
  DualIndexAccess rhs_access{rhs_cols,
                             llvm::ConstantPointerNull::get(ptr_ty),
                             rhs_global_idx,
                             rhs_global_idx,
                             strip_preload(access_info)};

  llvm::Function* equal_helper = nullptr;
  llvm::Value* result          = llvm::ConstantInt::getTrue(context);
  for (KeyColumn const& key : keys) {
    llvm::Value* key_equal = nullptr;
    if (key.type.type_id() == DataType::STRING) {
      if (equal_helper == nullptr) { equal_helper = emit_string_column_equal(module); }
      // Both sides read the same column of the same schema, so they share its slots.
      AccessPlan const& plan = access_info[key.column_idx];
      auto* data_slot        = llvm::ConstantInt::get(i32_ty, plan.data_slot);
      auto* varlen_slot      = llvm::ConstantInt::get(i32_ty, plan.varlen_slot);
      key_equal              = builder.CreateCall(equal_helper,
                                                  {lhs_cols,
                                                   data_slot,
                                                   varlen_slot,
                                                   lhs_global_idx,
                                                   rhs_cols,
                                                   data_slot,
                                                   varlen_slot,
                                                   rhs_global_idx},
                                                  "str_key_equal");
    } else {
      ColumnRefExpression const key_column{key.column_idx, key.type};
      auto* lhs_value = lhs_access.emit_column_data(builder, key_column);
      auto* rhs_value = rhs_access.emit_column_data(builder, key_column);
      key_equal       = builder.CreateICmpEQ(lhs_value, rhs_value, "key_equal");
    }
    result = builder.CreateAnd(result, key_equal, "row_equal_acc");
  }
  builder.CreateRet(result);
}

// Emits `uint32_t row_hash(ptr cols, ptr shared_base, i32 local_idx, i32 global_idx)` over the
// incoming row.
void emit_groupby_row_hash(llvm::Module& module,
                           std::vector<KeyColumn> const& keys,
                           std::vector<AccessPlan> const& access_info)
{
  auto& context = module.getContext();
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty =
    llvm::FunctionType::get(i32_ty, {ptr_ty, ptr_ty, i32_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "row_hash", &module);
  auto args_it = func->arg_begin();
  auto* cols   = &*args_it++;
  cols->setName("cols");
  auto* shared_base = &*args_it++;
  shared_base->setName("shared_base");
  auto* local_idx = &*args_it++;
  local_idx->setName("local_idx");
  auto* global_idx = &*args_it++;
  global_idx->setName("global_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  DualIndexAccess access{cols, shared_base, local_idx, global_idx, access_info};
  llvm::Function* hash_helper = nullptr;
  llvm::Value* hash           = llvm::ConstantInt::get(i32_ty, 0);
  for (KeyColumn const& key : keys) {
    if (key.type.type_id() == DataType::STRING) {
      if (hash_helper == nullptr) { hash_helper = emit_string_key_hash_helper(module); }
      AccessPlan const& plan = access_info[key.column_idx];
      auto* data_slot        = llvm::ConstantInt::get(i32_ty, plan.data_slot);
      auto* varlen_slot      = llvm::ConstantInt::get(i32_ty, plan.varlen_slot);
      hash                   = builder.CreateCall(
        hash_helper, {cols, data_slot, varlen_slot, global_idx, hash}, "str_key_hash");
    } else {
      ColumnRefExpression const key_column{key.column_idx, key.type};
      auto* value = access.emit_column_data(builder, key_column);
      hash        = emit_xxhash32_value(builder, context, value, hash);
    }
  }
  builder.CreateRet(hash);
}

// ===== Groupby extract (materialize one output row per group) =====

// The output table's slot assignment. Extract writes one row of `keys ++ values`: each key keeps
// the type it had on the input, and each value uses its declared partial or final output type.
SlotMap make_output_slot_map(std::vector<KeyColumn> const& keys,
                             std::vector<DataType> const& value_types)
{
  std::vector<ColumnDescriptor> descriptors;
  descriptors.reserve(keys.size() + value_types.size());
  for (KeyColumn const& key : keys) {
    descriptors.push_back(ColumnDescriptor{.type = key.type});
  }
  for (DataType const type : value_types) {
    descriptors.push_back(ColumnDescriptor{.type = type});
  }
  return make_slot_map(descriptors);
}

// Stores `value` into output layout slot `slot_idx` at `output_row`.
void emit_store_to_output_slot(llvm::IRBuilder<>& builder,
                               llvm::Value* output_cols,
                               llvm::Value* output_row,
                               unsigned int slot_idx,
                               llvm::Value* value,
                               llvm::Type* elem_ty)
{
  auto& context = builder.getContext();
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* slot_ptr =
    builder.CreateConstInBoundsGEP1_32(ptr_ty, output_cols, slot_idx, "out_slot_ptr");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "out_slot_data");
  auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, data_ptr, output_row, "out_slot_elem");
  builder.CreateStore(value, elem_ptr);
}

// Writes the key columns of one output row. Output column i (0..num_keys) receives key i, copied
// from the representative row's input column `keys[i].column_idx`, read global-only from the
// `input_cols` ColumnLayout at `input_global_idx`. For STRING keys, `global_phase` selects whether
// to copy the StringView word verbatim (for local groupby) or to write a (chunk_idx | row_idx<<16)
// reference (for global groupby). Fixed-width keys are copied verbatim in both phases.
void emit_extract_key_columns(llvm::IRBuilder<>& builder,
                              llvm::LLVMContext& context,
                              std::vector<KeyColumn> const& keys,
                              llvm::Value* input_cols,
                              llvm::Value* input_global_idx,
                              llvm::Value* output_columns,
                              llvm::Value* output_row,
                              llvm::Value* chunk_idx,
                              bool global_phase,
                              std::vector<AccessPlan> const& access_info,
                              SlotMap const& output_slots,
                              llvm::Type* i64_ty)
{
  // The representative is never preloaded, so read it from global memory directly. shared_base and
  // local_idx are unused on the global branch; pass a null base and reuse the global index.
  auto* null_shared_base =
    llvm::ConstantPointerNull::get(llvm::PointerType::get(context, /*AddrSpace=*/0));
  DualIndexAccess input_access{
    input_cols, null_shared_base, input_global_idx, input_global_idx, strip_preload(access_info)};
  for (SizeType out_col = 0; out_col < static_cast<SizeType>(keys.size()); ++out_col) {
    KeyColumn const& key = keys[out_col];
    if (key.type.type_id() == DataType::STRING && global_phase) {
      // ref = (chunk_idx | input_global_idx << 16)
      auto* ref =
        builder.CreateOr(builder.CreateZExt(chunk_idx, i64_ty),
                         builder.CreateShl(builder.CreateZExt(input_global_idx, i64_ty), 16),
                         "key_ref");
      emit_store_to_output_slot(
        builder, output_columns, output_row, output_slots.columns[out_col].data, ref, i64_ty);
      continue;
    }
    // Otherwise copy the key value verbatim: the i64 StringView word for STRING keys (in local
    // groupby), or the decoded fixed-width value for fixed-width keys.
    auto* elem_ty = fixed_width_llvm_type(context, key.type);
    ColumnRefExpression const key_column{key.column_idx, key.type};
    auto* value = input_access.emit_column_data(builder, key_column);
    emit_store_to_output_slot(
      builder, output_columns, output_row, output_slots.columns[out_col].data, value, elem_ty);
  }
}

// Creates `void aggregate_extract(ptr input_cols, i32 input_global_idx, ptr state,  ptr
// output_columns, i32 output_row_idx, i16 chunk_idx)` and positions the builder at its entry.
llvm::Function* create_aggregate_extract(llvm::Module& module, llvm::IRBuilder<>& builder)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* i16_ty  = llvm::Type::getInt16Ty(context);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(
    void_ty, {ptr_ty, i32_ty, ptr_ty, ptr_ty, i32_ty, i16_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_extract", &module);
  char const* names[] = {
    "input_cols", "input_global_idx", "state", "output_columns", "output_row_idx", "chunk_idx"};
  unsigned idx = 0;
  for (auto& arg : func->args()) {
    arg.setName(names[idx++]);
  }
  builder.SetInsertPoint(llvm::BasicBlock::Create(context, "entry", func));
  return func;
}

// Local extract: writes the keys (copied from the representative row) followed by every partial
// slot, in layout order.
void emit_groupby_local_extract(llvm::Module& module,
                                std::vector<KeyColumn> const& keys,
                                AggregateLayout const& layout,
                                std::vector<AccessPlan> const& access_info)
{
  auto& context = module.getContext();
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  llvm::IRBuilder<> builder{context};
  auto* func             = create_aggregate_extract(module, builder);
  auto args              = func->arg_begin();
  auto* input_cols       = &*args++;
  auto* input_global_idx = &*args++;
  auto* state            = &*args++;
  auto* output_columns   = &*args++;
  auto* output_row       = &*args++;
  auto* chunk_idx        = &*args++;

  SlotMap const output_slots = make_output_slot_map(keys, partial_column_types(layout));
  emit_extract_key_columns(builder,
                           context,
                           keys,
                           input_cols,
                           input_global_idx,
                           output_columns,
                           output_row,
                           chunk_idx,
                           /*global_phase=*/false,
                           access_info,
                           output_slots,
                           i64_ty);

  SizeType const num_keys = static_cast<SizeType>(keys.size());
  for (SizeType slot = 0; slot < static_cast<SizeType>(layout.partials.size()); ++slot) {
    auto* value =
      builder.CreateLoad(i64_ty, groupby_partial_slot_ptr(builder, state, i64_ty, slot), "partial");
    emit_store_to_output_slot(builder,
                              output_columns,
                              output_row,
                              output_slots.columns[num_keys + slot].data,
                              value,
                              i64_ty);
  }
  builder.CreateRetVoid();
}

// Global extract: writes the keys (string keys as (chunk,row) references) followed by every output
// aggregate's final value -- SUM/COUNT read their partial slot directly, AVG is sum/count truncated
// toward zero (== floor for non-negative operands).
void emit_groupby_global_extract(llvm::Module& module,
                                 std::vector<KeyColumn> const& keys,
                                 AggregateLayout const& layout,
                                 std::vector<AccessPlan> const& access_info)
{
  auto& context = module.getContext();
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  llvm::IRBuilder<> builder{context};
  auto* func             = create_aggregate_extract(module, builder);
  auto args              = func->arg_begin();
  auto* input_cols       = &*args++;
  auto* input_global_idx = &*args++;
  auto* state            = &*args++;
  auto* output_columns   = &*args++;
  auto* output_row       = &*args++;
  auto* chunk_idx        = &*args++;

  std::vector<DataType> output_types;
  output_types.reserve(layout.outputs.size());
  for (AggregateOutput const& output : layout.outputs) {
    output_types.push_back(output.output_type);
  }
  SlotMap const output_slots = make_output_slot_map(keys, output_types);
  emit_extract_key_columns(builder,
                           context,
                           keys,
                           input_cols,
                           input_global_idx,
                           output_columns,
                           output_row,
                           chunk_idx,
                           /*global_phase=*/true,
                           access_info,
                           output_slots,
                           i64_ty);

  SizeType const num_keys = static_cast<SizeType>(keys.size());
  for (SizeType out = 0; out < static_cast<SizeType>(layout.outputs.size()); ++out) {
    AggregateOutput const& output = layout.outputs[out];
    auto const load_slot          = [&](SizeType partial_idx) {
      return builder.CreateLoad(
        i64_ty, groupby_partial_slot_ptr(builder, state, i64_ty, partial_idx), "slot");
    };
    llvm::Value* value = nullptr;
    switch (output.function) {
      case AggregationNode::AggregateFunction::SUM:
        value = load_slot(output.value_partial_idx);
        break;
      case AggregationNode::AggregateFunction::COUNT:
        value = load_slot(output.count_partial_idx);
        break;
      case AggregationNode::AggregateFunction::AVG:
        // sum / count via sdiv: truncated toward zero (== floor for the non-negative Q1 case;
        // differs from mathematical floor for negative sums). count >= 1 for any materialized
        // group, so no divide-by-zero.
        value = builder.CreateSDiv(
          load_slot(output.value_partial_idx), load_slot(output.count_partial_idx), "avg");
        break;
      case AggregationNode::AggregateFunction::MIN:
        throw NotImplementedError{"groupby MIN extract is not implemented"};
      case AggregationNode::AggregateFunction::MAX:
        throw NotImplementedError{"groupby MAX extract is not implemented"};
    }
    emit_store_to_output_slot(builder,
                              output_columns,
                              output_row,
                              output_slots.columns[num_keys + out].data,
                              value,
                              i64_ty);
  }
  builder.CreateRetVoid();
}

}  // namespace

namespace {

// Remaps keys to their positions in the local-output table (keys ++ partials), keeping the type.
// The global phase reads the local output, where key i lives at column i regardless of which input
// column it originally came from -- so global row_hash / row_equal / extract must use these
// positions, not the original scan column indices.
std::vector<KeyColumn> remap_keys_to_local_output(std::vector<KeyColumn> const& input_keys)
{
  std::vector<KeyColumn> output_keys;
  output_keys.reserve(input_keys.size());
  for (SizeType position = 0; position < static_cast<SizeType>(input_keys.size()); ++position) {
    output_keys.push_back(KeyColumn{position, input_keys[position].type});
  }
  return output_keys;
}

// Fills the key-column metadata (input column index and type for each output key) shared by both
// phases' bitcode structs.
void fill_key_metadata(std::vector<KeyColumn> const& key_columns,
                       std::vector<SizeType>& key_input_column_indices,
                       std::vector<DataType>& key_column_types)
{
  key_input_column_indices.reserve(key_columns.size());
  key_column_types.reserve(key_columns.size());
  for (KeyColumn const& key : key_columns) {
    key_input_column_indices.push_back(key.column_idx);
    key_column_types.push_back(key.type);
  }
}

// Use the exported symbol as a stable module identifier rather than a caller-specific name. This
// lets equivalent fragments serialize to identical bitcode and share a FragmentCache entry; the
// `aggregate_init` fragments emitted for the local and global phases are one example.
template <typename EmitFn>
NvvmSource emit_symbol_module(char const* symbol_name, EmitFn&& emit_fn)
{
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = create_nvvm_module(symbol_name, context);
  emit_fn(*module);
  return NvvmSource{serialize_to_bitcode(*module), std::string{symbol_name} + ".bc"};
}

}  // namespace

LocalGroupbyBitcode emit_local_groupby(Expression const* predicate,
                                       std::vector<std::shared_ptr<Expression const>> const& keys,
                                       std::vector<AggregationNode::Aggregate> const& aggregates,
                                       std::vector<ColumnDescriptor> const& input_columns,
                                       std::vector<SizeType> const& mapping_preload_columns,
                                       std::vector<SizeType> const& aggregate_preload_columns)
{
  std::vector<AccessPlan> const mapping_access_info =
    make_access_plans(input_columns, mapping_preload_columns);
  std::vector<AccessPlan> const aggregate_access_info =
    make_access_plans(input_columns, aggregate_preload_columns);
  std::vector<KeyColumn> const key_columns = key_columns_from_expressions(keys);
  AggregateLayout const layout             = build_aggregate_layout(aggregates);

  LocalGroupbyBitcode result;
  result.hasher_source     = emit_symbol_module("row_hash", [&](llvm::Module& module) {
    emit_groupby_row_hash(module, key_columns, mapping_access_info);
  });
  result.comparator_source = emit_symbol_module("row_equal", [&](llvm::Module& module) {
    emit_groupby_row_equal(module, key_columns, mapping_access_info);
  });
  result.init_source       = emit_symbol_module(
    "aggregate_init", [&](llvm::Module& module) { emit_groupby_aggregate_init(module, layout); });
  result.update_source  = emit_symbol_module("aggregate_update", [&](llvm::Module& module) {
    emit_groupby_aggregate_update_local(module, layout, aggregate_access_info);
  });
  result.extract_source = emit_symbol_module("aggregate_extract", [&](llvm::Module& module) {
    emit_groupby_local_extract(module, key_columns, layout, mapping_access_info);
  });
  result.has_filter     = predicate != nullptr;
  if (result.has_filter) {
    result.filter_source =
      NvvmSource{emit_filter_bitcode(*predicate, mapping_access_info), "filter_predicate.bc"};
  }
  result.state_size           = layout.state_size_bytes;
  result.partial_column_types = partial_column_types(layout);
  fill_key_metadata(key_columns, result.key_input_column_indices, result.key_column_types);
  return result;
}

GlobalGroupbyBitcode emit_global_groupby(std::vector<std::shared_ptr<Expression const>> const& keys,
                                         std::vector<AggregationNode::Aggregate> const& aggregates,
                                         std::vector<ColumnDescriptor> const& input_columns,
                                         std::vector<SizeType> const& preload_columns)
{
  std::vector<AccessPlan> const access_info = make_access_plans(input_columns, preload_columns);
  // The operator consumes the local output, so the key mapping is the local-output positions
  // 0..num_keys-1, not the original scan columns.
  std::vector<KeyColumn> const key_columns =
    remap_keys_to_local_output(key_columns_from_expressions(keys));
  AggregateLayout const layout = build_aggregate_layout(aggregates);

  GlobalGroupbyBitcode result;
  result.hasher_source     = emit_symbol_module("row_hash", [&](llvm::Module& module) {
    emit_groupby_row_hash(module, key_columns, access_info);
  });
  result.comparator_source = emit_symbol_module("row_equal", [&](llvm::Module& module) {
    emit_groupby_row_equal(module, key_columns, access_info);
  });
  result.init_source       = emit_symbol_module(
    "aggregate_init", [&](llvm::Module& module) { emit_groupby_aggregate_init(module, layout); });
  result.update_source  = emit_symbol_module("aggregate_update", [&](llvm::Module& module) {
    emit_groupby_aggregate_update_global(
      module, layout, static_cast<SizeType>(key_columns.size()), access_info);
  });
  result.extract_source = emit_symbol_module("aggregate_extract", [&](llvm::Module& module) {
    emit_groupby_global_extract(module, key_columns, layout, access_info);
  });
  result.state_size     = layout.state_size_bytes;
  result.final_column_types.reserve(layout.outputs.size());
  for (AggregateOutput const& output : layout.outputs) {
    result.final_column_types.push_back(output.output_type);
  }
  fill_key_metadata(key_columns, result.key_input_column_indices, result.key_column_types);
  return result;
}

}  // namespace dbcompiler
