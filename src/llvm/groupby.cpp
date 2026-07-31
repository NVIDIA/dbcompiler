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
#include "hash.hpp"
#include "module.hpp"
#include "row_comparator.hpp"
#include "types.hpp"

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/llvm/column_access.hpp>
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

// Returns a copy of `access_plans` with the preload routing cleared, for fragments that read rows
// from global memory only (stored representatives and extract inputs are never staged).
std::vector<AccessPlan> strip_preload(std::vector<AccessPlan> access_plans)
{
  for (AccessPlan& plan : access_plans) {
    plan.row_slot.preloaded = false;
  }
  return access_plans;
}

// Emits `void aggregate_update(ptr state, ptr cols, ptr shared_base, i32 local_idx,
// i32 global_idx)`, folding one input row into the partial aggregate state.
//
// Local updates and `fold_rows` global updates pass the original aggregate layout.
// `merge_partials` global updates pass a layout rewritten to read partial columns, allowing all
// three paths to share this loop.
void emit_groupby_aggregate_update(llvm::Module& module,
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

  DualIndexAccess const access{cols, shared_base, local_idx, global_idx, access_info};
  for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
    PartialAccumulator const& partial = layout.partials[idx];
    auto* slot                        = aggregate_partial_slot_ptr(builder, state, idx);
    switch (partial.kind) {
      case PartialAccumulator::Kind::count:
        DBCOMPILER_EXPECTS(partial.input == nullptr, "COUNT partial must not have input");
        aggregate_atomic_add_i64(builder, context, slot, one);
        continue;
      case PartialAccumulator::Kind::sum:
        aggregate_atomic_add_i64(
          builder, context, slot, emit_sum_partial_value(builder, access, partial, i64_ty));
        continue;
      case PartialAccumulator::Kind::min:
        throw NotImplementedError{"groupby MIN partial is not implemented"};
      case PartialAccumulator::Kind::max:
        throw NotImplementedError{"groupby MAX partial is not implemented"};
    }
  }
  builder.CreateRetVoid();
}

// Rewrites a layout so that folding a row merges partial results from local groupby, used by the
// global groupby phase.
//
// A local phase writes partial `slot` to column `num_key_columns + slot` of its output, so each
// accumulator keeps its combining operation but reads that column instead of the original input
// expression. A `count` becomes a `sum`, because merging adds the stored count rather than 1;
// `min`/`max` keep their kind, because merging a minimum is still a minimum.
//
// Only `partials` is meaningful in the `AggregateLayout` result: the returned layout drives
// `aggregate_update` alone, while the extract and the reported output types stay on the original
// layout.
AggregateLayout merge_partials_layout(AggregateLayout const& layout, SizeType num_key_columns)
{
  std::vector<DataType> const partial_types = partial_column_types(layout);
  AggregateLayout merged                    = layout;
  for (SizeType slot = 0; slot < static_cast<SizeType>(merged.partials.size()); ++slot) {
    PartialAccumulator& partial = merged.partials[slot];
    if (partial.kind == PartialAccumulator::Kind::count) {
      partial.kind = PartialAccumulator::Kind::sum;
    }
    partial.input =
      std::make_shared<ColumnRefExpression>(num_key_columns + slot, partial_types[slot]);
  }
  return merged;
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
      ColumnRefExpression const key_column{key.column_idx, key.type};
      auto* lhs_word = lhs_access.emit_column_data(builder, key_column);
      auto* rhs_word = rhs_access.emit_column_data(builder, key_column);
      // The layouts share one schema and slot assignment even when rhs_cols belongs to another
      // chunk. Each access therefore resolves the same key plan against its own ColumnLayout.
      auto* lhs_varlen_slot_ptr = lhs_access.emit_column_varlen_slot_ptr(builder, key_column);
      auto* rhs_varlen_slot_ptr = rhs_access.emit_column_varlen_slot_ptr(builder, key_column);
      key_equal = builder.CreateCall(equal_helper,
                                     {lhs_word, lhs_varlen_slot_ptr, rhs_word, rhs_varlen_slot_ptr},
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
      ColumnRefExpression const key_column{key.column_idx, key.type};
      auto* string_word     = access.emit_column_data(builder, key_column);
      auto* varlen_slot_ptr = access.emit_column_varlen_slot_ptr(builder, key_column);
      hash = builder.CreateCall(hash_helper, {string_word, varlen_slot_ptr, hash}, "str_key_hash");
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
      builder.CreateLoad(i64_ty, aggregate_partial_slot_ptr(builder, state, slot), "partial");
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
    auto* value = emit_aggregate_output_value(builder, state, i64_ty, layout.outputs[out]);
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

LocalOutputInterface describe_local_output(std::vector<DataType> const& key_column_types,
                                           std::vector<DataType> const& partial_column_types)
{
  LocalOutputInterface result;
  result.columns.reserve(key_column_types.size() + partial_column_types.size());
  result.keys.reserve(key_column_types.size());
  // The local extract writes the keys first, so key `position` is both the column it occupies in
  // the output table and the index it must reference.
  for (SizeType position = 0; position < static_cast<SizeType>(key_column_types.size());
       ++position) {
    result.columns.push_back(ColumnDescriptor{key_column_types[position]});
    result.keys.push_back(
      std::make_shared<ColumnRefExpression>(position, key_column_types[position]));
  }
  for (DataType const partial_type : partial_column_types) {
    result.columns.push_back(ColumnDescriptor{partial_type});
  }
  return result;
}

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
    "aggregate_init", [&](llvm::Module& module) { emit_aggregate_init(module, layout); });
  result.update_source  = emit_symbol_module("aggregate_update", [&](llvm::Module& module) {
    emit_groupby_aggregate_update(module, layout, aggregate_access_info);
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
                                         std::vector<SizeType> const& preload_columns,
                                         GlobalGroupbyInputMode input_mode)
{
  std::vector<AccessPlan> const access_info = make_access_plans(input_columns, preload_columns);
  std::vector<KeyColumn> const key_columns  = key_columns_from_expressions(keys);
  AggregateLayout const layout              = build_aggregate_layout(aggregates);
  // Merging partial results and folding input rows use the same update loop. They differ in the
  // value and combining operation represented by each partial, so adapt the layout for merging.
  AggregateLayout const update_layout =
    input_mode == GlobalGroupbyInputMode::merge_partials
      ? merge_partials_layout(layout, static_cast<SizeType>(key_columns.size()))
      : layout;

  GlobalGroupbyBitcode result;
  result.hasher_source     = emit_symbol_module("row_hash", [&](llvm::Module& module) {
    emit_groupby_row_hash(module, key_columns, access_info);
  });
  result.comparator_source = emit_symbol_module("row_equal", [&](llvm::Module& module) {
    emit_groupby_row_equal(module, key_columns, access_info);
  });
  result.init_source       = emit_symbol_module(
    "aggregate_init", [&](llvm::Module& module) { emit_aggregate_init(module, layout); });
  result.update_source  = emit_symbol_module("aggregate_update", [&](llvm::Module& module) {
    emit_groupby_aggregate_update(module, update_layout, access_info);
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
