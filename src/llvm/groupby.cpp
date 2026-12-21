/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aggregate_common.hpp"
#include "filter_internal.hpp"
#include "hash.hpp"
#include "module.hpp"
#include "row_comparator.hpp"
#include "short_circuit.hpp"
#include "types.hpp"

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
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
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// ===== Groupby aggregate emission (shared-partial state) =====

// Returns a copy of `access_plans` with the preload routing cleared, for fragments that read rows
// from global memory only (stored representatives and extract inputs are never staged).
std::vector<std::optional<AccessPlan>> strip_preload(
  std::vector<std::optional<AccessPlan>> access_plans)
{
  for (std::optional<AccessPlan>& plan : access_plans) {
    if (plan.has_value()) { plan->row_slot.preloaded = false; }
  }
  return access_plans;
}

// Emits `void aggregate_update(ptr state, ptr cols, ptr shared_base, i32 local_idx,
// i32 global_idx)`, folding one input row into the partial aggregate state. With
// `rle_run_ends_slot`, `global_idx` is a run index and the emitted function instead folds every
// logical row in that run.
void emit_groupby_aggregate_update(llvm::Module& module,
                                   AggregateLayout const& layout,
                                   std::vector<std::optional<AccessPlan>> const& access_info,
                                   std::optional<unsigned int> rle_run_ends_slot = std::nullopt,
                                   bool private_run_state                        = false)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);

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
  // A key-only groupby needs only the run value. Never walk the logical rows of an RLE run.
  if (layout.partials.empty()) {
    builder.CreateRetVoid();
    return;
  }
  if (!rle_run_ends_slot.has_value()) {
    DualIndexAccess const access{cols, shared_base, local_idx, global_idx, access_info};
    emit_aggregate_update(
      builder,
      access,
      layout,
      [&](SizeType partial_idx) {
        return aggregate_partial_ptr(builder, state, layout.partials[partial_idx]);
      },
      /*atomic=*/true);
    builder.CreateRetVoid();
    return;
  }

  llvm::BasicBlock* loop      = llvm::BasicBlock::Create(context, "run_rows", func);
  llvm::BasicBlock* done      = llvm::BasicBlock::Create(context, "done", func);
  llvm::StructType* layout_ty = column_layout_struct_type(context);
  llvm::Value* zero           = llvm::ConstantInt::get(i32_ty, 0);
  llvm::Value* run_ends_slot  = llvm::ConstantInt::get(i32_ty, *rle_run_ends_slot);
  llvm::Value* run_ends_slot_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols, {zero, zero, run_ends_slot}, "run_ends_slot_ptr");
  llvm::Value* run_ends = builder.CreateLoad(ptr_ty, run_ends_slot_ptr, "run_ends");
  llvm::Value* run_begin_ptr =
    builder.CreateInBoundsGEP(i32_ty, run_ends, global_idx, "run_begin_ptr");
  llvm::Value* run_begin = builder.CreateLoad(i32_ty, run_begin_ptr, "run_begin");
  llvm::Value* next_run_idx =
    builder.CreateAdd(global_idx, llvm::ConstantInt::get(i32_ty, 1), "next_run_idx");
  llvm::Value* run_end_ptr =
    builder.CreateInBoundsGEP(i32_ty, run_ends, next_run_idx, "run_end_ptr");
  llvm::Value* run_end = builder.CreateLoad(i32_ty, run_end_ptr, "run_end");
  // The run folds into private values first, one for every partial.
  std::vector<llvm::AllocaInst*> run_partials;
  run_partials.reserve(layout.partials.size());
  for (PartialAccumulator const& partial : layout.partials) {
    llvm::Value* initial_value = aggregate_initial_value(builder, partial);
    llvm::AllocaInst* run_partial =
      builder.CreateAlloca(initial_value->getType(), nullptr, "run_partial");
    aggregate_store_partial(builder, partial, run_partial, initial_value);
    run_partials.push_back(run_partial);
  }
  builder.CreateBr(loop);

  builder.SetInsertPoint(loop);
  llvm::PHINode* row_idx = builder.CreatePHI(i32_ty, 2, "row_idx");
  row_idx->addIncoming(run_begin, entry);
  llvm::Value* has_row   = builder.CreateICmpULT(row_idx, run_end, "has_row");
  llvm::BasicBlock* body = llvm::BasicBlock::Create(context, "run_row", func);
  builder.CreateCondBr(has_row, body, done);

  builder.SetInsertPoint(body);
  DualIndexAccess access{cols, shared_base, row_idx, row_idx, access_info};
  emit_aggregate_update(
    builder,
    access,
    layout,
    [&](SizeType partial_idx) { return run_partials[partial_idx]; },
    /*atomic=*/false);
  llvm::Value* next_row_idx =
    builder.CreateAdd(row_idx, llvm::ConstantInt::get(i32_ty, 1), "next_row_idx");
  row_idx->addIncoming(next_row_idx, builder.GetInsertBlock());
  builder.CreateBr(loop);

  builder.SetInsertPoint(done);
  for (SizeType partial_idx = 0; partial_idx < static_cast<SizeType>(layout.partials.size());
       ++partial_idx) {
    PartialAccumulator const& partial = layout.partials[partial_idx];
    llvm::Value* run_value = aggregate_load_partial(builder, partial, run_partials[partial_idx]);
    llvm::Value* state_partial = aggregate_partial_ptr(builder, state, partial);
    if (private_run_state) {
      aggregate_store_partial(builder, partial, state_partial, run_value);
    } else {
      aggregate_fold_partial(builder, partial, state_partial, run_value, /*atomic=*/true);
    }
  }
  builder.CreateRetVoid();
}

// Rewrites a layout so that folding a row merges partial results from local groupby, used by the
// global groupby phase.
//
// A local phase writes its partials to the columns that follow the keys of its output, one column
// per partial in the order of `layout.partials`. Each accumulator keeps its combining operation
// but reads its column instead of the original input expression. A `count` becomes a `sum`,
// because merging adds the stored count rather than 1; `min`/`max` keep their kind, because
// merging a minimum is still a minimum.
//
// Only `partials` is meaningful in the `AggregateLayout` result: the returned layout drives
// `aggregate_update` alone, while the extract and the reported output types stay on the original
// layout.
AggregateLayout merge_partials_layout(AggregateLayout const& layout, SizeType num_key_columns)
{
  std::vector<DataType> const partial_types = partial_column_types(layout);
  AggregateLayout merged                    = layout;
  for (SizeType partial_idx = 0; partial_idx < static_cast<SizeType>(merged.partials.size());
       ++partial_idx) {
    PartialAccumulator& partial = merged.partials[partial_idx];
    if (partial.kind == PartialAccumulator::Kind::count) {
      partial.kind = PartialAccumulator::Kind::sum;
    }
    partial.input = std::make_shared<ColumnRefExpression>(num_key_columns + partial_idx,
                                                          partial_types[partial_idx]);
  }
  return merged;
}

// ===== Groupby key emission (row_equal / row_hash) =====

// A grouping expression, its output type, and the source column needed for runtime STRING
// ownership handling. Derived fixed-width keys need no source-column mapping.
struct GroupbyKey {
  std::shared_ptr<Expression const> expression;
  DataType type;
  SizeType input_column_idx;
};

// Validates grouping keys and records the backing input column when one exists. STRING expression
// evaluation needs both a StringView word and its varlen slot, and the runtime later needs that
// same input column to make extracted strings self-contained, so derived STRING keys remain
// unsupported. Numeric and DATE keys are evaluated directly by ExpressionCompiler.
std::vector<GroupbyKey> groupby_keys_from_expressions(
  std::vector<std::shared_ptr<Expression const>> const& keys)
{
  DBCOMPILER_EXPECTS(!keys.empty(), "groupby requires at least one key");
  validate_groupby_key_references(keys);
  std::vector<GroupbyKey> result;
  result.reserve(keys.size());
  for (std::shared_ptr<Expression const> const& key : keys) {
    DBCOMPILER_EXPECTS(key != nullptr, "groupby key expression must not be null");
    DataType const type = key->type();
    DBCOMPILER_EXPECTS(!type.nullable(),
                       "nullable groupby key is not supported (its NULL sentinel would collide "
                       "with valid key values)",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(type.type_id() == DataType::INT32 || type.type_id() == DataType::INT64 ||
                         type.type_id() == DataType::DATE ||
                         type.type_id() == DataType::DECIMAL64 ||
                         type.type_id() == DataType::STRING,
                       "groupby key expression type is not supported",
                       NotImplementedError);

    ColumnRefExpression const* column = dynamic_cast<ColumnRefExpression const*>(key.get());
    if (type.type_id() == DataType::STRING) {
      DBCOMPILER_EXPECTS(
        column != nullptr, "derived STRING groupby keys are not supported", NotImplementedError);
    }
    result.push_back(
      GroupbyKey{key, type, column == nullptr ? no_key_input_column : column->column_idx()});
  }
  return result;
}

// Emits `uint32_t row_equal(ptr lhs_cols, ptr shared_base, i32 lhs_local_idx, i32 lhs_global_idx,
// ptr rhs_cols, i32 rhs_global_idx)`. The lhs is the incoming row, read through the dual-index
// access. The rhs is the stored representative, which is never preloaded, so it is read global-only
// from its own ColumnLayout at rhs_global_idx.
void emit_groupby_row_equal(llvm::Module& module,
                            std::vector<GroupbyKey> const& keys,
                            std::vector<std::optional<AccessPlan>> const& access_info)
{
  auto& context = module.getContext();
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(
    i32_ty, {ptr_ty, ptr_ty, i32_ty, i32_ty, ptr_ty, i32_ty}, /*isVarArg=*/false);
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

  // The no_match_block is needed only for multi-key short-circuiting. If an early key mismatches,
  // control jumps there and returns 0; otherwise evaluation continues to the next key. For the
  // final key—including the only key—emit_short_circuit_and_terms() returns its Boolean value
  // directly.
  llvm::BasicBlock* no_match_block =
    keys.size() > 1 ? llvm::BasicBlock::Create(context, "groupby_no_match", func) : nullptr;
  llvm::Function* equal_helper = nullptr;
  llvm::Value* keys_equal      = emit_short_circuit_and_terms(
    builder,
    keys.size(),
    no_match_block,
    "groupby_next_key",
    [&](std::size_t key_idx) -> llvm::Value* {
      GroupbyKey const& key = keys[key_idx];
      if (key.type.type_id() == DataType::STRING) {
        if (equal_helper == nullptr) { equal_helper = emit_string_column_equal(module); }
        ColumnRefExpression const key_column{key.input_column_idx, key.type};
        llvm::Value* lhs_word = lhs_access.emit_column_data(builder, key_column);
        llvm::Value* rhs_word = rhs_access.emit_column_data(builder, key_column);
        // The layouts share one schema and slot assignment even when rhs_cols belongs to another
        // chunk. Each access therefore resolves the same key plan against its own ColumnLayout.
        llvm::Value* lhs_varlen_slot_ptr =
          lhs_access.emit_column_varlen_slot_ptr(builder, key_column);
        llvm::Value* rhs_varlen_slot_ptr =
          rhs_access.emit_column_varlen_slot_ptr(builder, key_column);
        return builder.CreateCall(equal_helper,
                                  {lhs_word, lhs_varlen_slot_ptr, rhs_word, rhs_varlen_slot_ptr},
                                  "str_key_equal");
      }

      ExpressionCompiler lhs_compiler{builder, lhs_access};
      ExpressionCompiler rhs_compiler{builder, rhs_access};
      llvm::Value* lhs_value = lhs_compiler.compile(*key.expression);
      llvm::Value* rhs_value = rhs_compiler.compile(*key.expression);
      return builder.CreateICmpEQ(lhs_value, rhs_value, "key_equal");
    });
  builder.CreateRet(builder.CreateZExt(keys_equal, i32_ty, "comparison_result"));

  if (no_match_block != nullptr) {
    builder.SetInsertPoint(no_match_block);
    builder.CreateRet(llvm::ConstantInt::get(i32_ty, 0));
  }
}

// Emits `uint32_t row_hash(ptr cols, ptr shared_base, i32 local_idx, i32 global_idx)` over the
// incoming row.
void emit_groupby_row_hash(llvm::Module& module,
                           std::vector<GroupbyKey> const& keys,
                           std::vector<std::optional<AccessPlan>> const& access_info,
                           AggregationNode::HashFunction hash_function)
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
  if (hash_function == AggregationNode::HashFunction::identity) {
    DBCOMPILER_EXPECTS(keys.size() == 1 && keys.front().type.is_fixed_width(),
                       "identity groupby hashing requires exactly one fixed-width key",
                       NotImplementedError);
    ExpressionCompiler compiler{builder, access};
    llvm::Value* value = compiler.compile(*keys.front().expression);
    DBCOMPILER_EXPECTS(value->getType()->isIntegerTy(32) || value->getType()->isIntegerTy(64),
                       "identity groupby hashing requires a 32-bit or 64-bit integer key",
                       NotImplementedError);
    builder.CreateRet(builder.CreateZExtOrTrunc(value, i32_ty, "identity_hash"));
    return;
  }

  llvm::Function* hash_helper = nullptr;
  llvm::Value* hash           = llvm::ConstantInt::get(i32_ty, 0);
  for (GroupbyKey const& key : keys) {
    if (key.type.type_id() == DataType::STRING) {
      if (hash_helper == nullptr) { hash_helper = emit_string_key_hash_helper(module); }
      ColumnRefExpression const key_column{key.input_column_idx, key.type};
      auto* string_word     = access.emit_column_data(builder, key_column);
      auto* varlen_slot_ptr = access.emit_column_varlen_slot_ptr(builder, key_column);
      hash = builder.CreateCall(hash_helper, {string_word, varlen_slot_ptr, hash}, "str_key_hash");
    } else {
      ExpressionCompiler compiler{builder, access};
      llvm::Value* value = compiler.compile(*key.expression);
      hash               = emit_xxhash32_value(builder, context, value, hash);
    }
  }
  builder.CreateRet(hash);
}

uint32_t packed_key_width(DataType type)
{
  switch (type.type_id()) {
    case DataType::INT32:
    case DataType::DATE: return 32;
    case DataType::INT64:
    case DataType::DECIMAL64: return 64;
    case DataType::STRING: return 0;
    default: return 0;
  }
}

bool can_pack_groupby_keys(std::vector<GroupbyKey> const& keys)
{
  // TODO: Bit-pack narrower key domains to use the 64-bit slot more effectively.
  uint32_t total_width = 0;
  for (GroupbyKey const& key : keys) {
    uint32_t const key_width = packed_key_width(key.type);
    if (key_width == 0 || total_width + key_width > 64) { return false; }
    total_width += key_width;
  }
  return true;
}

// Emits `uint64_t row_pack(ptr cols, ptr shared_base, i32 local_idx, i32 global_idx)`.
void emit_groupby_row_pack(llvm::Module& module,
                           std::vector<GroupbyKey> const& keys,
                           std::vector<std::optional<AccessPlan>> const& access_info)
{
  auto& context = module.getContext();
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty =
    llvm::FunctionType::get(i64_ty, {ptr_ty, ptr_ty, i32_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "row_pack", &module);
  auto args_it      = func->arg_begin();
  auto* cols        = &*args_it++;
  auto* shared_base = &*args_it++;
  auto* local_idx   = &*args_it++;
  auto* global_idx  = &*args_it++;

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  DualIndexAccess access{cols, shared_base, local_idx, global_idx, access_info};
  llvm::Value* packed_key = llvm::ConstantInt::get(i64_ty, 0);
  uint32_t bit_offset     = 0;
  for (GroupbyKey const& key : keys) {
    ExpressionCompiler compiler{builder, access};
    llvm::Value* value = compiler.compile(*key.expression);
    if (value->getType() != i64_ty) { value = builder.CreateZExt(value, i64_ty, "key_bits"); }
    if (bit_offset != 0) {
      value = builder.CreateShl(value, llvm::ConstantInt::get(i64_ty, bit_offset), "key_shift");
    }
    packed_key = builder.CreateOr(packed_key, value, "packed_key");
    bit_offset += packed_key_width(key.type);
  }
  builder.CreateRet(packed_key);
}

// ===== Groupby extract (materialize one output row per group) =====

// The output table's slot assignment. Extract writes one row of `keys ++ values`: each key keeps
// the type it had on the input, and each value uses its declared partial or final output type.
SlotMap make_output_slot_map(std::vector<GroupbyKey> const& keys,
                             std::vector<DataType> const& value_types)
{
  std::vector<ColumnDescriptor> descriptors;
  descriptors.reserve(keys.size() + value_types.size());
  for (GroupbyKey const& key : keys) {
    descriptors.push_back(ColumnDescriptor{.type = key.type});
  }
  for (DataType const type : value_types) {
    descriptors.push_back(ColumnDescriptor{.type = type});
  }
  return make_slot_map(descriptors);
}

void emit_store_to_output_slot(llvm::IRBuilder<>& builder,
                               llvm::Value* output_cols,
                               llvm::Value* output_row,
                               unsigned int slot_idx,
                               llvm::Value* value,
                               llvm::Type* elem_ty);

// Emits `void row_unpack(i64 packed_key, ptr output_columns, i32 output_row_idx)`.
void emit_groupby_row_unpack(llvm::Module& module,
                             std::vector<GroupbyKey> const& keys,
                             AggregateLayout const& layout)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(void_ty, {i64_ty, ptr_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "row_unpack", &module);
  auto args_it         = func->arg_begin();
  auto* packed_key     = &*args_it++;
  auto* output_columns = &*args_it++;
  auto* output_row     = &*args_it++;

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  std::vector<DataType> output_types;
  output_types.reserve(layout.outputs.size());
  for (AggregateOutput const& output : layout.outputs) {
    output_types.push_back(output.output_type);
  }
  SlotMap const output_slots = make_output_slot_map(keys, output_types);

  uint32_t bit_offset = 0;
  for (SizeType key_idx = 0; key_idx < static_cast<SizeType>(keys.size()); ++key_idx) {
    GroupbyKey const& key = keys[key_idx];
    llvm::Value* value    = packed_key;
    if (bit_offset != 0) {
      value = builder.CreateLShr(value, llvm::ConstantInt::get(i64_ty, bit_offset), "key_bits");
    }
    llvm::Type* const elem_type = fixed_width_llvm_type(context, key.type);
    if (elem_type != i64_ty) { value = builder.CreateTrunc(value, elem_type, "key_value"); }
    emit_store_to_output_slot(
      builder, output_columns, output_row, output_slots.columns[key_idx].data, value, elem_type);
    bit_offset += packed_key_width(key.type);
  }
  builder.CreateRetVoid();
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

// Writes the key columns of one output row. Each fixed-width key expression is evaluated against
// the representative input row. For a STRING key, `global_phase` selects whether to copy its
// StringView word verbatim (local groupby) or write a (chunk_idx | physical_row_idx<<16) reference
// (global groupby); runtime varlen handling resolves that reference through the backing-column
// mapping.
void emit_extract_key_columns(llvm::IRBuilder<>& builder,
                              llvm::LLVMContext& context,
                              std::vector<GroupbyKey> const& keys,
                              llvm::Value* input_cols,
                              llvm::Value* input_global_idx,
                              llvm::Value* output_columns,
                              llvm::Value* output_row,
                              llvm::Value* chunk_idx,
                              bool global_phase,
                              std::vector<std::optional<AccessPlan>> const& access_info,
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
    GroupbyKey const& key = keys[out_col];
    if (key.type.type_id() == DataType::STRING && global_phase) {
      ColumnRefExpression const key_column{key.input_column_idx, key.type};
      llvm::Value* key_physical_row_idx =
        input_access.emit_column_physical_row_index(builder, key_column);
      // ref = (chunk_idx | key_physical_row_idx << 16)
      llvm::Value* ref =
        builder.CreateOr(builder.CreateZExt(chunk_idx, i64_ty),
                         builder.CreateShl(builder.CreateZExt(key_physical_row_idx, i64_ty), 16),
                         "key_ref");
      emit_store_to_output_slot(
        builder, output_columns, output_row, output_slots.columns[out_col].data, ref, i64_ty);
      continue;
    }
    // A local STRING key is necessarily a bare column reference. Fixed-width keys may be derived,
    // so evaluate the original expression against the representative row.
    llvm::Type* elem_type = fixed_width_llvm_type(context, key.type);
    ExpressionCompiler compiler{builder, input_access};
    llvm::Value* value = compiler.compile(*key.expression);
    emit_store_to_output_slot(
      builder, output_columns, output_row, output_slots.columns[out_col].data, value, elem_type);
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
                                std::vector<GroupbyKey> const& keys,
                                AggregateLayout const& layout,
                                std::vector<std::optional<AccessPlan>> const& access_info)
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
  // Every partial has one column, which holds a 128-bit value as one DECIMAL128 element.
  for (SizeType partial_idx = 0; partial_idx < static_cast<SizeType>(layout.partials.size());
       ++partial_idx) {
    PartialAccumulator const& partial = layout.partials[partial_idx];
    llvm::Value* value =
      aggregate_load_partial(builder, partial, aggregate_partial_ptr(builder, state, partial));
    emit_store_to_output_slot(builder,
                              output_columns,
                              output_row,
                              output_slots.columns[num_keys + partial_idx].data,
                              value,
                              value->getType());
  }
  builder.CreateRetVoid();
}

// Global extract: writes the keys (string keys as (chunk, physical data row) references) followed
// by every output aggregate's final value -- SUM/COUNT read their partial slot directly, AVG is
// sum/count truncated toward zero (== floor for non-negative operands).
void emit_groupby_global_extract(llvm::Module& module,
                                 std::vector<GroupbyKey> const& keys,
                                 AggregateLayout const& layout,
                                 std::vector<std::optional<AccessPlan>> const& access_info,
                                 bool extract_keys)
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
  if (extract_keys) {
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
  }

  SizeType const num_keys = static_cast<SizeType>(keys.size());
  for (SizeType out = 0; out < static_cast<SizeType>(layout.outputs.size()); ++out) {
    auto* value = emit_aggregate_output_value(builder, state, layout, layout.outputs[out]);
    emit_store_to_output_slot(builder,
                              output_columns,
                              output_row,
                              output_slots.columns[num_keys + out].data,
                              value,
                              value->getType());
    if (layout.outputs[out].output_type.nullable()) {
      PartialAccumulator const& count_partial =
        layout.partials[layout.outputs[out].count_partial_idx];
      llvm::Value* count = aggregate_load_partial(
        builder, count_partial, aggregate_partial_ptr(builder, state, count_partial));
      emit_store_to_output_slot(
        builder,
        output_columns,
        output_row,
        output_slots.columns[num_keys + out].validity,
        builder.CreateZExt(builder.CreateICmpNE(count, builder.getInt64(0)), builder.getInt8Ty()),
        builder.getInt8Ty());
    }
  }
  builder.CreateRetVoid();
}

void emit_groupby_aggregate_run(llvm::Module& module,
                                std::vector<GroupbyKey> const& groupby_keys,
                                AggregateLayout const& layout,
                                std::vector<std::optional<AccessPlan>> const& access_info,
                                unsigned int run_ends_slot)
{
  emit_groupby_aggregate_update(module, layout, access_info, run_ends_slot, true);
  emit_groupby_row_pack(module, groupby_keys, access_info);
  emit_groupby_row_unpack(module, groupby_keys, layout);
  emit_groupby_global_extract(module, groupby_keys, layout, access_info, false);

  // Keep the state layout and all uses in one generated module. The precompiled kernel only
  // passes a run index, so it needs neither a fixed state limit nor runtime-sized storage.
  auto& context = module.getContext();
  llvm::IRBuilder<> builder{context};
  auto* ptr_type   = llvm::PointerType::get(context, 0);
  auto* row_type   = llvm::Type::getInt32Ty(context);
  auto* state_type = llvm::Type::getInt64Ty(context);
  auto* function_type =
    llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr_type, row_type, ptr_type}, false);
  auto* function = llvm::Function::Create(
    function_type, llvm::Function::ExternalLinkage, "aggregate_run", &module);
  llvm::Value* input_cols  = function->getArg(0);
  llvm::Value* run_idx     = function->getArg(1);
  llvm::Value* output_cols = function->getArg(2);
  input_cols->setName("input_cols");
  run_idx->setName("run_idx");
  output_cols->setName("output_cols");
  builder.SetInsertPoint(llvm::BasicBlock::Create(context, "entry", function));
  auto* state = builder.CreateAlloca(
    llvm::ArrayType::get(state_type, layout.state_size_bytes / sizeof(int64_t)),
    nullptr,
    "run_state");
  // A state that holds a 128-bit minimum or maximum must start on a 16-byte boundary.
  state->setAlignment(llvm::Align(layout.state_alignment));
  llvm::Value* no_preload = llvm::ConstantPointerNull::get(ptr_type);
  builder.CreateCall(module.getFunction("aggregate_update"),
                     {state, input_cols, no_preload, run_idx, run_idx});
  llvm::Value* packed_key =
    builder.CreateCall(module.getFunction("row_pack"), {input_cols, no_preload, run_idx, run_idx});
  builder.CreateCall(module.getFunction("row_unpack"), {packed_key, output_cols, run_idx});
  // Key output is already written. Extract reads only the private aggregate state.
  builder.CreateCall(module.getFunction("aggregate_extract"),
                     {no_preload,
                      llvm::ConstantInt::get(row_type, 0),
                      state,
                      output_cols,
                      run_idx,
                      llvm::ConstantInt::get(llvm::Type::getInt16Ty(context), 0)});
  builder.CreateRetVoid();
  for (char const* name : {"aggregate_update", "row_pack", "row_unpack", "aggregate_extract"}) {
    llvm::Function* helper = module.getFunction(name);
    helper->setLinkage(llvm::Function::InternalLinkage);
    helper->addFnAttr(llvm::Attribute::AlwaysInline);
  }
}

}  // namespace

namespace {

// Fills the key-column metadata (input column index and type for each output key) shared by both
// phases' bitcode structs.
void fill_key_metadata(std::vector<GroupbyKey> const& keys,
                       std::vector<SizeType>& key_input_column_indices,
                       std::vector<DataType>& key_column_types)
{
  key_input_column_indices.reserve(keys.size());
  key_column_types.reserve(keys.size());
  for (GroupbyKey const& key : keys) {
    key_input_column_indices.push_back(key.input_column_idx);
    key_column_types.push_back(key.type);
  }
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
                                       std::vector<SizeType> const& aggregate_preload_columns,
                                       AggregationNode::HashFunction hash_function)
{
  std::vector<std::optional<AccessPlan>> const mapping_access_info =
    make_access_plans(input_columns, mapping_preload_columns);
  std::vector<std::optional<AccessPlan>> const aggregate_access_info =
    make_access_plans(input_columns, aggregate_preload_columns);
  std::vector<GroupbyKey> const groupby_keys = groupby_keys_from_expressions(keys);
  AggregateLayout const layout               = build_aggregate_layout(aggregates);

  LocalGroupbyBitcode result;
  result.hasher_source =
    emit_symbol_module("row_hash", mapping_preload_columns, [&](llvm::Module& module) {
      emit_groupby_row_hash(module, groupby_keys, mapping_access_info, hash_function);
    });
  result.comparator_source =
    emit_symbol_module("row_equal", mapping_preload_columns, [&](llvm::Module& module) {
      emit_groupby_row_equal(module, groupby_keys, mapping_access_info);
    });
  result.init_source = emit_symbol_module(
    "aggregate_init", {}, [&](llvm::Module& module) { emit_aggregate_init(module, layout); });
  result.update_source =
    emit_symbol_module("aggregate_update", aggregate_preload_columns, [&](llvm::Module& module) {
      emit_groupby_aggregate_update(module, layout, aggregate_access_info);
    });
  result.extract_source = emit_symbol_module("aggregate_extract", {}, [&](llvm::Module& module) {
    emit_groupby_local_extract(module, groupby_keys, layout, mapping_access_info);
  });
  result.has_filter     = predicate != nullptr;
  if (result.has_filter) {
    result.filter_source =
      NvvmSource{emit_filter_bitcode_from_access_plans(*predicate, mapping_access_info),
                 "filter_predicate.bc",
                 mapping_preload_columns};
  }
  result.state_size           = layout.state_size_bytes;
  result.state_alignment      = layout.state_alignment;
  result.partial_column_types = partial_column_types(layout);
  fill_key_metadata(groupby_keys, result.key_input_column_indices, result.key_column_types);
  return result;
}

PackedGroupbyKeyBitcode emit_packed_groupby_keys(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& preload_columns,
  AggregationNode::HashFunction hash_function)
{
  std::vector<std::optional<AccessPlan>> const access_info =
    make_access_plans(input_columns, preload_columns);
  std::vector<GroupbyKey> const groupby_keys = groupby_keys_from_expressions(keys);
  DBCOMPILER_EXPECTS(can_pack_groupby_keys(groupby_keys),
                     "packed groupby keys must fit in 64 bits",
                     NotImplementedError);

  PackedGroupbyKeyBitcode result;
  result.hasher_source = emit_symbol_module("row_hash", preload_columns, [&](llvm::Module& module) {
    emit_groupby_row_hash(module, groupby_keys, access_info, hash_function);
  });
  result.row_pack_source =
    emit_symbol_module("row_pack", preload_columns, [&](llvm::Module& module) {
      emit_groupby_row_pack(module, groupby_keys, access_info);
    });
  result.key_column_types.reserve(groupby_keys.size());
  for (GroupbyKey const& key : groupby_keys) {
    result.key_column_types.push_back(key.type);
  }
  return result;
}

namespace {

GlobalGroupbyBitcode emit_groupby_fragments(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& preload_columns,
  GlobalGroupbyInputMode input_mode,
  std::optional<AggregationNode::HashFunction> hash_function)
{
  std::vector<GroupbyKey> const groupby_keys = groupby_keys_from_expressions(keys);
  bool const use_rle_groupby                 = input_mode == GlobalGroupbyInputMode::fold_rle_runs;
  // Without a hash function, emit only the fragments used by independent run aggregation.
  bool const private_run_state = !hash_function.has_value();
  std::optional<SizeType> const rle_key_column_idx =
    use_rle_groupby ? std::optional<SizeType>{groupby_keys.front().input_column_idx} : std::nullopt;
  std::vector<std::optional<AccessPlan>> access_info =
    make_access_plans(input_columns, use_rle_groupby ? std::vector<SizeType>{} : preload_columns);
  if (use_rle_groupby) {
    ColumnDescriptor const& key = input_columns[*rle_key_column_idx];
    RleSpec const& runs         = std::get<RleSpec>(key.value_spec->node());
    DBCOMPILER_EXPECTS(
      runs.run_ends->is_plain(), "RLE global groupby requires plain run ends", NotImplementedError);
    SlotMap const slots = make_slot_map(input_columns);
    unsigned int const run_values_slot =
      slots.columns[*rle_key_column_idx].data + rle_run_values_offset;
    access_info[*rle_key_column_idx] = AccessPlan{.route     = AccessRoute::direct,
                                                  .row_slot  = {.slot_idx  = run_values_slot,
                                                                .preloaded = false,
                                                                .codec = runs.run_values->kind()},
                                                  .data_slot = run_values_slot};
  }
  AggregateLayout const layout = build_aggregate_layout(aggregates);
  // Merging and folding are the same accumulate loop; they differ only in what each slot reads, so
  // the choice is made by rewriting the layout rather than by a second emitter.
  AggregateLayout const update_layout =
    input_mode == GlobalGroupbyInputMode::merge_partials
      ? merge_partials_layout(layout, static_cast<SizeType>(groupby_keys.size()))
      : layout;
  bool const use_packed_keys = can_pack_groupby_keys(groupby_keys);

  GlobalGroupbyBitcode result;
  result.uses_rle_runs = use_rle_groupby;
  if (private_run_state) {
    DBCOMPILER_EXPECTS(use_rle_groupby && use_packed_keys && groupby_keys.size() == 1,
                       "Run aggregation requires one packable RLE key",
                       NotImplementedError);
    result.has_row_pack = true;
    SlotMap const slots = make_slot_map(input_columns);
    unsigned int const run_ends_slot =
      slots.columns[groupby_keys.front().input_column_idx].data + rle_run_ends_offset;
    result.run_source = emit_symbol_module("aggregate_run", {}, [&](llvm::Module& module) {
      emit_groupby_aggregate_run(module, groupby_keys, layout, access_info, run_ends_slot);
    });
  } else {
    result.hasher_source =
      emit_symbol_module("row_hash", preload_columns, [&](llvm::Module& module) {
        emit_groupby_row_hash(module, groupby_keys, access_info, *hash_function);
      });
    result.comparator_source =
      emit_symbol_module("row_equal", preload_columns, [&](llvm::Module& module) {
        emit_groupby_row_equal(module, groupby_keys, access_info);
      });
    if (use_packed_keys) {
      result.row_pack_source =
        emit_symbol_module("row_pack", preload_columns, [&](llvm::Module& module) {
          emit_groupby_row_pack(module, groupby_keys, access_info);
        });
      result.row_unpack_source =
        emit_symbol_module("row_unpack", preload_columns, [&](llvm::Module& module) {
          emit_groupby_row_unpack(module, groupby_keys, layout);
        });
      result.has_row_pack = true;
    }
    if (layout.state_size_bytes != 0) {
      result.init_source = emit_symbol_module(
        "aggregate_init", {}, [&](llvm::Module& module) { emit_aggregate_init(module, layout); });
    }
    if (use_rle_groupby) {
      SlotMap const slots = make_slot_map(input_columns);
      unsigned int const run_ends_slot =
        slots.columns[*rle_key_column_idx].data + rle_run_ends_offset;
      result.update_source = emit_symbol_module("aggregate_update", {}, [&](llvm::Module& module) {
        emit_groupby_aggregate_update(
          module, update_layout, access_info, run_ends_slot, private_run_state);
      });
    } else {
      result.update_source =
        emit_symbol_module("aggregate_update", preload_columns, [&](llvm::Module& module) {
          emit_groupby_aggregate_update(module, update_layout, access_info);
        });
    }
    result.extract_source = emit_symbol_module("aggregate_extract", {}, [&](llvm::Module& module) {
      emit_groupby_global_extract(module, groupby_keys, layout, access_info, !use_packed_keys);
    });
  }
  result.state_size      = layout.state_size_bytes;
  result.state_alignment = layout.state_alignment;
  result.final_column_types.reserve(layout.outputs.size());
  for (AggregateOutput const& output : layout.outputs) {
    result.final_column_types.push_back(output.output_type);
  }
  fill_key_metadata(groupby_keys, result.key_input_column_indices, result.key_column_types);
  return result;
}

}  // namespace

GlobalGroupbyBitcode emit_global_groupby(std::vector<std::shared_ptr<Expression const>> const& keys,
                                         std::vector<AggregationNode::Aggregate> const& aggregates,
                                         std::vector<ColumnDescriptor> const& input_columns,
                                         std::vector<SizeType> const& preload_columns,
                                         GlobalGroupbyInputMode input_mode,
                                         AggregationNode::HashFunction hash_function)
{
  return emit_groupby_fragments(
    keys, aggregates, input_columns, preload_columns, input_mode, hash_function);
}

GlobalGroupbyBitcode emit_rle_run_aggregate(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  std::vector<ColumnDescriptor> const& input_columns)
{
  return emit_groupby_fragments(
    keys, aggregates, input_columns, {}, GlobalGroupbyInputMode::fold_rle_runs, std::nullopt);
}

}  // namespace dbcompiler
