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
#include "table.hpp"
#include "types.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/plan/aggregate.hpp>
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

// Emits the local-phase `void aggregate_update(ptr state, ptr columns, i32 row_idx)` that folds
// one raw input row into every partial: SUM partials evaluate their input expression and add it
// (sign-extending INT32 to the i64 accumulator), the COUNT partial adds one. The state-first
// parameter order is the groupby ABI, which differs from the reduce ABI above.
void emit_groupby_aggregate_update_local(llvm::Module& module, AggregateLayout const& layout)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty = llvm::FunctionType::get(void_ty, {ptr_ty, ptr_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_update", &module);
  auto args_it = func->arg_begin();
  auto* state  = &*args_it++;
  state->setName("state");
  auto* columns = &*args_it++;
  columns->setName("columns");
  auto* row_idx = &*args_it++;
  row_idx->setName("row_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  auto* one = llvm::ConstantInt::get(i64_ty, 1);

  for (SizeType idx = 0; idx < static_cast<SizeType>(layout.partials.size()); ++idx) {
    PartialAccumulator const& partial = layout.partials[idx];
    auto* slot                        = groupby_partial_slot_ptr(builder, state, i64_ty, idx);
    if (partial.kind == PartialAccumulator::Kind::count) {
      groupby_atomic_add_i64(builder, context, slot, one);
      continue;
    }
    SingleIndexAccess access{columns, row_idx};
    ExpressionCompiler compiler{builder, access};
    auto* value = compiler.compile(*partial.sum_input);
    llvm::Value* value_i64 =
      (partial.sum_input->type().type_id() == DataType::INT32)
        ? static_cast<llvm::Value*>(builder.CreateSExt(value, i64_ty, "value_i64"))
        : value;
    groupby_atomic_add_i64(builder, context, slot, value_i64);
  }
  builder.CreateRetVoid();
}

// Emits the global-phase `void aggregate_update(ptr state, ptr columns, i32 row_idx)` that merges
// one local partial-output row into the state. Uniform over partials: each partial slot reads its
// partial input column (at `num_key_columns + slot`, since the local output is keys ++ partials)
// and atomically adds it. SUM and COUNT partials are merged identically -- both are just i64
// partial columns to sum.
void emit_groupby_aggregate_update_global(llvm::Module& module,
                                          AggregateLayout const& layout,
                                          SizeType num_key_columns)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty = llvm::FunctionType::get(void_ty, {ptr_ty, ptr_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_update", &module);
  auto args_it = func->arg_begin();
  auto* state  = &*args_it++;
  state->setName("state");
  auto* columns = &*args_it++;
  columns->setName("columns");
  auto* row_idx = &*args_it++;
  row_idx->setName("row_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  for (SizeType slot = 0; slot < static_cast<SizeType>(layout.partials.size()); ++slot) {
    SizeType const input_column = num_key_columns + slot;
    auto* value =
      emit_load_fixed_width_column(builder, columns, row_idx, input_column, i64_ty, ptr_ty);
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

// Emits `bool row_equal(ptr lhs_columns, i32 lhs_row, ptr rhs_columns, i32 rhs_row)`: the rows are
// equal iff every key column compares equal. Fixed-width keys compare in-register; string keys
// defer to the string-equality helper. lhs and rhs use distinct column-pointer arrays so the
// comparator works across chunks (global groupby).
void emit_groupby_row_equal(llvm::Module& module, std::vector<KeyColumn> const& keys)
{
  auto& context = module.getContext();
  auto* i1_ty   = llvm::Type::getInt1Ty(context);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty =
    llvm::FunctionType::get(i1_ty, {ptr_ty, i32_ty, ptr_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "row_equal", &module);
  auto args_it      = func->arg_begin();
  auto* lhs_columns = &*args_it++;
  lhs_columns->setName("lhs_columns");
  auto* lhs_row_idx = &*args_it++;
  lhs_row_idx->setName("lhs_row_idx");
  auto* rhs_columns = &*args_it++;
  rhs_columns->setName("rhs_columns");
  auto* rhs_row_idx = &*args_it++;
  rhs_row_idx->setName("rhs_row_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  llvm::Function* equal_helper = nullptr;
  llvm::Value* result          = llvm::ConstantInt::getTrue(context);
  for (KeyColumn const& key : keys) {
    llvm::Value* key_equal = nullptr;
    if (key.type.type_id() == DataType::STRING) {
      if (equal_helper == nullptr) { equal_helper = emit_string_column_equal(module); }
      auto* col = llvm::ConstantInt::get(i32_ty, key.column_idx);
      key_equal = builder.CreateCall(equal_helper,
                                     {lhs_columns, col, lhs_row_idx, rhs_columns, col, rhs_row_idx},
                                     "str_key_equal");
    } else {
      auto* elem_ty   = fixed_width_llvm_type(context, key.type);
      auto* lhs_value = emit_load_fixed_width_column(
        builder, lhs_columns, lhs_row_idx, key.column_idx, elem_ty, ptr_ty);
      auto* rhs_value = emit_load_fixed_width_column(
        builder, rhs_columns, rhs_row_idx, key.column_idx, elem_ty, ptr_ty);
      key_equal = builder.CreateICmpEQ(lhs_value, rhs_value, "key_equal");
    }
    result = builder.CreateAnd(result, key_equal, "row_equal_acc");
  }
  builder.CreateRet(result);
}

// Emits `uint32_t row_hash(ptr columns, i32 row_idx)`: folds every key column through xxHash32,
// chaining with the running hash as the next seed (start seed 0). Fixed-width keys hash their
// value inline; string keys defer to the string-hash helper. The exact hash values need not match
// any other hasher -- correctness only requires that equal keys hash equally (a pure function of
// the key values) with good distribution; row_equal is the source of truth for group identity.
void emit_groupby_row_hash(llvm::Module& module, std::vector<KeyColumn> const& keys)
{
  auto& context = module.getContext();
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(i32_ty, {ptr_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "row_hash", &module);
  auto args_it  = func->arg_begin();
  auto* columns = &*args_it++;
  columns->setName("columns");
  auto* row_idx = &*args_it++;
  row_idx->setName("row_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  llvm::Function* hash_helper = nullptr;
  llvm::Value* hash           = llvm::ConstantInt::get(i32_ty, 0);
  for (KeyColumn const& key : keys) {
    if (key.type.type_id() == DataType::STRING) {
      if (hash_helper == nullptr) { hash_helper = emit_string_key_hash_helper(module); }
      auto* col = llvm::ConstantInt::get(i32_ty, key.column_idx);
      hash      = builder.CreateCall(hash_helper, {columns, col, row_idx, hash}, "str_key_hash");
    } else {
      auto* elem_ty = fixed_width_llvm_type(context, key.type);
      auto* value =
        emit_load_fixed_width_column(builder, columns, row_idx, key.column_idx, elem_ty, ptr_ty);
      hash = emit_xxhash32_value(builder, context, value, hash);
    }
  }
  builder.CreateRet(hash);
}

// ===== Groupby extract (materialize one output row per group) =====

// Stores `value` into the data slot (4c+0) of output column `out_col_idx` at `output_row`.
void emit_store_to_output_column(llvm::IRBuilder<>& builder,
                                 llvm::Value* output_columns,
                                 llvm::Value* output_row,
                                 SizeType out_col_idx,
                                 llvm::Value* value,
                                 llvm::Type* elem_ty,
                                 llvm::Type* ptr_ty)
{
  unsigned const data_slot = 4u * out_col_idx;
  auto* slot_ptr =
    builder.CreateConstInBoundsGEP1_32(ptr_ty, output_columns, data_slot, "out_col_slot");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "out_col_data");
  auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, data_ptr, output_row, "out_col_elem");
  builder.CreateStore(value, elem_ptr);
}

// Writes the key columns of one output row. Output column i (0..num_keys) receives key i, copied
// from the representative row's input column `keys[i].column_idx`. For STRING keys, `global_phase`
// selects whether to copy the StringView word verbatim (local; the operator later compacts the
// varlen bytes) or to write a (chunk_idx | row_idx<<16) reference (global; the gather kernel
// resolves it). Fixed-width keys are copied verbatim in both phases.
void emit_extract_key_prologue(llvm::IRBuilder<>& builder,
                               llvm::LLVMContext& context,
                               std::vector<KeyColumn> const& keys,
                               llvm::Value* input_columns,
                               llvm::Value* input_row,
                               llvm::Value* output_columns,
                               llvm::Value* output_row,
                               llvm::Value* chunk_idx,
                               bool global_phase,
                               llvm::Type* i64_ty,
                               llvm::Type* ptr_ty)
{
  for (SizeType out_col = 0; out_col < static_cast<SizeType>(keys.size()); ++out_col) {
    KeyColumn const& key = keys[out_col];
    if (key.type.type_id() == DataType::STRING && global_phase) {
      // Write a (chunk_idx | input_row << 16) reference; the gather kernel materializes the bytes.
      auto* ref = builder.CreateOr(builder.CreateZExt(chunk_idx, i64_ty),
                                   builder.CreateShl(builder.CreateZExt(input_row, i64_ty), 16),
                                   "key_ref");
      emit_store_to_output_column(
        builder, output_columns, output_row, out_col, ref, i64_ty, ptr_ty);
      continue;
    }
    // Otherwise copy the key value verbatim: the i64 StringView word for STRING keys, or the
    // fixed-width value for fixed-width keys.
    auto* elem_ty = fixed_width_llvm_type(context, key.type);
    auto* value   = emit_load_fixed_width_column(
      builder, input_columns, input_row, key.column_idx, elem_ty, ptr_ty);
    emit_store_to_output_column(
      builder, output_columns, output_row, out_col, value, elem_ty, ptr_ty);
  }
}

// Creates `void aggregate_extract(ptr input_columns, i32 input_row_idx, ptr state,
// ptr output_columns, i32 output_row_idx, i16 chunk_idx)` and positions a builder at its entry.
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
    "input_columns", "input_row_idx", "state", "output_columns", "output_row_idx", "chunk_idx"};
  unsigned idx = 0;
  for (auto& arg : func->args()) {
    arg.setName(names[idx++]);
  }
  builder.SetInsertPoint(llvm::BasicBlock::Create(context, "entry", func));
  return func;
}

// Local extract: writes the keys (copied from the representative row) followed by every partial
// slot, in layout order -- this is the partial output the global phase consumes.
void emit_groupby_local_extract(llvm::Module& module,
                                std::vector<KeyColumn> const& keys,
                                AggregateLayout const& layout)
{
  auto& context = module.getContext();
  auto* i64_ty  = llvm::Type::getInt64Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  llvm::IRBuilder<> builder{context};
  auto* func           = create_aggregate_extract(module, builder);
  auto args            = func->arg_begin();
  auto* input_columns  = &*args++;
  auto* input_row      = &*args++;
  auto* state          = &*args++;
  auto* output_columns = &*args++;
  auto* output_row     = &*args++;
  auto* chunk_idx      = &*args++;

  emit_extract_key_prologue(builder,
                            context,
                            keys,
                            input_columns,
                            input_row,
                            output_columns,
                            output_row,
                            chunk_idx,
                            /*global_phase=*/false,
                            i64_ty,
                            ptr_ty);

  SizeType const num_keys = static_cast<SizeType>(keys.size());
  for (SizeType slot = 0; slot < static_cast<SizeType>(layout.partials.size()); ++slot) {
    auto* value =
      builder.CreateLoad(i64_ty, groupby_partial_slot_ptr(builder, state, i64_ty, slot), "partial");
    emit_store_to_output_column(
      builder, output_columns, output_row, num_keys + slot, value, i64_ty, ptr_ty);
  }
  builder.CreateRetVoid();
}

// Global extract: writes the keys (string keys as (chunk,row) references) followed by every output
// aggregate's final value -- SUM/COUNT read their partial slot directly, AVG is sum/count truncated
// toward zero (== floor for non-negative operands).
void emit_groupby_global_extract(llvm::Module& module,
                                 std::vector<KeyColumn> const& keys,
                                 AggregateLayout const& layout)
{
  auto& context = module.getContext();
  auto* i64_ty  = llvm::Type::getInt64Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  llvm::IRBuilder<> builder{context};
  auto* func           = create_aggregate_extract(module, builder);
  auto args            = func->arg_begin();
  auto* input_columns  = &*args++;
  auto* input_row      = &*args++;
  auto* state          = &*args++;
  auto* output_columns = &*args++;
  auto* output_row     = &*args++;
  auto* chunk_idx      = &*args++;

  emit_extract_key_prologue(builder,
                            context,
                            keys,
                            input_columns,
                            input_row,
                            output_columns,
                            output_row,
                            chunk_idx,
                            /*global_phase=*/true,
                            i64_ty,
                            ptr_ty);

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
        value = load_slot(output.sum_partial_idx);
        break;
      case AggregationNode::AggregateFunction::COUNT:
        value = load_slot(output.count_partial_idx);
        break;
      case AggregationNode::AggregateFunction::AVG:
        // sum / count via sdiv: truncated toward zero (== floor for the non-negative Q1 case;
        // differs from mathematical floor for negative sums). count >= 1 for any materialized
        // group, so no divide-by-zero.
        value = builder.CreateSDiv(
          load_slot(output.sum_partial_idx), load_slot(output.count_partial_idx), "avg");
        break;
    }
    emit_store_to_output_column(
      builder, output_columns, output_row, num_keys + out, value, i64_ty, ptr_ty);
  }
  builder.CreateRetVoid();
}

}  // namespace

namespace {
std::unique_ptr<llvm::Module> emit_groupby_local_aggregate_module(
  std::vector<AggregationNode::Aggregate> const& aggregates, llvm::LLVMContext& context)
{
  AggregateLayout const layout = build_aggregate_layout(aggregates);
  auto module                  = create_nvvm_module("groupby_local_aggregate_module", context);
  emit_groupby_aggregate_init(*module, layout);
  emit_groupby_aggregate_update_local(*module, layout);
  return module;
}
}  // namespace

GroupbyLocalAggregateBitcode emit_groupby_local_aggregate(
  std::vector<AggregationNode::Aggregate> const& aggregates)
{
  // The LLVMContext + Module are scoped to this call; only the serialized bitcode survives. The
  // layout is rebuilt here (cheaply) to report the state size and partial column types alongside.
  llvm::LLVMContext context;
  auto const module            = emit_groupby_local_aggregate_module(aggregates, context);
  AggregateLayout const layout = build_aggregate_layout(aggregates);
  return GroupbyLocalAggregateBitcode{
    NvvmSource{serialize_to_bitcode(*module), "groupby_local_aggregate.bc"},
    layout.state_size_bytes,
    partial_column_types(layout)};
}

namespace {
std::unique_ptr<llvm::Module> emit_groupby_global_aggregate_module(
  std::vector<AggregationNode::Aggregate> const& aggregates,
  SizeType num_key_columns,
  llvm::LLVMContext& context)
{
  AggregateLayout const layout = build_aggregate_layout(aggregates);
  auto module                  = create_nvvm_module("groupby_global_aggregate_module", context);
  emit_groupby_aggregate_init(*module, layout);
  emit_groupby_aggregate_update_global(*module, layout, num_key_columns);
  return module;
}
}  // namespace

GroupbyGlobalAggregateBitcode emit_groupby_global_aggregate(
  std::vector<AggregationNode::Aggregate> const& aggregates, SizeType num_key_columns)
{
  // The LLVMContext + Module are scoped to this call; only the serialized bitcode survives. The
  // layout is rebuilt here (cheaply) to report the state size and partial column types alongside.
  llvm::LLVMContext context;
  auto const module = emit_groupby_global_aggregate_module(aggregates, num_key_columns, context);
  AggregateLayout const layout = build_aggregate_layout(aggregates);
  return GroupbyGlobalAggregateBitcode{
    NvvmSource{serialize_to_bitcode(*module), "groupby_global_aggregate.bc"},
    layout.state_size_bytes,
    partial_column_types(layout)};
}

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

std::unique_ptr<llvm::Module> emit_local_groupby_module(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  llvm::LLVMContext& context)
{
  std::vector<KeyColumn> const key_columns = key_columns_from_expressions(keys);
  AggregateLayout const layout             = build_aggregate_layout(aggregates);
  auto module                              = create_nvvm_module("groupby_local_module", context);
  emit_groupby_row_hash(*module, key_columns);
  emit_groupby_row_equal(*module, key_columns);
  emit_groupby_aggregate_init(*module, layout);
  emit_groupby_aggregate_update_local(*module, layout);
  emit_groupby_local_extract(*module, key_columns, layout);
  return module;
}

}  // namespace

GroupbyLocalBitcode emit_local_groupby(Expression const* predicate,
                                       std::vector<std::shared_ptr<Expression const>> const& keys,
                                       std::vector<AggregationNode::Aggregate> const& aggregates)
{
  llvm::LLVMContext context;
  auto const module                        = emit_local_groupby_module(keys, aggregates, context);
  std::vector<KeyColumn> const key_columns = key_columns_from_expressions(keys);
  AggregateLayout const layout             = build_aggregate_layout(aggregates);

  GroupbyLocalBitcode result;
  result.groupby_source = NvvmSource{serialize_to_bitcode(*module), "groupby_local.bc"};
  result.has_filter     = predicate != nullptr;
  if (result.has_filter) {
    result.filter_source = NvvmSource{emit_filter_bitcode(*predicate), "filter_predicate.bc"};
  }
  result.state_size           = layout.state_size_bytes;
  result.partial_column_types = partial_column_types(layout);
  fill_key_metadata(key_columns, result.key_input_column_indices, result.key_column_types);
  return result;
}

namespace {
std::unique_ptr<llvm::Module> emit_global_groupby_module(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  llvm::LLVMContext& context)
{
  // Global input is the local output (keys ++ partials), so keys live at positions 0..num_keys-1.
  std::vector<KeyColumn> const key_columns =
    remap_keys_to_local_output(key_columns_from_expressions(keys));
  AggregateLayout const layout = build_aggregate_layout(aggregates);
  auto module                  = create_nvvm_module("groupby_global_module", context);
  emit_groupby_row_hash(*module, key_columns);
  emit_groupby_row_equal(*module, key_columns);
  emit_groupby_aggregate_init(*module, layout);
  emit_groupby_aggregate_update_global(*module, layout, static_cast<SizeType>(key_columns.size()));
  emit_groupby_global_extract(*module, key_columns, layout);
  return module;
}

}  // namespace

GroupbyGlobalBitcode emit_global_groupby(std::vector<std::shared_ptr<Expression const>> const& keys,
                                         std::vector<AggregationNode::Aggregate> const& aggregates)
{
  llvm::LLVMContext context;
  auto const module = emit_global_groupby_module(keys, aggregates, context);
  // The operator consumes the local output, so the key mapping is the local-output positions
  // 0..num_keys-1, not the original scan columns.
  std::vector<KeyColumn> const key_columns =
    remap_keys_to_local_output(key_columns_from_expressions(keys));
  AggregateLayout const layout = build_aggregate_layout(aggregates);

  GroupbyGlobalBitcode result;
  result.groupby_source = NvvmSource{serialize_to_bitcode(*module), "groupby_global.bc"};
  result.state_size     = layout.state_size_bytes;
  result.final_column_types.reserve(layout.outputs.size());
  for (AggregateOutput const& output : layout.outputs) {
    result.final_column_types.push_back(output.output_type);
  }
  fill_key_metadata(key_columns, result.key_input_column_indices, result.key_column_types);
  return result;
}

}  // namespace dbcompiler
