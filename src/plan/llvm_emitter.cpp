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

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/aggregate_layout.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/expression_compiler.hpp>
#include <dbcompiler/plan/llvm_emitter.hpp>

#include <llvm/ADT/SmallVector.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/AtomicOrdering.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/TargetParser/Triple.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// libNVVM 4.0 (CUDA 13.x) accepts modules with the NVPTX64 target. The data layout below is
// the standard NVPTX64 layout shipped with LLVM's NVPTX backend; libNVVM auto-normalizes
// it on ingest.
constexpr char const* nvptx64_triple = "nvptx64-nvidia-cuda";
constexpr char const* nvptx64_data_layout =
  "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:"
  "16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64";

// NVVM IR is a dialect of LLVM IR; modules must declare which NVVM IR version they conform
// to via the `nvvmir.version` named metadata. libNVVM 4.0 from CUDA 13.x defaults missing
// metadata to legacy version 1.0 and rejects it as "incompatible with current version 2.0".
// The four-value form (major, minor, debug major, debug minor) is documented in the NVVM IR
// Specification.
constexpr int nvvm_ir_major_version    = 2;
constexpr int nvvm_ir_minor_version    = 0;
constexpr int nvvm_debug_major_version = 3;
constexpr int nvvm_debug_minor_version = 1;

void attach_nvvm_ir_version(llvm::Module& module, llvm::LLVMContext& context)
{
  auto* int32_ty   = llvm::Type::getInt32Ty(context);
  auto const as_md = [&](int value) {
    return llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(int32_ty, value));
  };
  auto* version_node = llvm::MDNode::get(context,
                                         {as_md(nvvm_ir_major_version),
                                          as_md(nvvm_ir_minor_version),
                                          as_md(nvvm_debug_major_version),
                                          as_md(nvvm_debug_minor_version)});
  module.getOrInsertNamedMetadata("nvvmir.version")->addOperand(version_node);
}

/// Creates a fresh module already configured for libNVVM ingestion (target triple, data
/// layout, NVVM IR version metadata). Used by both the filter and aggregate emit paths.
std::unique_ptr<llvm::Module> create_nvvm_module(char const* name, llvm::LLVMContext& context)
{
  auto module = std::make_unique<llvm::Module>(name, context);
  module->setTargetTriple(llvm::Triple{nvptx64_triple});
  module->setDataLayout(nvptx64_data_layout);
  attach_nvvm_ir_version(*module, context);
  return module;
}

/// Serializes a module's IR to LLVM bitcode bytes, ready to wrap as an NvvmSource.
std::vector<char> serialize_to_bitcode(llvm::Module const& module)
{
  llvm::SmallVector<char, 0> buffer;
  llvm::raw_svector_ostream stream{buffer};
  llvm::WriteBitcodeToFile(module, stream);
  return std::vector<char>{buffer.begin(), buffer.end()};
}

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

/// Emits `aggregate_update` for a single SUM slot whose IR storage is i64. Walks the
/// input expression with `ExpressionCompiler`; INT32 results are sign-extended to i64,
/// DECIMAL64 results (already i64 in IR) flow through unchanged. The atomicrmw then
/// adds the value with device-scope monotonic ordering.
void emit_sum_aggregate_update(llvm::Module& module, Expression const& input_expr)
{
  auto& context = module.getContext();
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);

  auto* func_ty = llvm::FunctionType::get(void_ty, {ptr_ty, i32_ty, ptr_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "aggregate_update", &module);

  auto args_it  = func->arg_begin();
  auto* columns = &*args_it++;
  columns->setName("columns");
  auto* row_idx = &*args_it++;
  row_idx->setName("row_idx");
  auto* aggregate = &*args_it++;
  aggregate->setName("aggregate");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  // Evaluate the input expression. The ExpressionCompiler returns an SSA value whose
  // LLVM type matches the AST type's storage: i32 for INT32, i64 for DECIMAL64. The
  // SUM accumulator is i64-wide in both cases, so INT32 needs a sign-extend; DECIMAL64
  // already matches and flows through unchanged (its scale is purely a DataType-level
  // concept and never appears in the IR).
  ExpressionCompiler compiler{builder, columns, row_idx};
  auto* value = compiler.compile(input_expr);
  llvm::Value* value_i64 =
    (input_expr.type().type_id() == DataType::INT32)
      ? static_cast<llvm::Value*>(builder.CreateSExt(value, i64_ty, "value_i64"))
      : value;

  // device-scope monotonic atomicrmw is sufficient for a single-slot commutative
  // reduction; the framework synchronizes the stream before extract reads the state.
  auto const device_scope = context.getOrInsertSyncScopeID("device");
  builder.CreateAtomicRMW(llvm::AtomicRMWInst::Add,
                          aggregate,
                          value_i64,
                          llvm::MaybeAlign(8),
                          llvm::AtomicOrdering::Monotonic,
                          device_scope);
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
    ExpressionCompiler compiler{builder, columns, row_idx};
    auto* value = compiler.compile(*partial.sum_input);
    llvm::Value* value_i64 =
      (partial.sum_input->type().type_id() == DataType::INT32)
        ? static_cast<llvm::Value*>(builder.CreateSExt(value, i64_ty, "value_i64"))
        : value;
    groupby_atomic_add_i64(builder, context, slot, value_i64);
  }
  builder.CreateRetVoid();
}

// Loads an i64 value from the data slot of input column `column_idx` at `row_idx`, following the
// project-wide 4-slot column layout (slot 4c+0 is the data pointer). Partials are always i64
// storage (DECIMAL64 is stored as i64), so the global merge reads them directly.
llvm::Value* emit_load_i64_column(llvm::IRBuilder<>& builder,
                                  llvm::Value* columns,
                                  llvm::Value* row_idx,
                                  SizeType column_idx,
                                  llvm::Type* ptr_ty,
                                  llvm::Type* i64_ty)
{
  unsigned const data_slot = 4u * column_idx;
  auto* slot_ptr = builder.CreateConstInBoundsGEP1_32(ptr_ty, columns, data_slot, "part_col_slot");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "part_col_data");
  auto* elem_ptr = builder.CreateInBoundsGEP(i64_ty, data_ptr, row_idx, "part_col_elem");
  return builder.CreateLoad(i64_ty, elem_ptr, "part_col_value");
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
    auto* value = emit_load_i64_column(builder, columns, row_idx, input_column, ptr_ty, i64_ty);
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
// bare ColumnRef keys; derived key expressions are rejected by the caller.
class KeyColumnProbe : public ExpressionVisitor {
 public:
  void visit(Literal const&) override {}
  void visit(ColumnRef const& node) override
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

// Resolves key expressions to (column, type) pairs. v1 requires each key to be a bare ColumnRef.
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

// LLVM storage type for a fixed-width key. STRING (and anything else) is rejected here; string
// keys are emitted by a separate path.
llvm::Type* fixed_width_key_type(llvm::LLVMContext& context, DataType type)
{
  switch (type.type_id()) {
    case DataType::INT32:
    case DataType::DATE: return llvm::Type::getInt32Ty(context);
    case DataType::INT64:
    case DataType::DECIMAL64: return llvm::Type::getInt64Ty(context);
    default:
      throw NotImplementedError{"groupby key of this type is not supported yet (fixed-width only)"};
  }
}

// Loads a fixed-width key value from the data slot (4c+0) of column `column_idx` at `row_idx`.
llvm::Value* emit_load_fixed_width_column(llvm::IRBuilder<>& builder,
                                          llvm::Value* columns,
                                          llvm::Value* row_idx,
                                          SizeType column_idx,
                                          llvm::Type* elem_ty,
                                          llvm::Type* ptr_ty)
{
  unsigned const data_slot = 4u * column_idx;
  auto* slot_ptr = builder.CreateConstInBoundsGEP1_32(ptr_ty, columns, data_slot, "key_col_slot");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "key_col_data");
  auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, data_ptr, row_idx, "key_col_elem");
  return builder.CreateLoad(elem_ty, elem_ptr, "key_col_value");
}

// String-key helpers are defined further below (the hash helper needs the xxHash emitters); declare
// them here so row_equal / row_hash can call them. Each is emitted at most once per module.
llvm::Function* emit_string_key_equal_helper(llvm::Module& module);
llvm::Function* emit_string_key_hash_helper(llvm::Module& module);

// Loads the 8-byte StringView word from the data slot (4c+0) of column `col` at `row`. `col` and
// `row` are runtime i32 values so one helper body can serve every string column.
llvm::Value* emit_load_string_word(llvm::IRBuilder<>& builder,
                                   llvm::Value* columns,
                                   llvm::Value* col,
                                   llvm::Value* row,
                                   llvm::Type* i64_ty,
                                   llvm::Type* i32_ty,
                                   llvm::Type* ptr_ty)
{
  auto* slot     = builder.CreateMul(col, llvm::ConstantInt::get(i32_ty, 4), "str_data_slot");
  auto* slot_ptr = builder.CreateInBoundsGEP(ptr_ty, columns, slot, "str_col_slot");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "str_col_data");
  auto* elem_ptr = builder.CreateInBoundsGEP(i64_ty, data_ptr, row, "str_word_ptr");
  return builder.CreateLoad(i64_ty, elem_ptr, "str_word");
}

// Loads the varlen byte-buffer pointer from the varlen slot (4c+1) of column `col`.
llvm::Value* emit_load_string_varlen(llvm::IRBuilder<>& builder,
                                     llvm::Value* columns,
                                     llvm::Value* col,
                                     llvm::Type* i32_ty,
                                     llvm::Type* ptr_ty)
{
  auto* slot     = builder.CreateAdd(builder.CreateMul(col, llvm::ConstantInt::get(i32_ty, 4)),
                                     llvm::ConstantInt::get(i32_ty, 1),
                                     "str_varlen_slot");
  auto* slot_ptr = builder.CreateInBoundsGEP(ptr_ty, columns, slot, "str_varlen_col_slot");
  return builder.CreateLoad(ptr_ty, slot_ptr, "str_varlen");
}

// Builds the i64 mask covering a short string's meaningful bits: the 2-byte length field plus
// `length` inline character bytes, i.e. the low (16 + 8*length) bits. At length 6 that is all 64
// bits, so the shift is guarded to avoid undefined behavior.
llvm::Value* emit_short_string_mask(llvm::IRBuilder<>& builder,
                                    llvm::LLVMContext& context,
                                    llvm::Value* length_i64)
{
  auto* i64_ty = llvm::Type::getInt64Ty(context);
  auto* bits   = builder.CreateAdd(builder.CreateMul(length_i64, llvm::ConstantInt::get(i64_ty, 8)),
                                   llvm::ConstantInt::get(i64_ty, 16),
                                   "mask_bits");
  auto* full   = builder.CreateICmpUGE(bits, llvm::ConstantInt::get(i64_ty, 64), "mask_full");
  auto* shamt =
    builder.CreateSelect(full, llvm::ConstantInt::get(i64_ty, 0), bits, "mask_shift_guarded");
  auto* ones = builder.CreateSub(builder.CreateShl(llvm::ConstantInt::get(i64_ty, 1), shamt),
                                 llvm::ConstantInt::get(i64_ty, 1),
                                 "mask_ones");
  return builder.CreateSelect(full, llvm::ConstantInt::getAllOnesValue(i64_ty), ones, "short_mask");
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
      if (equal_helper == nullptr) { equal_helper = emit_string_key_equal_helper(module); }
      auto* col = llvm::ConstantInt::get(i32_ty, key.column_idx);
      key_equal = builder.CreateCall(equal_helper,
                                     {lhs_columns, col, lhs_row_idx, rhs_columns, col, rhs_row_idx},
                                     "str_key_equal");
    } else {
      auto* elem_ty   = fixed_width_key_type(context, key.type);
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

// xxHash32 constants (same as include/dbcompiler/nvrtc/row_hasher.cuh). Emitted inline as IR.
// 32-bit unsigned wrap-around arithmetic maps directly onto LLVM i32 add/mul; the `>>` steps use
// logical shifts (LShr).
constexpr uint32_t xxhash32_prime2 = 0x85EBCA77u;
constexpr uint32_t xxhash32_prime3 = 0xC2B2AE3Du;
constexpr uint32_t xxhash32_prime4 = 0x27D4EB2Fu;
constexpr uint32_t xxhash32_prime5 = 0x165667B1u;

// Rotate-left by 17 on an i32: (v << 17) | (v >> 15).
llvm::Value* emit_xxhash32_rotl17(llvm::IRBuilder<>& builder, llvm::Value* value)
{
  auto* left  = builder.CreateShl(value, 17, "rotl_shl");
  auto* right = builder.CreateLShr(value, 15, "rotl_shr");
  return builder.CreateOr(left, right, "rotl");
}

// Final avalanche mix that improves bit distribution.
llvm::Value* emit_xxhash32_avalanche(llvm::IRBuilder<>& builder,
                                     llvm::LLVMContext& context,
                                     llvm::Value* hash)
{
  auto* i32_ty   = llvm::Type::getInt32Ty(context);
  auto const imm = [&](uint32_t value) { return llvm::ConstantInt::get(i32_ty, value); };
  hash           = builder.CreateXor(hash, builder.CreateLShr(hash, 15));
  hash           = builder.CreateMul(hash, imm(xxhash32_prime2));
  hash           = builder.CreateXor(hash, builder.CreateLShr(hash, 13));
  hash           = builder.CreateMul(hash, imm(xxhash32_prime3));
  hash           = builder.CreateXor(hash, builder.CreateLShr(hash, 16));
  return hash;
}

// xxHash32 of a 32-bit value with the given 32-bit seed.
llvm::Value* emit_xxhash32_u32(llvm::IRBuilder<>& builder,
                               llvm::LLVMContext& context,
                               llvm::Value* value,
                               llvm::Value* seed)
{
  auto* i32_ty   = llvm::Type::getInt32Ty(context);
  auto const imm = [&](uint32_t v) { return llvm::ConstantInt::get(i32_ty, v); };
  auto* acc      = builder.CreateAdd(builder.CreateAdd(seed, imm(xxhash32_prime5)), imm(4u));
  acc            = builder.CreateAdd(acc, builder.CreateMul(value, imm(xxhash32_prime3)));
  acc            = builder.CreateMul(emit_xxhash32_rotl17(builder, acc), imm(xxhash32_prime4));
  return emit_xxhash32_avalanche(builder, context, acc);
}

// xxHash32 of a 64-bit value (processed as two 32-bit halves, low then high) with a 32-bit seed.
llvm::Value* emit_xxhash32_u64(llvm::IRBuilder<>& builder,
                               llvm::LLVMContext& context,
                               llvm::Value* value,
                               llvm::Value* seed)
{
  auto* i32_ty   = llvm::Type::getInt32Ty(context);
  auto const imm = [&](uint32_t v) { return llvm::ConstantInt::get(i32_ty, v); };
  auto* acc      = builder.CreateAdd(builder.CreateAdd(seed, imm(xxhash32_prime5)), imm(8u));
  auto* low      = builder.CreateTrunc(value, i32_ty, "value_lo");
  auto* high     = builder.CreateTrunc(builder.CreateLShr(value, 32), i32_ty, "value_hi");
  acc            = builder.CreateAdd(acc, builder.CreateMul(low, imm(xxhash32_prime3)));
  acc            = builder.CreateMul(emit_xxhash32_rotl17(builder, acc), imm(xxhash32_prime4));
  acc            = builder.CreateAdd(acc, builder.CreateMul(high, imm(xxhash32_prime3)));
  acc            = builder.CreateMul(emit_xxhash32_rotl17(builder, acc), imm(xxhash32_prime4));
  return emit_xxhash32_avalanche(builder, context, acc);
}

// Defines (once) the internal `bool dbc_string_key_equal(lhs_columns, lhs_col, lhs_row,
// rhs_columns, rhs_col, rhs_row)`. Short strings (<=6 bytes) live entirely in the 8-byte StringView
// word, so equality is one masked-word compare. Long strings are 4-byte aligned and zero-padded in
// the varlen buffer, so they compare in ceil(len/4) 32-bit words.
llvm::Function* emit_string_key_equal_helper(llvm::Module& module)
{
  auto& context = module.getContext();
  if (auto* existing = module.getFunction("dbc_string_key_equal")) { return existing; }

  auto* i1_ty  = llvm::Type::getInt1Ty(context);
  auto* i8_ty  = llvm::Type::getInt8Ty(context);
  auto* i32_ty = llvm::Type::getInt32Ty(context);
  auto* i64_ty = llvm::Type::getInt64Ty(context);
  auto* ptr_ty = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty =
    llvm::FunctionType::get(i1_ty, {ptr_ty, i32_ty, i32_ty, ptr_ty, i32_ty, i32_ty}, false);
  auto* func = llvm::Function::Create(
    func_ty, llvm::Function::InternalLinkage, "dbc_string_key_equal", &module);
  auto it           = func->arg_begin();
  auto* lhs_columns = &*it++;
  lhs_columns->setName("lhs_columns");
  auto* lhs_col = &*it++;
  lhs_col->setName("lhs_col");
  auto* lhs_row = &*it++;
  lhs_row->setName("lhs_row");
  auto* rhs_columns = &*it++;
  rhs_columns->setName("rhs_columns");
  auto* rhs_col = &*it++;
  rhs_col->setName("rhs_col");
  auto* rhs_row = &*it++;
  rhs_row->setName("rhs_row");

  auto* entry    = llvm::BasicBlock::Create(context, "entry", func);
  auto* len_ok   = llvm::BasicBlock::Create(context, "len.ok", func);
  auto* short_bb = llvm::BasicBlock::Create(context, "short", func);
  auto* long_bb  = llvm::BasicBlock::Create(context, "long", func);
  auto* loop_hdr = llvm::BasicBlock::Create(context, "loop.header", func);
  auto* loop_bdy = llvm::BasicBlock::Create(context, "loop.body", func);
  auto* true_bb  = llvm::BasicBlock::Create(context, "ret.true", func);
  auto* false_bb = llvm::BasicBlock::Create(context, "ret.false", func);
  auto* merge    = llvm::BasicBlock::Create(context, "merge", func);

  llvm::IRBuilder<> builder{entry};
  auto* lhs_word =
    emit_load_string_word(builder, lhs_columns, lhs_col, lhs_row, i64_ty, i32_ty, ptr_ty);
  auto* rhs_word =
    emit_load_string_word(builder, rhs_columns, rhs_col, rhs_row, i64_ty, i32_ty, ptr_ty);
  auto* mask16  = llvm::ConstantInt::get(i64_ty, 0xFFFFu);
  auto* lhs_len = builder.CreateAnd(lhs_word, mask16, "lhs_len");
  auto* rhs_len = builder.CreateAnd(rhs_word, mask16, "rhs_len");
  builder.CreateCondBr(builder.CreateICmpEQ(lhs_len, rhs_len, "len_eq"), len_ok, false_bb);

  builder.SetInsertPoint(len_ok);
  auto* is_short = builder.CreateICmpULE(lhs_len, llvm::ConstantInt::get(i64_ty, 6), "is_short");
  builder.CreateCondBr(is_short, short_bb, long_bb);

  builder.SetInsertPoint(short_bb);
  auto* mask     = emit_short_string_mask(builder, context, lhs_len);
  auto* short_eq = builder.CreateICmpEQ(
    builder.CreateAnd(lhs_word, mask), builder.CreateAnd(rhs_word, mask), "short_eq");
  builder.CreateBr(merge);

  builder.SetInsertPoint(long_bb);
  auto* lhs_varlen = emit_load_string_varlen(builder, lhs_columns, lhs_col, i32_ty, ptr_ty);
  auto* rhs_varlen = emit_load_string_varlen(builder, rhs_columns, rhs_col, i32_ty, ptr_ty);
  auto* lhs_base =
    builder.CreateInBoundsGEP(i8_ty, lhs_varlen, builder.CreateLShr(lhs_word, 16), "lhs_base");
  auto* rhs_base =
    builder.CreateInBoundsGEP(i8_ty, rhs_varlen, builder.CreateLShr(rhs_word, 16), "rhs_base");
  auto* num_words = builder.CreateTrunc(
    builder.CreateLShr(builder.CreateAdd(lhs_len, llvm::ConstantInt::get(i64_ty, 3)), 2),
    i32_ty,
    "num_words");
  builder.CreateBr(loop_hdr);

  builder.SetInsertPoint(loop_hdr);
  auto* index = builder.CreatePHI(i32_ty, 2, "i");
  index->addIncoming(llvm::ConstantInt::get(i32_ty, 0), long_bb);
  builder.CreateCondBr(builder.CreateICmpULT(index, num_words, "loop_cond"), loop_bdy, true_bb);

  builder.SetInsertPoint(loop_bdy);
  auto* lhs_w =
    builder.CreateLoad(i32_ty, builder.CreateInBoundsGEP(i32_ty, lhs_base, index), "lhs_w");
  auto* rhs_w =
    builder.CreateLoad(i32_ty, builder.CreateInBoundsGEP(i32_ty, rhs_base, index), "rhs_w");
  auto* index_next = builder.CreateAdd(index, llvm::ConstantInt::get(i32_ty, 1), "i_next");
  index->addIncoming(index_next, loop_bdy);
  builder.CreateCondBr(builder.CreateICmpEQ(lhs_w, rhs_w, "word_eq"), loop_hdr, false_bb);

  builder.SetInsertPoint(true_bb);
  builder.CreateBr(merge);
  builder.SetInsertPoint(false_bb);
  builder.CreateBr(merge);

  builder.SetInsertPoint(merge);
  auto* result = builder.CreatePHI(i1_ty, 3, "equal");
  result->addIncoming(short_eq, short_bb);
  result->addIncoming(llvm::ConstantInt::getTrue(context), true_bb);
  result->addIncoming(llvm::ConstantInt::getFalse(context), false_bb);
  builder.CreateRet(result);
  return func;
}

// Defines (once) the internal `uint32_t dbc_string_key_hash(columns, col, row, seed)`. Short
// strings hash their masked 8-byte word as a u64; long strings fold ceil(len/4) zero-padded 32-bit
// words through the xxHash32 4-byte round, then mix in the length and avalanche.
//
// NOTE: this is an xxHash32-*style* mixer built from genuine xxHash32 rounds, but it is NOT
// bit-identical to the NVRTC `xxhash32_string` (which uses a 4-lane block path for length >= 16
// and separate full-chunk/tail handling). That is fine: the hasher only needs equal keys to hash
// equally with good distribution; row_equal is the source of truth for group identity.
llvm::Function* emit_string_key_hash_helper(llvm::Module& module)
{
  auto& context = module.getContext();
  if (auto* existing = module.getFunction("dbc_string_key_hash")) { return existing; }

  auto* i8_ty  = llvm::Type::getInt8Ty(context);
  auto* i32_ty = llvm::Type::getInt32Ty(context);
  auto* i64_ty = llvm::Type::getInt64Ty(context);
  auto* ptr_ty = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(i32_ty, {ptr_ty, i32_ty, i32_ty, i32_ty}, false);
  auto* func    = llvm::Function::Create(
    func_ty, llvm::Function::InternalLinkage, "dbc_string_key_hash", &module);
  auto it       = func->arg_begin();
  auto* columns = &*it++;
  columns->setName("columns");
  auto* col = &*it++;
  col->setName("col");
  auto* row = &*it++;
  row->setName("row");
  auto* seed = &*it++;
  seed->setName("seed");

  auto* entry     = llvm::BasicBlock::Create(context, "entry", func);
  auto* short_bb  = llvm::BasicBlock::Create(context, "short", func);
  auto* long_bb   = llvm::BasicBlock::Create(context, "long", func);
  auto* loop_hdr  = llvm::BasicBlock::Create(context, "loop.header", func);
  auto* loop_bdy  = llvm::BasicBlock::Create(context, "loop.body", func);
  auto* long_done = llvm::BasicBlock::Create(context, "long.done", func);
  auto* merge     = llvm::BasicBlock::Create(context, "merge", func);

  llvm::IRBuilder<> builder{entry};
  auto* word     = emit_load_string_word(builder, columns, col, row, i64_ty, i32_ty, ptr_ty);
  auto* len      = builder.CreateAnd(word, llvm::ConstantInt::get(i64_ty, 0xFFFFu), "len");
  auto* is_short = builder.CreateICmpULE(len, llvm::ConstantInt::get(i64_ty, 6), "is_short");
  builder.CreateCondBr(is_short, short_bb, long_bb);

  builder.SetInsertPoint(short_bb);
  auto* masked   = builder.CreateAnd(word, emit_short_string_mask(builder, context, len), "masked");
  auto* hash_sht = emit_xxhash32_u64(builder, context, masked, seed);
  builder.CreateBr(merge);

  builder.SetInsertPoint(long_bb);
  auto* varlen    = emit_load_string_varlen(builder, columns, col, i32_ty, ptr_ty);
  auto* base      = builder.CreateInBoundsGEP(i8_ty, varlen, builder.CreateLShr(word, 16), "base");
  auto* num_words = builder.CreateTrunc(
    builder.CreateLShr(builder.CreateAdd(len, llvm::ConstantInt::get(i64_ty, 3)), 2),
    i32_ty,
    "num_words");
  auto* acc_init =
    builder.CreateAdd(seed, llvm::ConstantInt::get(i32_ty, xxhash32_prime5), "acc_init");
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
  // xxHash32 round: acc = rotl17(acc + word32 * prime3) * prime4.
  auto* mixed = builder.CreateMul(
    emit_xxhash32_rotl17(
      builder,
      builder.CreateAdd(
        acc, builder.CreateMul(word32, llvm::ConstantInt::get(i32_ty, xxhash32_prime3)))),
    llvm::ConstantInt::get(i32_ty, xxhash32_prime4),
    "acc_next");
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
      auto* elem_ty = fixed_width_key_type(context, key.type);
      auto* value =
        emit_load_fixed_width_column(builder, columns, row_idx, key.column_idx, elem_ty, ptr_ty);
      hash = elem_ty->isIntegerTy(32) ? emit_xxhash32_u32(builder, context, value, hash)
                                      : emit_xxhash32_u64(builder, context, value, hash);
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
    auto* elem_ty =
      (key.type.type_id() == DataType::STRING) ? i64_ty : fixed_width_key_type(context, key.type);
    auto* value = emit_load_fixed_width_column(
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

llvm::Function* generate_filter_predicate(llvm::Module& module, Expression const& root)
{
  DBCOMPILER_EXPECTS(root.type().type_id() == DataType::BOOL,
                     "filter predicate root expression must have BOOL type");

  auto& context  = module.getContext();
  auto* int1_ty  = llvm::Type::getInt1Ty(context);
  auto* int32_ty = llvm::Type::getInt32Ty(context);
  // LLVM 15+ uses opaque pointers: typed `i8*` / `i8**` collapse to a single `ptr` type
  // and pointer-to-pointer GEPs/loads carry the element type as an explicit argument.
  auto* ptr_ty = llvm::PointerType::get(context, /*AddrSpace=*/0);

  auto* func_ty = llvm::FunctionType::get(int1_ty, {ptr_ty, int32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "filter_predicate", &module);

  auto args_it  = func->arg_begin();
  auto* columns = &*args_it++;
  columns->setName("columns");
  auto* row_idx = &*args_it++;
  row_idx->setName("row_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  ExpressionCompiler compiler{builder, columns, row_idx};
  auto* result = compiler.compile(root);
  builder.CreateRet(result);

  return func;
}

llvm::Function* generate_sort_less(llvm::Module& module, const std::vector<std::pair<Expression const&, bool>>& sort_keys)
{
  throw NotImplementedError{"We don't support llvm codegen for sort predicates yet."};
  return nullptr;
}

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit(Expression const& root,
                                                  llvm::LLVMContext& context) const
{
  auto module = create_nvvm_module("filter_predicate_module", context);
  generate_filter_predicate(*module, root);
  return module;
}

std::vector<char> LlvmIrEmitter::emit_bitcode(Expression const& root) const
{
  // The LLVMContext + Module are scoped to this call; only the serialized bitcode survives.
  llvm::LLVMContext context;
  auto const module = emit(root, context);
  return serialize_to_bitcode(*module);
}

std::vector<char> LlvmIrEmitter::emit_sort_bitcode(const std::vector<std::pair<Expression const&, bool>>& sort_keys) const
{
  llvm::LLVMContext context;
  auto module = create_nvvm_module("sort_less_module", context);
  generate_sort_less(*module, sort_keys);
  return serialize_to_bitcode(*module);
}

namespace {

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

LlvmIrEmitter::AggregateBitcode LlvmIrEmitter::emit_aggregate(
  std::vector<AggregationNode::Aggregate> const& aggregates) const
{
  // v1 validation: single SUM(INT32 or DECIMAL64) aggregate with non-nullable input.
  // Multi-aggregate state layout, other aggregate functions, and INT64/FLOAT/STRING
  // inputs land in follow-up commits.
  DBCOMPILER_EXPECTS(aggregates.size() == 1,
                     "v1 emit_aggregate supports a single Aggregate only",
                     NotImplementedError);
  auto const& agg = aggregates[0];
  DBCOMPILER_EXPECTS(agg.expression_ != nullptr,
                     "AggregationNode::Aggregate::expression_ must not be null");
  DBCOMPILER_EXPECTS(agg.function_ == AggregationNode::AggregateFunction::SUM,
                     "v1 emit_aggregate supports SUM only",
                     NotImplementedError);
  auto const input_type_id = agg.expression_->type().type_id();
  DBCOMPILER_EXPECTS(input_type_id == DataType::INT32 || input_type_id == DataType::DECIMAL64,
                     "v1 emit_aggregate supports INT32 or DECIMAL64 input expressions only",
                     NotImplementedError);
  // ExpressionCompiler loads the column data buffer directly. For nullable columns the
  // sentinel value lives in the data slot for NULL rows, so without a validity guard the
  // sentinel would silently contribute to the SUM. v1 rejects nullable inputs entirely;
  // null-aware aggregate semantics land with their own commit.
  DBCOMPILER_EXPECTS(!agg.expression_->type().nullable(),
                     "v1 emit_aggregate does not support nullable aggregate input "
                     "expressions; NULL rows would be summed as their sentinel value",
                     NotImplementedError);

  // Build the aggregate bitcode in its own LLVMContext, scoped to this call. The four
  // emit_sum_* helpers produce IR whose storage is i64-wide for any SUM (INT32 widens
  // via sext inside aggregate_update; DECIMAL64(s) keeps the i64 width unchanged).
  llvm::LLVMContext agg_context;
  auto agg_module = create_nvvm_module("aggregate_module", agg_context);
  emit_sum_aggregate_init(*agg_module);
  emit_sum_aggregate_update(*agg_module, *agg.expression_);
  emit_sum_aggregate_merge(*agg_module);
  emit_sum_aggregate_extract(*agg_module);

  return AggregateBitcode{NvvmSource{serialize_to_bitcode(*agg_module), "aggregate.bc"},
                          static_cast<SizeType>(sizeof(int64_t)),
                          std::vector<DataType>{sum_output_type(agg.expression_->type())}};
}

LlvmIrEmitter::FusedAggregateBitcode LlvmIrEmitter::emit_fused_aggregate(
  Expression const& predicate, std::vector<AggregationNode::Aggregate> const& aggregates) const
{
  // Validation is centralized in emit_aggregate; the predicate has its own type checks
  // inside generate_filter_predicate. Each bitcode is produced from an independent
  // LLVMContext so the two NvvmSources can be moved into the returned struct freely.
  auto agg_bitcode = emit_aggregate(aggregates);
  return FusedAggregateBitcode{std::move(agg_bitcode.aggregate_source),
                               NvvmSource{emit_bitcode(predicate), "filter_predicate.bc"},
                               agg_bitcode.state_size,
                               std::move(agg_bitcode.output_column_types)};
}

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit_groupby_local_aggregate_module(
  std::vector<AggregationNode::Aggregate> const& aggregates, llvm::LLVMContext& context) const
{
  AggregateLayout const layout = build_aggregate_layout(aggregates);
  auto module                  = create_nvvm_module("groupby_local_aggregate_module", context);
  emit_groupby_aggregate_init(*module, layout);
  emit_groupby_aggregate_update_local(*module, layout);
  return module;
}

LlvmIrEmitter::GroupbyLocalAggregateBitcode LlvmIrEmitter::emit_groupby_local_aggregate(
  std::vector<AggregationNode::Aggregate> const& aggregates) const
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

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit_groupby_global_aggregate_module(
  std::vector<AggregationNode::Aggregate> const& aggregates,
  SizeType num_key_columns,
  llvm::LLVMContext& context) const
{
  AggregateLayout const layout = build_aggregate_layout(aggregates);
  auto module                  = create_nvvm_module("groupby_global_aggregate_module", context);
  emit_groupby_aggregate_init(*module, layout);
  emit_groupby_aggregate_update_global(*module, layout, num_key_columns);
  return module;
}

LlvmIrEmitter::GroupbyGlobalAggregateBitcode LlvmIrEmitter::emit_groupby_global_aggregate(
  std::vector<AggregationNode::Aggregate> const& aggregates, SizeType num_key_columns) const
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

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit_groupby_row_equal_module(
  std::vector<std::shared_ptr<Expression const>> const& keys, llvm::LLVMContext& context) const
{
  auto module = create_nvvm_module("groupby_row_equal_module", context);
  emit_groupby_row_equal(*module, key_columns_from_expressions(keys));
  return module;
}

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit_groupby_row_hash_module(
  std::vector<std::shared_ptr<Expression const>> const& keys, llvm::LLVMContext& context) const
{
  auto module = create_nvvm_module("groupby_row_hash_module", context);
  emit_groupby_row_hash(*module, key_columns_from_expressions(keys));
  return module;
}

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit_groupby_local_extract_module(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  llvm::LLVMContext& context) const
{
  auto module = create_nvvm_module("groupby_local_extract_module", context);
  emit_groupby_local_extract(
    *module, key_columns_from_expressions(keys), build_aggregate_layout(aggregates));
  return module;
}

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit_groupby_global_extract_module(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  llvm::LLVMContext& context) const
{
  auto module = create_nvvm_module("groupby_global_extract_module", context);
  emit_groupby_global_extract(
    *module, key_columns_from_expressions(keys), build_aggregate_layout(aggregates));
  return module;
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

}  // namespace

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit_local_groupby_module(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  llvm::LLVMContext& context) const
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

LlvmIrEmitter::GroupbyLocalBitcode LlvmIrEmitter::emit_local_groupby(
  Expression const* predicate,
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates) const
{
  llvm::LLVMContext context;
  auto const module                        = emit_local_groupby_module(keys, aggregates, context);
  std::vector<KeyColumn> const key_columns = key_columns_from_expressions(keys);
  AggregateLayout const layout             = build_aggregate_layout(aggregates);

  GroupbyLocalBitcode result;
  result.groupby_source = NvvmSource{serialize_to_bitcode(*module), "groupby_local.bc"};
  result.has_filter     = predicate != nullptr;
  if (result.has_filter) {
    result.filter_source = NvvmSource{emit_bitcode(*predicate), "filter_predicate.bc"};
  }
  result.state_size           = layout.state_size_bytes;
  result.partial_column_types = partial_column_types(layout);
  fill_key_metadata(key_columns, result.key_input_column_indices, result.key_column_types);
  return result;
}

std::unique_ptr<llvm::Module> LlvmIrEmitter::emit_global_groupby_module(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates,
  llvm::LLVMContext& context) const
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

LlvmIrEmitter::GroupbyGlobalBitcode LlvmIrEmitter::emit_global_groupby(
  std::vector<std::shared_ptr<Expression const>> const& keys,
  std::vector<AggregationNode::Aggregate> const& aggregates) const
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
