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

}  // namespace dbcompiler
