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
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/TargetParser/Triple.h>

#include <memory>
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
  auto module = std::make_unique<llvm::Module>("filter_predicate_module", context);
  module->setTargetTriple(llvm::Triple{nvptx64_triple});
  module->setDataLayout(nvptx64_data_layout);
  attach_nvvm_ir_version(*module, context);
  generate_filter_predicate(*module, root);
  return module;
}

std::vector<char> LlvmIrEmitter::emit_bitcode(Expression const& root) const
{
  // The LLVMContext + Module are scoped to this call; only the serialized bitcode survives.
  llvm::LLVMContext context;
  auto const module = emit(root, context);

  llvm::SmallVector<char, 0> buffer;
  llvm::raw_svector_ostream stream{buffer};
  llvm::WriteBitcodeToFile(*module, stream);
  return std::vector<char>{buffer.begin(), buffer.end()};
}

}  // namespace dbcompiler
