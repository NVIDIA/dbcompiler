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
#include <dbcompiler/plan/expression.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <memory>
#include <vector>

namespace dbcompiler {

namespace {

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

  SingleIndexAccess access{columns, row_idx};
  ExpressionCompiler compiler{builder, access};
  auto* result = compiler.compile(root);
  builder.CreateRet(result);

  return func;
}

std::unique_ptr<llvm::Module> emit_filter_module(Expression const& root, llvm::LLVMContext& context)
{
  auto module = create_nvvm_module("filter_predicate_module", context);
  generate_filter_predicate(*module, root);
  return module;
}

void generate_dual_index_filter_predicate(llvm::Module& module,
                                          Expression const& root,
                                          std::vector<SizeType> const& preload_columns,
                                          std::vector<SizeType> const& bitpacked_columns)
{
  DBCOMPILER_EXPECTS(root.type().type_id() == DataType::BOOL,
                     "filter predicate root expression must have BOOL type");

  auto& context = module.getContext();
  auto* int1_ty = llvm::Type::getInt1Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);

  // Dual-index ABI: (cols, shared_base, local_idx, global_idx) -> i1.
  auto* func_ty =
    llvm::FunctionType::get(int1_ty, {ptr_ty, ptr_ty, i32_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "filter_predicate", &module);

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
  DualIndexAccess access{
    cols, shared_base, local_idx, global_idx, preload_columns, bitpacked_columns};
  ExpressionCompiler compiler{builder, access};
  auto* result = compiler.compile(root);
  builder.CreateRet(result);
}

std::unique_ptr<llvm::Module> emit_dual_index_filter_module(
  Expression const& root,
  llvm::LLVMContext& context,
  std::vector<SizeType> const& preload_columns,
  std::vector<SizeType> const& bitpacked_columns)
{
  auto module = create_nvvm_module("filter_predicate_module", context);
  generate_dual_index_filter_predicate(*module, root, preload_columns, bitpacked_columns);
  return module;
}

}  // namespace

std::vector<char> emit_filter_bitcode(Expression const& root)
{
  // The LLVMContext + Module are scoped to this call; only the serialized bitcode survives.
  llvm::LLVMContext context;
  auto const module = emit_filter_module(root, context);
  return serialize_to_bitcode(*module);
}

std::vector<char> emit_dual_index_filter_bitcode(Expression const& root,
                                                 std::vector<SizeType> const& preload_columns,
                                                 std::vector<SizeType> const& bitpacked_columns)
{
  llvm::LLVMContext context;
  auto const module =
    emit_dual_index_filter_module(root, context, preload_columns, bitpacked_columns);
  return serialize_to_bitcode(*module);
}

}  // namespace dbcompiler
